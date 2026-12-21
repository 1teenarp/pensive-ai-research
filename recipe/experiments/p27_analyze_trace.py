#!/usr/bin/env python3
"""P2.7 trace analysis: per-steady-step component breakdown + overlap for promoted P2.7 TP2 decode.

Same method as p2_analyze_trace.py (R-125/R-126), with P2.7 cache kernels categorized:
  p2_cache_plan (_p2_cache_plan_kernel), p2_stage_copy (_p2_stage_copy_cache_kernel),
  p2_cache_insert (_p2_cache_insert_kernel); copy active/solo/overlap aggregates p2_stage_copy+p2_copy.

Usage: p2_analyze_trace.py [--dir /var/tmp/p2-profile] [--prefix p2-c1] [--exclude 1] [--out json]
Discards the first profiled iteration by default (CUPTI/profiler-start artifact, P-P) and
averages the remaining steady steps across both ranks.
"""
import argparse
import collections
import gzip
import json
import glob
import os
import statistics


def cat_of(name):
    n = name.lower()
    if 'p2_dedup' in n or ('dedup' in n and 'kernel' in n):
        return 'p2_dedup'
    if 'cache_plan' in n:
        return 'p2_cache_plan'
    if 'stage_copy_cache' in n:
        return 'p2_stage_copy'
    if 'cache_insert' in n:
        return 'p2_cache_insert'
    if 'p2_copy' in n or 'copy_unique' in n:
        return 'p2_copy'
    if 'deep_gemm' in n and ('fp8_fp4' in n or 'fp8' in n or 'moe' in n):
        return 'moe_gemm'
    if 'nccl' in n:
        if 'allreduce' in n:
            return 'nccl_allreduce'
        if 'allgather' in n:
            return 'nccl_allgather'
        return 'nccl_other'
    if 'flashinfer' in n and ('gemm' in n or 'gemv' in n):
        return 'fi_gemm'
    if 'sparse_mla' in n:
        return 'sparse_mla'
    if 'mhc_' in n:
        return 'mhc'
    if any(x in n for x in ['slice', 'gather', 'scatter', 'engram', 'embedding', 'lm_head', 'logits', 'vocab']):
        return 'gather_embed_logits'
    if any(x in n for x in ['quant', 'norm', 'rope', 'act', 'silu', 'elementwise', 'fill',
                            'topk', 'sample', 'gumbel', 'indexer', 'compress', 'swa',
                            'paged_mqa', 'mask', 'candidate', 'sort', 'radix', 'kernel']):
        return 'other_elems_index'
    return 'uncat'


def union_ms(events):
    iv = sorted((e['ts'], e['ts'] + e['dur']) for e in events)
    u = []
    for a, b in iv:
        if u and a <= u[-1][1]:
            u[-1][1] = max(u[-1][1], b)
        else:
            u.append([a, b])
    return u, sum(b - a for a, b in u) / 1000.0


def load_rank(path):
    d = json.load(gzip.open(path, 'rt'))
    ev = d['traceEvents']
    ks = [e for e in ev if e.get('cat') == 'kernel' and e.get('ph') == 'X' and e.get('dur') is not None]
    ga = [e for e in ev if e.get('cat') == 'gpu_user_annotation']
    by = collections.defaultdict(list)
    for e in ga:
        by[e['args'].get('External id')].append(e)
    steps = []
    for ext, items in by.items():
        a = min(e['ts'] for e in items)
        b = max(e['ts'] + e['dur'] for e in items)
        steps.append((ext, a, b))
    steps.sort(key=lambda x: x[1])
    return ks, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='/var/tmp/p2-profile')
    ap.add_argument('--prefix', default='p2-c1')
    ap.add_argument('--exclude', default='1')
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    exclude = {int(x) for x in args.exclude.split(',') if x.strip()}
    files = sorted(glob.glob(os.path.join(args.dir, args.prefix + '_*rank*.pt.trace.json.gz')))
    if not files:
        raise SystemExit(f'no trace files in {args.dir} matching {args.prefix}_*rank*.pt.trace.json.gz')
    per_rank = {}
    allrows = []
    topnames = collections.defaultdict(float)
    topcounts = collections.Counter()
    for f in files:
        rank = 'rank0' if 'rank0' in f else 'rank1'
        ks, steps = load_rank(f)
        rows = []
        for ext, a, b in steps:
            if ext in exclude:
                continue
            kk = [e for e in ks if a <= e['ts'] < b]
            wall = (b - a) / 1000.0
            union_iv, busy = union_ms(kk)
            total = sum(e['dur'] for e in kk) / 1000.0
            components = collections.defaultdict(float)
            counts = collections.Counter()
            comp_events = collections.defaultdict(list)
            for e in kk:
                c = cat_of(e['name'])
                components[c] += e['dur'] / 1000.0
                counts[c] += 1
                comp_events[c].append(e)
                topnames[e['name']] += e['dur'] / 1000.0
                topcounts[e['name']] += 1
            # overlap sampling every 100us
            t = a
            occ = collections.Counter()
            any_active = 0
            copy_occ = 0
            copy_overlap = 0
            copy_solo = 0
            n_samples = 0
            events_c = [(c, e['ts'], e['ts'] + e['dur']) for c, es in comp_events.items() for e in es]
            while t < b:
                active = set()
                for c, s, en in events_c:
                    if s <= t < en:
                        active.add(c)
                n_samples += 1
                if active:
                    any_active += 1
                if 'p2_stage_copy' in active or 'p2_copy' in active:
                    copy_occ += 1
                    others = active - {'p2_stage_copy', 'p2_copy'}
                    if others:
                        copy_overlap += 1
                    else:
                        copy_solo += 1
                occ[tuple(sorted(active))] += 1
                t += 100
            row = {
                'ext': ext,
                'wall_ms': wall,
                'busy_ms': busy,
                'idle_ms': wall - busy,
                'kernel_sum_ms': total,
                'overlap_x': total / busy if busy else None,
                'components': dict(components),
                'counts': dict(counts),
                'sampled_ms': n_samples / 10.0,
                'gpu_busy_pct_sampled': 100.0 * any_active / n_samples if n_samples else 0,
                'copy_active_pct': 100.0 * copy_occ / n_samples if n_samples else 0,
                'copy_overlap_pct': 100.0 * copy_overlap / n_samples if n_samples else 0,
                'copy_solo_pct': 100.0 * copy_solo / n_samples if n_samples else 0,
                'occ_patterns': [('+'.join(k) or 'idle', v) for k, v in occ.most_common(12)],
            }
            rows.append(row)
            allrows.append(row)
        per_rank[rank] = rows

    out = {'dir': args.dir, 'prefix': args.prefix, 'exclude': sorted(exclude),
           'files': files, 'ranks': {}, 'avg': {}, 'top_names': []}
    print('=== per-step steady rows (excluded ext!=)', exclude)
    for rank, rows in per_rank.items():
        print(f'-- {rank} ({len(rows)} steps) --')
        for r in rows:
            print(f"ext={r['ext']} wall={r['wall_ms']:.2f} busy={r['busy_ms']:.2f} idle={r['idle_ms']:.2f} "
                  f"sum={r['kernel_sum_ms']:.2f} overlap={r['overlap_x']:.2f}x "
                  f"copy={r['components'].get('p2_stage_copy',0)+r['components'].get('p2_copy',0):.2f} plan={r['components'].get('p2_cache_plan',0):.2f} ins={r['components'].get('p2_cache_insert',0):.2f} dedup={r['components'].get('p2_dedup',0):.2f} "
                  f"moe={r['components'].get('moe_gemm',0):.2f} copy_pct={r['copy_active_pct']:.1f} "
                  f"copy_solo={r['copy_solo_pct']:.1f} copy_ovl={r['copy_overlap_pct']:.1f}")
        out['ranks'][rank] = rows
    print('\n=== steady-step averages (both ranks pooled) ===')
    keys = sorted(set().union(*[set(r['components'].keys()) for r in allrows]))
    avg = {}
    for k in keys:
        vals = [r['components'].get(k, 0.0) for r in allrows]
        avg[k] = {'mean': statistics.mean(vals), 'min': min(vals), 'max': max(vals), 'sd': statistics.pstdev(vals)}
        print(f'{k:26s} mean={avg[k]["mean"]:8.3f} ms  min={avg[k]["min"]:8.3f} max={avg[k]["max"]:8.3f} sd={avg[k]["sd"]:7.3f}')
        out['avg'][k] = avg[k]
    for field in ['wall_ms', 'busy_ms', 'idle_ms', 'kernel_sum_ms', 'overlap_x',
                  'gpu_busy_pct_sampled', 'copy_active_pct', 'copy_overlap_pct', 'copy_solo_pct']:
        vals = [r[field] for r in allrows]
        out['avg'][field] = {'mean': statistics.mean(vals), 'min': min(vals), 'max': max(vals)}
        print(f'{field:26s} mean={statistics.mean(vals):8.3f} min={min(vals):8.3f} max={max(vals):8.3f}')
    print('\n=== pooled counts per step-rank (mean) ===')
    for k in keys:
        vals = [r['counts'].get(k, 0) for r in allrows]
        out['avg'].setdefault('counts', {})[k] = statistics.mean(vals)
        print(f'{k:26s} {statistics.mean(vals):8.2f}')
    print('\n=== top raw kernel names by mean ms per step (pooled) ===')
    nsteps = len(allrows)
    ranked = sorted(topnames.items(), key=lambda kv: -kv[1])[:40]
    for name, tot in ranked:
        m = tot / nsteps
        cnt = topcounts[name] / nsteps
        out['top_names'].append({'name': name, 'mean_ms': m, 'mean_count': cnt})
        print(f'{m:8.3f} ms  n={cnt:7.1f}  {name[:120]}')
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(out, f, indent=2)
        print('wrote', args.out)


if __name__ == '__main__':
    main()
