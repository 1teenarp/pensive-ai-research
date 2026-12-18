#!/usr/bin/env python3
"""P0 trace analysis: per-steady-step component breakdown + overlap for TP2 DSV4.1 decode.

Excludes the first profiled iteration (External id 1) which contains the CUPTI profiler
start-up artifact (one 140 ms NCCL kernel on rank0); averages the remaining 5 steady
iterations (matching the 103.3 ms baseline ITL).
"""
import gzip, json, glob, collections, statistics, re, os

FILES = sorted(glob.glob('/var/tmp/p0-profile/p0-c1_*rank*.pt.trace.json.gz'))
STEPS_EXCLUDE = {1}


def cat_of(name):
    n = name.lower()
    if 'deep_gemm::sm120_fp8_fp4' in n:
        return 'moe'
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
        # keep nccl allgather out (handled above)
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
    per_rank = {}
    allrows = []
    for f in FILES:
        rank = 'rank0' if 'rank0' in f else 'rank1'
        ks, steps = load_rank(f)
        rows = []
        for ext, a, b in steps:
            if ext in STEPS_EXCLUDE:
                continue
            kk = [e for e in ks if a <= e['ts'] < b]
            wall = (b - a) / 1000.0
            union_iv, busy = union_ms(kk)
            total = sum(e['dur'] for e in kk) / 1000.0
            row = {
                'ext': ext,
                'wall_ms': wall,
                'busy_ms': busy,
                'idle_ms': wall - busy,
                'kernel_sum_ms': total,
                'overlap_x': total / busy if busy else None,
                'components': collections.defaultdict(float),
                'counts': collections.Counter(),
                'host_moe_elapsed_ms': 0.0,
                'host_moe_span_ms': 0.0,
                'resident_tail_ms': 0.0,
                'host_layers': 0,
                'resident_layers': 0,
            }
            comp_events = collections.defaultdict(list)
            host_moe = []
            resident_moe = []
            for e in kk:
                c = cat_of(e['name'])
                if c == 'moe':
                    # host-offloaded layers: big kernel (>0.5ms); GPU-resident: tiny (~0.05ms)
                    if e['dur'] > 500:
                        c = 'moe_host_offloaded'
                        host_moe.append(e)
                    else:
                        c = 'moe_gpu_resident'
                        resident_moe.append(e)
                row['components'][c] += e['dur'] / 1000.0
                row['counts'][c] += 1
                comp_events[c].append(e)
            if host_moe:
                hstart = min(e['ts'] for e in host_moe)
                hend = max(e['ts'] + e['dur'] for e in host_moe)
                row['host_moe_span_ms'] = (hend - hstart) / 1000.0
                row['host_moe_elapsed_ms'] = sum(e['dur'] for e in host_moe) / 1000.0
                row['resident_tail_ms'] = (b - hend) / 1000.0
                row['host_layers'] = sum(1 for e in host_moe if e['dur'] > 1500)  # gate_up kernel per layer
                row['resident_layers'] = sum(1 for e in resident_moe if e['dur'] > 30)
            # overlap category occupancy sampled every 100us
            t = a
            occ = collections.Counter()
            moe_occ = 0
            overlap_moe_other = 0
            solo_moe = 0
            any_active = 0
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
                if 'moe_host_offloaded' in active:
                    moe_occ += 1
                    others = active - {'moe_host_offloaded'}
                    if others:
                        overlap_moe_other += 1
                    else:
                        solo_moe += 1
                occ[tuple(sorted(active))] += 1
                t += 100
            row['sampled_ms'] = n_samples / 10.0
            row['gpu_busy_pct_sampled'] = 100.0 * any_active / n_samples if n_samples else 0
            row['host_moe_active_pct'] = 100.0 * moe_occ / n_samples if n_samples else 0
            row['host_moe_overlap_pct'] = 100.0 * overlap_moe_other / n_samples if n_samples else 0
            row['occ_patterns'] = [('+'.join(k) or 'idle', v) for k, v in occ.most_common(10)]
            rows.append(row)
            allrows.append(row)
        per_rank[rank] = rows

    print('=== per-step steady rows (ext != 1) ===')
    for rank, rows in per_rank.items():
        print(f'-- {rank} ({len(rows)} steps) --')
        for r in rows:
            print(f"ext={r['ext']} wall={r['wall_ms']:.2f} busy={r['busy_ms']:.2f} idle={r['idle_ms']:.2f} "
                  f"sum={r['kernel_sum_ms']:.2f} overlap={r['overlap_x']:.2f}x "
                  f"host_moe_span={r['host_moe_span_ms']:.2f} host_moe_sum={r['host_moe_elapsed_ms']:.2f} "
                  f"resident_tail={r['resident_tail_ms']:.2f} host_layers={r['host_layers']} resident_layers={r['resident_layers']}")

    print('\n=== steady-step averages (5 steps x 2 ranks = 10 step-ranks) ===')
    avg = {}
    keys = sorted(set().union(*[set(r['components'].keys()) for r in allrows]))
    for k in keys:
        vals = [r['components'].get(k, 0.0) for r in allrows]
        avg[k] = statistics.mean(vals)
        print(f'{k:26s} mean={statistics.mean(vals):7.3f} ms  min={min(vals):7.3f} max={max(vals):7.3f} sd={statistics.pstdev(vals):6.3f}')
    for field in ['wall_ms', 'busy_ms', 'idle_ms', 'kernel_sum_ms', 'overlap_x', 'host_moe_span_ms',
                  'host_moe_elapsed_ms', 'resident_tail_ms', 'gpu_busy_pct_sampled',
                  'host_moe_active_pct', 'host_moe_overlap_pct']:
        vals = [r[field] for r in allrows]
        print(f'{field:26s} mean={statistics.mean(vals):8.3f} min={min(vals):8.3f} max={max(vals):8.3f}')

    print('\n=== per-rank averages ===')
    for rank, rows in per_rank.items():
        print('--', rank)
        for field in ['wall_ms', 'busy_ms', 'kernel_sum_ms', 'overlap_x', 'host_moe_span_ms',
                      'host_moe_elapsed_ms', 'resident_tail_ms', 'gpu_busy_pct_sampled',
                      'host_moe_active_pct', 'host_moe_overlap_pct']:
            vals = [r[field] for r in rows]
            print(f'  {field:22s} {statistics.mean(vals):8.3f}')
        for k in ['moe_host_offloaded', 'moe_gpu_resident', 'fi_gemm', 'other_elems_index',
                  'mhc', 'sparse_mla', 'nccl_allreduce', 'nccl_allgather', 'gather_embed_logits', 'uncat']:
            vals = [r['components'].get(k, 0.0) for r in rows]
            print(f'  {k:22s} {statistics.mean(vals):8.3f} ms')
        # counts per step average
        cnt_keys = sorted(set().union(*[set(r['counts'].keys()) for r in rows]))
        print('  counts/step:', {k: round(statistics.mean([r['counts'].get(k, 0) for r in rows]), 1) for k in cnt_keys})

    print('\n=== overlap occupancy samples (mean % of step time) ===')
    # aggregate patterns across rows by re-sampling? print per row top patterns for first rank rows
    for r in allrows[:2]:
        print(r['ext'], r['occ_patterns'])

    # save summary
    out = {
        'steady_steps_excluded': sorted(STEPS_EXCLUDE),
        'per_rank': {k: [{kk: (dict(vv) if isinstance(vv, collections.defaultdict) else vv)
                          for kk, vv in r.items() if kk not in ('occ_patterns',)} for r in v]
                     for k, v in per_rank.items()},
        'mean_components_ms': avg,
        'mean_metrics': {field: statistics.mean([r[field] for r in allrows])
                         for field in ['wall_ms', 'busy_ms', 'idle_ms', 'kernel_sum_ms', 'overlap_x',
                                       'host_moe_span_ms', 'host_moe_elapsed_ms', 'resident_tail_ms',
                                       'gpu_busy_pct_sampled', 'host_moe_active_pct', 'host_moe_overlap_pct']},
    }
    json.dump(out, open('/var/tmp/p0-profile/analysis-summary.json', 'w'), indent=2, default=str)
    print('\nwrote /var/tmp/p0-profile/analysis-summary.json')


if __name__ == '__main__':
    main()
