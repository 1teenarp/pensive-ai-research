#!/usr/bin/env python3
"""P2.3 refinement analysis — runs INSIDE the official nightly image (host has no numpy).

Reads the decode-row .npy files produced by p2_routing_probe.py and reports:
  - steady-state per-step union U (ramp steps excluded) + host-layer-only U
  - c=1 per-prompt per-step U
  - same-U-baseline hot-cache gain table (corrects the JSON's mixed-baseline c12 gain)
Run via: recipe/experiments/p2_routing_refine_run.sh
"""
import numpy as np
import os

DATA = os.environ.get("DATA", "/data")

c12 = [np.load(f"{DATA}/c12-{i}.npy") for i in range(12)]
minT = min(d.shape[0] for d in c12)
arr = np.stack([d[:minT] for d in c12], axis=0)
B, T, L, K = arr.shape
U = np.zeros((T, L), dtype=int)
for t in range(T):
    for l in range(L):
        U[t, l] = len(set(arr[:, t, l, :].ravel().tolist()) - {-1})
steady = U[8:]
print("steady U (steps 8+): mean %.2f min %d max %d p50 %.1f p90 %.1f"
      % (steady.mean(), steady.min(), steady.max(),
         np.percentile(steady, 50), np.percentile(steady, 90)))
print("host layers 0-26 mean U: %.2f | resident 27-39: %.2f"
      % (U[:, :27].mean(), U[:, 27:].mean()))
print("steady host-layer U mean: %.2f | copy bytes/step: %.2f GiB"
      % (steady[:, :27].mean(), 27 * steady[:, :27].mean() * 9394176 / 2**30))

for lbl in ['math', 'code', 'essay', 'list', 'logic', 'translate']:
    d = np.load(f"{DATA}/c1-{lbl}.npy")
    # per-(step, layer) union: one seq x topk=6 -> U<=6 per cell
    per_cell = [len(set(d[t, l].ravel().tolist()) - {-1})
                for t in range(d.shape[0]) for l in range(d.shape[1])]
    cross_layer = [len(set(d[t].ravel().tolist()) - {-1}) for t in range(d.shape[0])]
    print(f"c1-{lbl}: per-(step,layer) U mean {np.mean(per_cell):.2f} (max {max(per_cell)}) "
          f"| cross-layer union/step {np.mean(cross_layer):.1f} of 240 slots")

BPE, NL, BW = 9394176, 27, 23.146e9


def pw(u, resid):
    return resid + NL * u * BPE / BW * 1000


base = pw(20.22, 21.936)
print(f"same-U c12 baseline (U=20.22, resid 21.9 ms): pred wall {base:.0f} ms")
for H, cov in [(8, 0.2339), (16, 0.3701), (32, 0.5514), (64, 0.7426)]:
    ue = 20.22 * (1 - cov)
    print(f"H={H}: cov {cov:.3f} Ueff {ue:.1f} pred_wall {pw(ue, 21.936):.0f} ms "
          f"-> same-U gain {100 * (1 - pw(ue, 21.936) / base):.1f}%")
