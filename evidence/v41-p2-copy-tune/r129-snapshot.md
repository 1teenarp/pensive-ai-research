### R-NNN · 2026-12-19 13:27 local — <model> · stage `tune`

| | |
|---|---|
| **Outcome** | TODO: passed / failed-at-<stage> / trip / OOM |
| **Duration** | n/a (exit n/a, OOMKilled=n/a) |
| **Image** | n/a |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, 953 GB avail; NUMA nodes 251/251/251/247 GB; booted 2026-12-14 16:37:21; repo 79fd21d |
| **GPUs** | 0, 2 MiB, 250.00 W;1, 2 MiB, 250.00 W; |
| **Capture** | armed, klog last wrote 0s ago |
| **Changed vs. last attempt** | TODO: the ONE variable (P2) |

**Config**
```
<command or flags>
```

**Signature**
```
(no container logs)
```

**Read:** TODO — how far did it get? Name the last stage reached (NCCL init / backend select /
weight load / KV init / graph capture / serving) and what that rules in or out.

**Lesson:** TODO — one line, transferable.

**Next:** TODO — the single next variable to change.

**Note:** P2.4 copy-tune microbench (bare container, GPUs stopped)
