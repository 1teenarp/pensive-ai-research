### R-NNN · 2026-12-19 13:17 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve`

| | |
|---|---|
| **Outcome** | TODO: passed / failed-at-<stage> / trip / OOM |
| **Duration** | still running (exit 0, OOMKilled=false) |
| **Image** | vllm/vllm-openai:nightly |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, 331 GB avail; NUMA nodes 251/251/251/247 GB; booted 2026-12-14 16:37:21; repo 79fd21d |
| **GPUs** | 0, 65462 MiB, 250.00 W;1, 65462 MiB, 250.00 W; |
| **Capture** | armed, klog last wrote 1s ago |
| **Changed vs. last attempt** | TODO: the ONE variable (P2) |

**Config**
```
serve /model --tensor-parallel-size 2 --pipeline-parallel-size 1 --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 --max-model-len 524288 --max-num-seqs 12 --gpu-memory-utilization 0.92 --disable-custom-all-reduce --max-parallel-loading-workers 1 --host 0.0.0.0 --cpu-offload-gb 90 --cpu-offload-params experts --kv-cache-memory-bytes 6442450944 --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41
```

**Signature**
```
(Worker pid=553) WARNING 12-19 07:16:11 [symm_mem.py:71] SymmMemCommunicator: Device capability 12.0 not supported, communicator is not available.
(Worker pid=551) WARNING 12-19 07:16:11 [flashinfer_all_reduce.py:467] FlashInfer All Reduce is disabled because it is not supported for world_size=2.
(Worker pid=553) WARNING 12-19 07:16:11 [flashinfer_all_reduce.py:467] FlashInfer All Reduce is disabled because it is not supported for world_size=2.
```

**Read:** TODO — how far did it get? Name the last stage reached (NCCL init / backend select /
weight load / KV init / graph capture / serving) and what that rules in or out.

**Lesson:** TODO — one line, transferable.

**Next:** TODO — the single next variable to change.

**Note:** P2.4 microbench pre-window snapshot
