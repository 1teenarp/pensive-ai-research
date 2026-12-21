### R-NNN · 2026-12-21 08:17 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune`

| | |
|---|---|
| **Outcome** | TODO: passed / failed-at-<stage> / trip / OOM |
| **Duration** | still running (exit 0, OOMKilled=false) |
| **Image** | vllm/vllm-openai:nightly |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, 342 GB avail; NUMA nodes 251/251/251/247 GB; booted 2026-12-14 16:37:21; repo 79fd21d |
| **GPUs** | 0, 64344 MiB, 250.00 W;1, 64344 MiB, 250.00 W; |
| **Capture** | armed, klog last wrote 0s ago |
| **Changed vs. last attempt** | TODO: the ONE variable (P2) |

**Config**
```
serve /model --tensor-parallel-size 2 --pipeline-parallel-size 1 --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 --max-model-len 524288 --max-num-seqs 12 --gpu-memory-utilization 0.92 --disable-custom-all-reduce --max-parallel-loading-workers 1 --host 0.0.0.0 --cpu-offload-gb 87.374 --cpu-offload-params experts --kv-cache-memory-bytes 3221225472 --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 --profiler-config {"profiler":"torch","torch_profiler_dir":"/profiles","torch_profiler_activities":["CPU","CUDA"],"torch_profiler_with_stack":false}
```

**Signature**
```
(Worker pid=552) WARNING 12-21 07:54:40 [symm_mem.py:71] SymmMemCommunicator: Device capability 12.0 not supported, communicator is not available.
(Worker pid=550) WARNING 12-21 07:54:40 [flashinfer_all_reduce.py:467] FlashInfer All Reduce is disabled because it is not supported for world_size=2.
(Worker pid=552) WARNING 12-21 07:54:40 [flashinfer_all_reduce.py:467] FlashInfer All Reduce is disabled because it is not supported for world_size=2.
```

**Read:** TODO — how far did it get? Name the last stage reached (NCCL init / backend select /
weight load / KV init / graph capture / serving) and what that rules in or out.

**Lesson:** TODO — one line, transferable.

**Next:** TODO — the single next variable to change.

**Note:** R-140 P2.7 profile fork snapshot before teardown (loopback :8198; cap 87.374 + arena 3 GiB + K=4 LFU + p27 overlay + /profiles + torch CPU+CUDA profiler). Readbacks exact vs R-137/R-139. c=1+c12 traces + analyses captured; capture ITL median 62.0 ms; copy+compute overlap 0.0 pct; 0 new CE/Xid; access log local-only.
