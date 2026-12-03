#!/bin/bash
# v41flash-download-watch.sh — background monitor for the DeepSeek-V4.1-Flash download.
# Logs shard count + total size + xet cache size every 5 min to /var/tmp/v41flash-download-watch.log.
# Flags COMPLETED when shard count matches the index expectation (48), or when the
# download process exits. Also flags a STALL if size doesn't change for 3 consecutive polls.
set -u
MODEL="/trunk/ai/huggingface/models/deepseek-ai/DeepSeek-V4.1-Flash"
LOG="/var/tmp/v41flash-download-watch.log"
INTERVAL=300
STALL_LIMIT=3

log(){ echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" >> "$LOG"; }

log "watch started (pid $$) interval=${INTERVAL}s"
prev_size=0
stall=0
last_dl_pid=""

while :; do
  size=$(du -sb "$MODEL" 2>/dev/null | cut -f1)
  size=${size:-0}
  shards=$(find "$MODEL" -maxdepth 1 -name '*.safetensors' 2>/dev/null | wc -l)
  dl_pid=$(pgrep -f 'hf_bulk_download' | head -1 || true)
  [ -n "$dl_pid" ] && last_dl_pid="$dl_pid"

  if [ "$shards" -ge 48 ]; then
    log "COMPLETED: $shards/48 shards, size $size bytes — download done"
    break
  fi

  if [ -n "${dl_pid:-}" ] || [ -n "$last_dl_pid" ]; then
    if [ -n "${dl_pid:-}" ]; then
      state="downloading (pid $dl_pid)"
    else
      state="dl process EXITED (last pid $last_dl_pid)"
    fi
  else
    state="no downloader running"
  fi

  delta=$((size - prev_size))
  if [ "$delta" -le 0 ] && [ "$prev_size" -gt 0 ]; then
    stall=$((stall + 1))
  else
    stall=0
  fi

  log "shards=$shards/48 size=$size delta=$((delta))B ${state} xet=$(du -sb /home/praneet/.cache/huggingface/xet 2>/dev/null | cut -f1)"
  [ "$stall" -ge "$STALL_LIMIT" ] && log "WARNING: no growth for ${stall} polls (~$((stall*INTERVAL/60)) min) — possible stall"

  if [ "$stall" -ge "$STALL_LIMIT" ] && [ -z "${dl_pid:-}" ] && [ -n "$last_dl_pid" ]; then
    log "STOPPING: downloader exited with no progress"
    break
  fi

  prev_size=$size
  sleep "$INTERVAL"
done
log "watch exited"
