#!/bin/bash
# p2_routing_probe_run.sh — P2.3 routing-skew probe runner (DSV4.1 TP2 P2 workstream).
#
# Wraps the parent-approved docker run for recipe/experiments/p2_routing_probe.py so the probe
# goes through a script, not a hand-copied command (P3). The probe is a pure HTTP client + numpy
# decoder (NO GPU work, NO DeepGEMM import), so it runs in a --rm probe container of the official
# nightly image with --network host to reach the loopback fork at 127.0.0.1:8194. Safe to run
# WHILE the p2route fork serves (no --gpus passed).
#
# Usage:
#   bash recipe/experiments/p2_routing_probe_run.sh [-- extra args]
#     -> /var/tmp/p2-routing/routing-summary.json + probe stdout/log
#
# Env overrides: BASE, OUT_DIR, IMAGE, LOG (see below).
set -u
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

IMAGE="${IMAGE:-vllm/vllm-openai:nightly}"
SCRIPT="${SCRIPT:-$REPO_DIR/recipe/experiments/p2_routing_probe.py}"
BASE="${BASE:-http://127.0.0.1:8194}"
OUT_DIR="${OUT_DIR:-/var/tmp/p2-routing}"
LOG="${LOG:-$OUT_DIR/probe-run.log}"
mkdir -p "$OUT_DIR" || { echo "cannot create $OUT_DIR"; exit 1; }

log(){ echo "[p2-routing] $*"; }

log "probe container launching: image=$IMAGE script=$SCRIPT base=$BASE out=$OUT_DIR"
log "real output goes to $LOG and the container stdout (docker logs not used — --rm)"
# NOTE: probe needs NO GPU and NO DeepGEMM import -> no R-116 JIT fault exposure.
#   --network host          reach the fork published on the host loopback (127.0.0.1:8194)
#   -v OUT_DIR:OUT_DIR      summary + .npy decode rows land on the host
#   --rm                    ephemeral
docker run --rm --network host \
  -v "$SCRIPT":/probe.py:ro \
  -v "$OUT_DIR":/out \
  --entrypoint python3 "$IMAGE" /probe.py \
  --base "$BASE" --out /out "$@" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
log "probe exit rc=$rc"
exit "$rc"
