#!/bin/bash
# p2_routing_refine_run.sh — P2.3 refinement analysis runner (companion to p2_routing_probe_run.sh).
#
# Runs recipe/experiments/p2_routing_refine.py inside the official nightly image (host python has
# no numpy). Pure .npy analysis — NO GPU, NO network, NO DeepGEMM import. Safe to run anytime.
#
# Usage: bash recipe/experiments/p2_routing_refine_run.sh
set -u
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGE="${IMAGE:-vllm/vllm-openai:nightly}"
DATA="${DATA:-/var/tmp/p2-routing}"
SCRIPT="${SCRIPT:-$REPO_DIR/recipe/experiments/p2_routing_refine.py}"
docker run --rm -v "$DATA":/data:ro -v "$SCRIPT":/refine.py:ro \
  --entrypoint python3 "$IMAGE" /refine.py
