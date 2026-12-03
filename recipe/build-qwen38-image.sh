#!/bin/bash
# build-qwen38-image.sh
# Explicit, self-contained builder for the Qwen3.8-Flash-Next serving images.
#
# The base image `vllm/vllm-openai:qwen38-flash-next` is a PUBLIC Docker Hub tag
# (vllm org; x86_64/cu130 variant, ~8.6 GB, vLLM 0.1.dev20073+g8e685d198). The
# `-patched` variant was historically built ad hoc in /tmp/patched-build/ (volatile —
# lost on OS reinstall). This script makes that build reproducible and puts the
# build context in the repo (recipe/qwen38-image-build/), not /tmp.
#
# What it builds:
#   1. vllm/vllm-openai:qwen38-flash-next-patched
#      = base + patched ple_layer.py (FP8-PLE-selector, vLLM issue #54765).
#      The patch makes _get_ple_embedding_quant_method() return the FP8 PLE
#      embedding method when VLLM_QWEN38_PLE_FP8_SCALE=1 and the PLE shard is
#      not in the quant_config ignored list (ModelOpt NVFP4 checkpoints carry an
#      FP8 ngram_embedding table + one global weight_scale).
#      Required by BOTH recipes (NVFP4 + FP8) — see serve-qwen38-flash-next-{nvfp4,fp8}.sh.
#   2. powertrip-capture:local (telemetry container; optional for serving).
#
# Usage:
#   bash recipe/build-qwen38-image.sh            # build both (skips what exists)
#   bash recipe/build-qwen38-image.sh --vllm     # serve image only
#   bash recipe/build-qwen38-image.sh --capture  # telemetry image only
#
# Env:
#   BASE_IMAGE   default vllm/vllm-openai:qwen38-flash-next
#   IMAGE        default vllm/vllm-openai:qwen38-flash-next-patched
#   PULL_BASE=0  skip docker pull (use locally present base)
#
# P4 note: the original ad-hoc patcher printed "patched" even when the needle
# didn't match (silent no-op). This script fails loudly if the patch marker is
# absent after building, and prints the in-image vLLM version to compare against
# the proven 0.1.dev20073+g8e685d198.

set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO_DIR/recipe/qwen38-image-build}"
BASE_IMAGE="${BASE_IMAGE:-vllm/vllm-openai:qwen38-flash-next}"
IMAGE="${IMAGE:-vllm/vllm-openai:qwen38-flash-next-patched}"
PULL_BASE="${PULL_BASE:-1}"
PLE_PATH_IN_IMAGE="/usr/local/lib/python3.12/dist-packages/vllm/models/qwen3_8_flash_next/nvidia/ple_layer.py"

log(){ echo "[qwen38-build] $*"; }
die(){ log "ERROR: $*"; exit 1; }

build_vllm(){
  if docker image inspect "$IMAGE" >/dev/null 2>&1; then
    log "image $IMAGE already present — verifying patch marker"
    verify_patch
    return 0
  fi

  if [ "$PULL_BASE" = "1" ]; then
    if ! docker image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
      log "pulling base image $BASE_IMAGE (~8.6 GB) ..."
      docker pull "$BASE_IMAGE" || die "docker pull $BASE_IMAGE failed"
    fi
  else
    docker image inspect "$BASE_IMAGE" >/dev/null 2>&1 \
      || die "base $BASE_IMAGE not present locally and PULL_BASE=0"
  fi

  mkdir -p "$BUILD_DIR"

  # 1. Extract pristine ple_layer.py from the base (if we don't already have one).
  if [ ! -f "$BUILD_DIR/ple_layer.py" ]; then
    log "extracting pristine ple_layer.py from $BASE_IMAGE"
    docker run --rm --entrypoint bash "$BASE_IMAGE" \
      -c "cat $PLE_PATH_IN_IMAGE" > "$BUILD_DIR/ple_layer.py" \
      || die "could not extract $PLE_PATH_IN_IMAGE — path may have moved in this base; check with: docker run --rm $BASE_IMAGE python3 -c \"import vllm, pathlib; print(pathlib.Path(vllm.__file__).parent)\""
    [ -s "$BUILD_DIR/ple_layer.py" ] || die "extracted ple_layer.py is empty"
  fi

  # 2. Apply the FP8-PLE selector patch if not already present.
  if grep -q "VLLM_QWEN38_PLE_FP8_SCALE" "$BUILD_DIR/ple_layer.py"; then
    log "patch already present in $BUILD_DIR/ple_layer.py"
  else
    log "patching _get_ple_embedding_quant_method for FP8 PLE selection"
    # RE-BASED 2026-10-05: the 2026-09 patch inserted the env-gated block AFTER
    # the `isinstance(quant_config, Fp8Config)` guard — fine on the September
    # code, unreachable on the current image where that guard returns None for
    # MIXED_PRECISION (NVFP4) configs first. The block now inserts BEFORE the
    # guard, so it fires for NVFP4 (where it matters) and is a behavior no-op
    # for pure-FP8 checkpoints (same method the function's tail already returns).
    python3 - "$BUILD_DIR/ple_layer.py" <<'PY' || die "patch script failed"
import sys, ast
p = sys.argv[1]
s = open(p).read()
if "import os" not in s:
    s = s.replace("import math", "import math\nimport os", 1)
needle = '''    """Select global-scale FP8 only for quantized PLE checkpoint shards."""

    if not isinstance(quant_config, Fp8Config):
        return None'''
if needle not in s:
    print("NEEDLE_NOT_FOUND: ple_layer.py drifted again in this base image; manual patch required", file=sys.stderr)
    sys.exit(1)
block = '''    """Select global-scale FP8 only for quantized PLE checkpoint shards."""

    # ModelOpt NVFP4 (MIXED_PRECISION) checkpoints can carry an FP8 PLE table
    # with one global ngram_embedding.weight_scale; opt in via env.
    # vLLM #54765 — MUST run before the Fp8Config guard below.
    if os.getenv("VLLM_QWEN38_PLE_FP8_SCALE","").lower() in ("1","true"):
        ignored = getattr(quant_config, "ignored_layers", None) or []
        sp = f"{prefix}.shard_"
        if not any(prefix.startswith(n.rstrip("*")) for n in ignored) and \\
           not any(n.startswith(sp) for n in ignored):
            return Qwen3_8FlashNextPLEFp8EmbeddingMethod()

    if not isinstance(quant_config, Fp8Config):
        return None'''
s = s.replace(needle, block, 1)
ast.parse(s)  # loud, not silent: fail the build if the patch produces invalid python
open(p, "w").write(s)
print("patched + syntax-checked")
PY
    grep -q "VLLM_QWEN38_PLE_FP8_SCALE" "$BUILD_DIR/ple_layer.py" \
      || die "patch verification failed — marker not found after patch"
  fi

  # 3. Build.
  {
    echo "FROM $BASE_IMAGE"
    echo "COPY ple_layer.py $PLE_PATH_IN_IMAGE"
    echo "RUN python3 -c \"import ast;ast.parse(open('$PLE_PATH_IN_IMAGE').read());print('ok')\""
  } > "$BUILD_DIR/Dockerfile"
  docker build -f "$BUILD_DIR/Dockerfile" -t "$IMAGE" "$BUILD_DIR" || die "docker build failed"

  verify_patch
}

verify_patch(){
  log "verifying in-image patch marker + vLLM version ..."
  docker run --rm --entrypoint bash "$IMAGE" -c "
    grep -c VLLM_QWEN38_PLE_FP8_SCALE $PLE_PATH_IN_IMAGE
  " >/dev/null 2>&1 || die "patch marker MISSING in $IMAGE — rebuild will silently serve the buggy selector"
  local ver
  ver="$(docker run --rm --entrypoint python3 "$IMAGE" -c 'import vllm; print(vllm.__version__)' 2>/dev/null)"
  [ -n "$ver" ] || die "could not read vLLM version from $IMAGE"
  log "in-image vLLM version: $ver (proven reference: 0.1.dev20073+g8e685d198 — if these differ materially, re-validate with --dummy before serving)"
}

build_capture(){
  if docker image inspect powertrip-capture:local >/dev/null 2>&1; then
    log "powertrip-capture:local already present"
    return 0
  fi
  log "building powertrip-capture:local from $REPO_DIR/Dockerfile.powertrip-capture"
  docker build -f "$REPO_DIR/Dockerfile.powertrip-capture" -t powertrip-capture:local "$REPO_DIR" \
    || die "powertrip-capture build failed"
}

case "${1:--}" in
  --vllm)    build_vllm ;;
  --capture) build_capture ;;
  -|"" )     build_vllm; build_capture ;;
  *) die "usage: $0 [--vllm|--capture]" ;;
esac
log "done"
