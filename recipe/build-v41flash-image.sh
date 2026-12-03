#!/bin/bash
# build-v41flash-image.sh
# Builds vllm/vllm-openai:v0.31.0-cu129-tcfix = the official v0.31.0-cu129 image plus a
# 3-line guard patch for a vLLM v0.31.0 packaging bug found 2026-10-13 (R-043).
#
# THE BUG (measured, pensive): the official v0.31.0-cu129 image ships a torchcodec wheel
# built against CUDA 13 — torchcodec/libtorchcodec_image.so carries DT_NEEDED + DT_VERNEED
# for libcudart.so.13 and libnvrtc.so.13, which a cu12.9 image cannot provide (versioned
# symbols; a cu12->cu13 symlink fails with "version `libcudart.so.13' not found" — tested).
# `import torchcodec` therefore raises OSError at import time. vLLM's guards
# (vllm/multimodal/media/audio.py, vllm/multimodal/video_decoders/torchcodec.py,
# vllm/utils/import_utils.py:check_torchcodec_available) catch only
# (ImportError, RuntimeError) — so EVERY serve launch on this image that reaches the
# multimodal import chain crashes (DeepSeek-V4.1-Flash is image-text-to-text, so it does).
#
# THE FIX: widen the three guards to also catch OSError. torchcodec then degrades to
# PlaceholderModule; audio backends fall back (soundfile is tried first in "auto" order),
# video loses the torchcodec decoder, and IMAGE decoding is PIL-based and unaffected.
# P12: derived FROM the official image, no third-party code/weights.
# Alternative (untested, note): vllm/vllm-openai:cu134-nightly (2026-10-12) — official
# cu13.4 build where the cu13 torchcodec should match; use if audio/video input matters.
#
# Usage: bash recipe/build-v41flash-image.sh
# Env:   BASE_IMAGE (default vllm/vllm-openai:v0.31.0-cu129)
#        IMAGE      (default vllm/vllm-openai:v0.31.0-cu129-tcfix)
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$REPO_DIR/recipe/v41flash-image-build"
BASE_IMAGE="${BASE_IMAGE:-vllm/vllm-openai:v0.31.0-cu129}"
IMAGE="${IMAGE:-vllm/vllm-openai:v0.31.0-cu129-tcfix}"

log(){ echo "[v41flash-build] $*"; }
die(){ log "ERROR: $*"; exit 1; }

docker image inspect "$BASE_IMAGE" >/dev/null 2>&1 \
  || die "base $BASE_IMAGE not present locally (docker pull it first — ~37 GB)"

mkdir -p "$BUILD_DIR"

# Loud-fail guards (P4): the sed needles were verified unique (count 1 each) in the base
# image 2026-10-13; the in-build greps re-verify after patching, and tcfix-check.py runs
# the exact import that crashed on the stock image, so a drifted vLLM layout can never
# produce a silently-unpatched image.
cat > "$BUILD_DIR/tcfix-check.py" <<'EOF'
import vllm.multimodal.media.audio as a          # the module that crashed on the stock image
import vllm.multimodal.video_decoders.torchcodec as v
import vllm
from vllm.model_executor.models import registry
archs = set(registry.ModelRegistry.get_supported_archs())
assert "DeepseekV41ForCausalLM" in archs, "DeepseekV41ForCausalLM regressed"
assert "DSparkV41DraftModel" in archs, "DSparkV41DraftModel regressed"
print("tcfix build gate: PASS (vllm", vllm.__version__,
      "| audio AudioDecoder =", a.AudioDecoder,
      "| video VideoDecoder placeholder =", type(v.VideoDecoder).__name__, ")")
EOF

cat > "$BUILD_DIR/Dockerfile" <<'EOF'
FROM vllm/vllm-openai:v0.31.0-cu129

# Pensive local patch (2026-10-13, R-043): the v0.31.0-cu129 image ships a torchcodec
# wheel built for cu13 (libtorchcodec_image.so needs versioned libcudart.so.13 /
# libnvrtc.so.13 symbols absent from this cu12.9 image). `import torchcodec` raises
# OSError; vLLM's guards catch only (ImportError, RuntimeError), so serve launches on
# multimodal models crash at the vllm.multimodal import chain. Widen the guards so
# torchcodec degrades gracefully (audio falls back to soundfile/pyav, video loses the
# torchcodec decoder; image decoding is PIL-based and unaffected).
COPY tcfix-check.py /tmp/tcfix-check.py
RUN set -eux; \
    sed -i 's/except (ImportError, RuntimeError) as exc:/except (ImportError, RuntimeError, OSError) as exc:/' \
        /usr/local/lib/python3.12/dist-packages/vllm/multimodal/media/audio.py; \
    sed -i 's/except (ImportError, RuntimeError):/except (ImportError, RuntimeError, OSError):/' \
        /usr/local/lib/python3.12/dist-packages/vllm/multimodal/video_decoders/torchcodec.py; \
    sed -i 's/    except RuntimeError as e:/    except (RuntimeError, OSError) as e:/' \
        /usr/local/lib/python3.12/dist-packages/vllm/utils/import_utils.py; \
    grep -q 'except (ImportError, RuntimeError, OSError) as exc:' \
        /usr/local/lib/python3.12/dist-packages/vllm/multimodal/media/audio.py; \
    grep -q 'except (ImportError, RuntimeError, OSError):' \
        /usr/local/lib/python3.12/dist-packages/vllm/multimodal/video_decoders/torchcodec.py; \
    grep -q 'except (RuntimeError, OSError) as e:' \
        /usr/local/lib/python3.12/dist-packages/vllm/utils/import_utils.py; \
    python3 /tmp/tcfix-check.py; \
    rm /tmp/tcfix-check.py
EOF

log "building $IMAGE (one RUN layer over local base — fast) ..."
docker build -f "$BUILD_DIR/Dockerfile" -t "$IMAGE" "$BUILD_DIR" || die "docker build failed"

# Post-build readback (P4): the import that crashed on the stock image must pass here.
docker run --rm --entrypoint python3 "$IMAGE" -c '
import vllm.multimodal.media.audio as a
print("POSTBUILD_OK: multimodal audio module imports; AudioDecoder =", a.AudioDecoder)
' || die "post-build import gate failed — do NOT use this image"

log "done: $IMAGE (verify arch registration is in the build output above; re-check with the launcher's --check)"
