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
