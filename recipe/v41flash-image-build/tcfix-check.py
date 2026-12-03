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
