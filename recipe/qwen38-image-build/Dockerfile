FROM vllm/vllm-openai:qwen38-flash-next
COPY ple_layer.py /usr/local/lib/python3.12/dist-packages/vllm/models/qwen3_8_flash_next/nvidia/ple_layer.py
RUN python3 -c "import ast;ast.parse(open('/usr/local/lib/python3.12/dist-packages/vllm/models/qwen3_8_flash_next/nvidia/ple_layer.py').read());print('ok')"
