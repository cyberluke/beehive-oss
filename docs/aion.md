# Aion Instruct (native Beehive architecture)

Microsoft Aion Instruct is supported natively by CyberLuke's Beehive Open Source Edition.
The implementation is shared with the Premium edition and is based on Microsoft's reference
`modeling_aion_instruct.py`; the AtomicChat port patch was used as a starting point and adapted to
this tree.

## Architecture

- Dense decoder, 28 layers: 21 sliding-window (2,048 tokens) + 7 full-attention layers.
- GQA: 24 query heads / 8 KV heads, head dim 128.
- Per-head QK RMSNorm; SwiGLU FFN (2,048 / 8,192); tied input/output embeddings.
- RoPE theta 32,000. Full-attention layers use YaRN x16 from the 2,048-token original context;
  sliding-window layers use plain RoPE.
- Native context: 32,768 tokens.
- Special tokens include `<|tool|>`, `<|/tool|>`, `<|tool_call|>`, `<|/tool_call|>` and
  `<|tool_response|>`; the official chat template embedded in the GGUF is used by the server.

Implementation files:

- `src/models/aion.cpp` — graph, hybrid SWA pattern, per-layer-type RoPE.
- `src/models/models.h` — `llama_model_aion`.
- `src/llama-arch.{h,cpp}` — `LLM_ARCH_AION` / `"aion"`.
- `src/llama-model.cpp` — model factory and NeoX rope type.
- `conversion/aion.py` — Safetensors-to-GGUF conversion.
- `gguf-py/gguf/constants.py` — architecture and tensor list.
- `tests/test-llama-archs.cpp` — architecture test coverage.
- `licenses/LICENSE-AION`, `licenses/NOTICE-AION` — notices.

## Supported models

- Microsoft `Aion-1.0-Instruct-2.3B` and compatible Aion Instruct checkpoints.
- Community-abliterated Aion GGUF variants that preserve the `aion` architecture and tensor names.
- Aion GGUFs produced by `convert_hf_to_gguf.py` from this repository.

Quantization is standard GGUF: Q8_0, Q6_K, Q5_K, Q4_K and the other quant types supported by
`beehive-quantize`. The reference Q8_0 file is about 2.44 GB.

## Run

```powershell
build-oss-release\bin\beehive-server.exe `
  -m "D:\models\aion\Aion-1.0-Instruct-2.3B-Abliterated-Q8_0.gguf" `
  -c 32768 -ngl 99 --host 127.0.0.1 --port 8123
```

CPU: `-ngl 0 --device CPU`. Vulkan: `--device Vulkan0 -ngl 99`. CUDA: `--device CUDA0 -ngl 99`.

## Convert

```powershell
python -m pip install -r requirements.txt
python convert_hf_to_gguf.py .\Aion-1.0-Instruct-2.3B --outfile aion-f16.gguf --outtype f16
build-oss-release\bin\beehive-quantize.exe aion-f16.gguf aion-q8_0.gguf Q8_0
```

## Provenance

- Base model: `microsoft/Aion-1.0-Instruct-2.3B`, MIT, revision
  `28902cbfd9f4e0347d6c853aa1301f5d559b2fc0`.
- Architecture patch: `AtomicChat/Aion-1.0-Instruct-2.3B-GGUF`, `aion-port.patch`, revision
  `e6e2c239ebfcf3b3d6dd084ee104a965d5000e7e`, based on llama.cpp
  `bafa0420c1e57edf04d71587d32fe57d45df7b95`.
- The retained patch is at `aion-patches/aion-port.patch` (SHA-256
  `6ef3d54edefbc28ceee5bc14f3b8048a8771577c0800c6427acdf706a889e8b`).
- Abliterated variants are third-party derivatives; their model cards and notices remain with their
  repositories. No model weights are distributed in this source repository.
