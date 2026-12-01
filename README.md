# CyberLuke's Beehive — Open Source Edition

**Local GGUF inference with native Microsoft Aion support, Beehive-branded tools and one unified CPU + Vulkan + CUDA distribution.**

CyberLuke's Beehive Open Source Edition is a focused, independently buildable inference engine built on
[Anbeeld's BeeLlama.cpp](https://github.com/Anbeeld/beellama.cpp) v0.5.0, which in turn builds on
[llama.cpp](https://github.com/ggml-org/llama.cpp). It keeps the upstream engine and adds:

- Native **Microsoft Aion Instruct** architecture support (`aion` GGUF).
- Compatible original and community-abliterated Aion models.
- Hugging Face → GGUF conversion for Aion.
- One distribution containing **CPU variants + Vulkan + CUDA**.
- Inherited BeeLlama optimizations: KVarN KV-cache compression, standard low-bit KV formats,
  speculative decoding, prompt-cache reuse, quantization tools and the OpenAI-compatible server.
- Existing upstream multimodal image/audio inference through `mtmd`.
- Structured generation with llguidance and JSON Schema (upstream integration, pinned v1.0.1).
- Consistently branded executables: `beehive-server`, `beehive-cli`, `beehive-bench`,
  `beehive-quantize`, `beehive-tokenize`, and the rest of the Beehive tool set.

The Premium edition (multi-model orchestration, cross-model deduplication, temporal media analysis,
native capability adapters and proprietary CPU work) is a separate private product. This repository
contains only the Open Source Edition.

## Release identity

- Beehive product version: **0.1.0-oss**
- Edition: **Open Source**
- Upstream engine: **BeeLlama.cpp 0.5.0** (`ac9c54dfeab0a240fb7608478bf2bb9468882c5f`)
- Distribution: Windows x64, unified CPU variants + Vulkan + CUDA


## Hardware compatibility

Verified for this Windows x64 release: Intel Core Ultra 9 (CPU), NVIDIA RTX 4090 (CUDA),
and NVIDIA RTX 4090 (Vulkan). The CUDA build embeds `sm_89` device code; other NVIDIA
architectures require rebuilding with the matching `CMAKE_CUDA_ARCHITECTURES` value.
Other Vulkan devices are build-compatible and expected to work, but were not physically
validated in this release.

The server is API-first: the embedded web UI is intentionally omitted. Health, metrics,
OpenAI-compatible chat/completions, streaming, tools and structured generation are the
supported interfaces.

## Requirements

- Windows 10/11 x64 for the shipped unified build.
- Visual Studio 2022 with the C++ desktop workload, CMake 3.24+ and Ninja.
- NVIDIA CUDA Toolkit 13.3 for the CUDA backend.
- Vulkan SDK for the Vulkan backend.
- Python 3.10+ for conversion and quantization utilities (inference is native C++).

CPU-only builds work without CUDA or Vulkan; the `oss-release` preset enables all three.

## Build

```powershell
cmake --preset oss-release
cmake --build --preset oss-release
```

The profile uses the existing unified accelerator configuration: dynamic backend loading,
all CPU variants, CUDA FlashAttention/KVarN kernels and Vulkan. Outputs land in
`build-oss-release\bin`.

If your CUDA toolkit lives elsewhere, override `CMAKE_CUDA_COMPILER` (or `CUDA_PATH`) in the preset.
The CUDA architecture defaults to `89-real` for the RTX 4090; set `CMAKE_CUDA_ARCHITECTURES`
for other GPUs.

## Run

```powershell
build-oss-release\bin\beehive-server.exe `
  -m "D:\models\Aion-1.0-Instruct-2.3B-Abliterated-Q8_0.gguf" `
  -c 32768 -ngl 99 `
  --host 127.0.0.1 --port 8123
```

Chat with the OpenAI-compatible API:

```powershell
curl.exe http://127.0.0.1:8123/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d "{\"model\":\"aion\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello in one sentence.\"}]}"
```

Backend selection and discovery are the upstream runtime mechanisms:

```powershell
build-oss-release\bin\beehive-server.exe --list-devices
# Force a backend/device:
build-oss-release\bin\beehive-server.exe -m model.gguf -ngl 99 --device CUDA0
build-oss-release\bin\beehive-server.exe -m model.gguf --device Vulkan0
build-oss-release\bin\beehive-server.exe -m model.gguf --device CPU
```

`-ngl 99` offloads to the selected GPU; use `-ngl 0` for CPU-only inference.

## Aion models

Native Aion support accepts standard `aion` architecture GGUFs, including:

- [Microsoft Aion-1.0-Instruct-2.3B](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B) (original).
- Compatible community-abliterated Aion GGUF variants, such as
  [OpenIntelligenceNet Aion Abliterated Extreme](https://huggingface.co/OpenIntelligenceNet/Aion-1.0-Instruct-2.3B-Abliterated-Extreme-GGUF).
- Independently prepared Aion GGUFs produced with the converter in this repository.

Model downloads are intentionally left to the user. Install the Hugging Face CLI and fetch a file:

```powershell
hf download OpenIntelligenceNet/Aion-1.0-Instruct-2.3B-Abliterated-Extreme-GGUF `
  Aion-1.0-Instruct-2.3B-Abliterated-Q8_0.gguf --local-dir .\models\aion
```

Aion’s hybrid 21 sliding-window / 7 full-attention layout, per-head QK RMSNorm, tied embeddings,
32,768-token context and per-layer RoPE behavior are implemented natively; see
[`docs/aion.md`](docs/aion.md).

## Conversion and quantization

```powershell
python -m pip install -r requirements.txt
python convert_hf_to_gguf.py .\Aion-1.0-Instruct-2.3B --outfile aion-f16.gguf --outtype f16
build-oss-release\bin\beehive-quantize.exe aion-f16.gguf aion-q8_0.gguf Q8_0
```

The converter writes the `aion` architecture, tensor names, sliding-window pattern and RoPE metadata
used by the native runtime.

## Beehive executables

| Executable | Purpose |
|---|---|
| `beehive-server` | OpenAI-compatible HTTP server (upstream router mode supported) |
| `beehive-cli` | Interactive command-line inference |
| `beehive-bench` | Performance benchmark |
| `beehive-quantize` | GGUF quantization |
| `beehive-tokenize` | Tokenizer utility |
| `beehive-perplexity` | Perplexity/KLD measurement |
| `beehive-gguf-split` | GGUF split utility |
| `beehive-mtmd-cli` | Multimodal image/audio CLI |
| `beehive` | Unified command dispatcher |

See [`docs/beehive-binaries.md`](docs/beehive-binaries.md) for the complete output-name policy.
CMake target names keep their upstream `llama-*` names, so `--target llama-server` still builds
`beehive-server`.

## License and attribution

This project is MIT-licensed. See [`LICENSE`](LICENSE), [`licenses/LICENSE-AION`](licenses/LICENSE-AION),
[`licenses/NOTICE-AION`](licenses/NOTICE-AION) and [`ATTRIBUTION.md`](ATTRIBUTION.md).

- **llama.cpp** — The ggml authors, MIT.
- **BeeLlama.cpp** — Anbeeld, MIT; public baseline `ac9c54dfeab0a240fb7608478bf2bb9468882c5f`
  (v0.5.0).
- **Microsoft Aion** — Microsoft Corporation, MIT. Architecture and conversion support are derived
  from Microsoft’s reference implementation.
- **AtomicChat Aion port patch** — retained at `aion-patches/aion-port.patch` for provenance.
- **Community Aion derivatives** — their model cards and notices remain with their repositories.
- **CyberLuke's Beehive contributions** — Aion integration, Beehive branding and unified release profile.

CyberLuke's Beehive Open Source Edition is independent software. It is not affiliated with or endorsed
by Microsoft, Anbeeld, AtomicChat or the ggml authors.
