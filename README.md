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

The Windows x64 release is built universal where the toolchains allow it:

- **CPU:** 14 runtime-selected variants — x64 baseline, SSE4.2, Sandy Bridge, Ivy Bridge,
  Piledriver, Haswell (AVX2/FMA/F16C), Skylake-X, Cannon Lake, Cascade Lake (AVX-512 VNNI),
  Ice Lake, Cooper Lake (AVX-512 BF16), Zen 4, Alder Lake (AVX-VNNI), and Sapphire Rapids
  (**AMX-TILE + AMX-INT8**).
- **CUDA modern (`cu133`):** native SASS for `sm_86`, `sm_89`, `sm_120a`, `sm_121a`, plus
  `compute_75`, `compute_80` and `compute_90` PTX; Turing through Blackwell.
- **CUDA legacy (`cu124`):** native SASS for `sm_61` (GTX 1050 Ti / Pascal), `sm_86`, `sm_89`,
  plus PTX for `compute_50`, `compute_70`, `compute_75`, `compute_80` and `compute_90`;
  Maxwell/Pascal through Hopper.
- **Vulkan:** any Vulkan 1.2+ device. NVIDIA RTX 4090 was physically verified; Intel integrated
  and other devices are build-compatible but were not all physically validated.
- **CPU-only:** works without CUDA or Vulkan; the runtime selects the best CPU variant.

Use the `cu133` archive for Turing/Ampere/Ada/Blackwell, and the `cu124` archive for
Maxwell/Pascal/GTX 1050 Ti or for a single archive that also covers Ampere/Ada/Hopper.
Both include CPU and Vulkan.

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

The `oss-release` profile builds the modern CUDA 13.3 fat library, all MSVC CPU variants,
Vulkan and the server. Outputs land in `build-oss-release\bin`.

Legacy CUDA 12.4 (Pascal / GTX 1050 Ti through Hopper):

```powershell
cmake --preset oss-release-cu124
cmake --build --preset oss-release-cu124
```

Extra CPU variants that MSVC cannot compile (Sapphire Rapids AMX, Zen4, Cooper Lake,
Ivy Bridge, Piledriver) are built with Clang 19:

```powershell
cmake --preset oss-cpu-amx
cmake --build --preset oss-cpu-amx
# copy the extra ggml-cpu-*.dll files next to the release binaries
```

Adjust the CUDA toolkit paths or `CMAKE_CUDA_ARCHITECTURES` in the presets for your environment.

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
