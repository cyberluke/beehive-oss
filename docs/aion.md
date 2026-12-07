# Aion Instruct (native BeeLlama architecture)

Status: **implemented, built, and verified on CUDA** (RTX 4090, sm_89). The
abliterated Q8_0 model is loaded through the in-process Beehive engine and is
selectable from `D:\_MODELS`.

## Model

| | |
|---|---|
| Model | `OpenIntelligenceNet/Aion-1.0-Instruct-2.3B-Abliterated-Extreme-GGUF` |
| File | `Aion-1.0-Instruct-2.3B-Abliterated-Q8_0.gguf` |
| Size | 2,440,508,736 bytes |
| SHA-256 | `6408b43d8b56b4d94d95b590e4abb51e6cbcf56f48379c81e2bb5dfc88c5a2ec` |
| Repo revision | `ec78c8eb01c477df2b545a4aed14ea9d9bc82c1a` |
| Local path | `D:\_MODELS\Aion 2.3B Abliterated Extreme.gguf` (hardlink into the repo model dir) |
| Params | 2,288,831,488 |
| Quantization | Q8_0 (`llama_model_ftype`, reported at runtime) |
| Context | 32,768 trained / 32,768 configured |

The local file was verified against the Hugging Face `X-Linked-ETag`
(SHA-256) and is exposed to NAI Browser discovery as
`aion-2-3b-abliterated-extreme` with the display name
**Aion 2.3B Abliterated Extreme**.

## Architecture

Microsoft Aion Instruct is a Qwen3-style dense decoder with hybrid attention:

- 28 layers: 21 sliding-window (2,048 tokens) + 7 full-attention layers.
- GQA: 24 query heads / 8 KV heads, head dim 128.
- QK RMSNorm, SwiGLU FFN (2,048 / 8,192), tied input/output embeddings.
- RoPE theta 32,000. Full-attention layers use YaRN x16 from the 2,048-token
  original context; sliding-window layers use plain RoPE.
- Native context 32,768. Special tokens include `<|tool|>`, `<|/tool|>`,
  `<|tool_call|>`, `<|/tool_call|>`, and `<|tool_response|>`.

Implementation:

- `src/models/aion.cpp` — graph, per-layer SWA pattern, per-layer-type RoPE.
- `src/models/models.h` — `llama_model_aion`.
- `src/llama-arch.{h,cpp}` — `LLM_ARCH_AION` / `"aion"`.
- `src/llama-model.cpp` — model factory and NeoX rope type.
- `conversion/aion.py` — Safetensors-to-GGUF converter (`layer_types` ->
  `aion.attention.sliding_window_pattern`, sliding window).
- `gguf-py/gguf/constants.py` — `MODEL_ARCH.AION` and tensor list.
- `conversion/__init__.py` — `AionInstructForCausalLM` registration.
- `tests/test-llama-archs.cpp` — architecture test coverage.

The AtomicChat patch was used as the starting point, not applied blindly. It
was based on upstream `bafa0420c1e57edf04d71587d32fe57d45df7b95`; the fork is
at `553ba0eb88107863261d9f157b9447db89bee30f` plus its own customizations. The
port adapts the newer `build_rope`/`get_rope_params` API to this tree's
`ggml_rope_ext` + `get_rope_freq_base`/`get_rope_freq_scale` helpers and uses the
fork's `load_swa_pattern()`.

## Build

Verified artifact:

```
build-win-ext-full\bin\beehive-server.exe
```

Configuration: MSVC 2022, Release, Ninja, CUDA 13.3, `CMAKE_CUDA_ARCHITECTURES=89`,
Vulkan enabled. The same graph compiles for the CPU backend; only CUDA was
exercised at runtime in this pass.

Rebuild command (from a VS 2022 x64 prompt). CMake target names keep their
upstream `llama-*` names; the produced executable is `beehive-server.exe`
(see `docs/beehive-binaries.md` for the full mapping):

```powershell
cmake --preset oss-release
cmake --build --preset oss-release --target llama-server
```

## Server usage

Launch Aion with `beehive-server.exe` (`-m`):

```powershell
build-oss-release\bin\beehive-server.exe -m ".\models\Aion-1.0-Instruct-2.3B-Abliterated-Q8_0.gguf" `
  --host 127.0.0.1 --port 8123 --ctx-size 32768 --n-gpu-layers 999 --flash-attn on --parallel 1 --metrics
```

`GET /v1/models` now carries the operational metadata for each loaded model:
`name`/`display_name`, `path`, `quantization`, `context_length`,
`n_ctx_train`, `n_params`, `size`, `backend`, and
`capabilities.{completion,tool_calls,multimodal}`. The default display name is
the model file stem when no explicit name is supplied. `GET /metrics?model=<id>`
works in Beehive mode in addition to the existing JSON-body dispatch.

Launcher and smoke test:

```powershell
powershell -File scripts/launch-beehive-aion.ps1
powershell -File scripts/aion-beehive-smoke.ps1
```

Live runtime observed on 2026-12-01:

- Engine: `127.0.0.1:8123`, `--beehive`, `--metrics`, 32,768 ctx, F16 KV.
- Model: `aion-2-3b-abliterated-extreme`, Q8_0, backend `CUDA0`, load ~13.4 s.
- Chat: `"BEEHIVE OK"` / `"The capital of France is Paris."`.
- Native tool call: `finish_reason=tool_calls`, `get_weather({"city":"Prague"})`
  and `get_time({"city":"Tokyo"})`.
- Tool-result follow-up: model consumed the tool result and produced the final
  answer (`7°C`, clear, 11 km/h).
- Hybrid attention past the 2,048-token window: 4,047-token prompt completed in
  463 ms, output `OK`.
- Metrics: `GET /metrics?model=aion-2-3b-abliterated-extreme` -> 200.

## Upstream sources and notices

- Base model: `microsoft/Aion-1.0-Instruct-2.3B`, revision
  `28902cbfd9f4e0347d6c853aa1301f5d559b2fc0`, MIT (`licenses/LICENSE-AION`).
- Architecture patch: `AtomicChat/Aion-1.0-Instruct-2.3B-GGUF` revision
  `e6e2c239ebfcf3b3d6dd084ee104a965d5000e7e`, file `aion-port.patch`
  (SHA-256 `6ef3d54edefbc28ceee5bc14f3b8048a8771577c0800c6427acdf706a889e8b`),
  based on upstream llama.cpp `bafa0420c1e57edf04d71587d32fe57d45df7b95`.
- Abliterated derivative: `OpenIntelligenceNet/Aion-1.0-Instruct-2.3B-Abliterated-Extreme-GGUF`,
  revision `ec78c8eb01c477df2b545a4aed14ea9d9bc82c1a`. The derivative model's
  notices remain with its repository; this tree keeps the MIT base license and
  the provenance above.
- The patch file is retained at `aion-patches/aion-port.patch` for reproducible
  porting; it is not compiled at build time.

No external inference service, gateway, or Python inference server is used.
Python is only used for offline conversion and GGUF inspection.
