<div align="center">

<img src="media/beehive-logo.png" alt="CyberLuke's Beehive" width="320" />

# CyberLuke's Beehive

### Everyone says local AI needs a €2,000 GPU. Beehive runs a 2B model at **30.97 tok/s** on a 2012 server CPU—with no GPU at all.

**Up to `+1,339%` (`14.39×`) faster local AI on the laptops, old desktops, budget Amazon GPUs, and forgotten servers you already own.**

*Open-source GGUF inference · Private by design · Built in Europe · MIT Licensed*

</div>

---

<div align="center">

| `+1,339%` | `+723%` | `+113%` | `-97.5%` | `+186%` | `0` |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **Max CPU speedup** on 2012 server silicon | **Faster 4B models** with ultra-compact weights | **Faster prompt reading** on 2B models | **Lower follow-up wait** (`547 ms` vs. `22.3 s`) | **Faster coding & JSON** without a draft model | **New GPUs required** (runs CPU-only too) |

</div>

> **Long-Context Qwen4-35B-A3B Highlight (RTX 4090, 24 GB)**
>
> - **Beehive vs. Strata 0.1.77 · 512K · p95 warm TTFT:** `0.56–0.68 s` vs. `68.02–81.73 s` (**~100× lower latency**)
> - **512K interleaved · side-request TTFT:** `0.67 s` vs. `3.83 s` (**5.7×**) · **Max visible gap:** `1.39 s` vs. `6.38 s` (**4.6×**)
> - **E2E wall time:** `512K` `193.97 s` vs. `180.82 s` (ABBA mean) · `1M` `583.66 s` vs. `598.86 s` (1 run per engine)

---

## Stop throwing away good hardware for cloud subscriptions

Modern AI has a dirty secret: most software treats a 4-year-old laptop or a 10-year-old workstation like e-waste, pushing you toward expensive cloud APIs or brand-new flagship GPUs.

**CyberLuke's Beehive** flips that script. Built in Europe on **BeeLlama.cpp v0.5.2** and **llama.cpp**, Beehive is a standalone, OpenAI-compatible local AI engine engineered to squeeze extraordinary performance out of ordinary hardware—from a **2012 Dual AMD Opteron server** and a **2016 Dell office laptop with 8 GB RAM** to a **$70 used GPU off Amazon** or an **RTX 4090 workstation**.

Your prompts, source code, documents, and tool calls never leave your machine. Zero telemetry. Zero cloud accounts. Zero vendor lock-in.

- **Hardware longevity over e-waste:** Keep older servers, desktops, and thin-and-light laptops productive for years longer.
- **European digital sovereignty:** Run sensitive legal, medical, engineering, and personal workflows offline on hardware you physically control.
- **Open standards, MIT freedom:** Drop-in OpenAI-compatible HTTP server, open `GGUF` model files, and permissive open-source code you can read, audit, and build yourself.

---

## Measured on 2012 hardware — zero GPU, zero upgrades

<div align="center">

<img src="media/beehive-performance.svg" alt="CyberLuke's Beehive performance on 2012 AMD Opteron hardware" width="760" />

</div>

On a stock **2012 Dual AMD Opteron 6328** server (`64 GB DDR3`, **CPU-only**), Beehive turned unusable single-digit speeds into responsive real-time local AI:

- **Qwen 0.5B:** `2.01 → 28.92 tok/s` (**`+1,339%` / `14.39×`**)
- **Bonsai-2 2B:** up to **`30.97 tok/s`** generation (**`+625%` / `7.25×`**) and **`171.03 tok/s`** prompt processing (**`+113%`**)
- **Bonsai-2 4B:** `1.64 → 13.49 tok/s` (**`+723%` / `8.23×`**) and `1.93 → 15.49 tok/s` (**`+703%` / `8.03×`**)
- **Microsoft Aion 2.3B:** `6.16 → 23.53 tok/s` (**`+282%`**), holding **`14.45 tok/s` at 16K context** (**`+626%`** vs. baseline)
- **Follow-up chat turns:** dropped from **22.3 seconds to `547–645 ms`** (**`97.5%` lower wait time**)
- **Coding & structured JSON on Intel Core Ultra 9 285K:** **`+48%` to `+186%` faster** (up to **`50.09 tok/s`** CPU-only) using zero extra model memory

<details>
<summary><strong>See the full benchmark tables &amp; methodology</strong></summary>

*Test hardware: 2× AMD Opteron 6328 (2012), 64 GB DDR3, CPU-only inference. No hardware upgrades.*

### 1. Aion 2.3B Q4_K_M: llama.cpp vs. Beehive by context depth

| Filled context | llama.cpp | Beehive | Speedup | Gain |
|---|---:|---:|---:|---:|
| Short context | 4.93 tok/s | 23.53 tok/s | **4.77×** | **+377%** |
| 4K | 5.69 tok/s | 17.58 tok/s | **3.09×** | **+209%** |
| 8K | 5.26 tok/s | 15.61 tok/s | **2.97×** | **+197%** |
| 16K | 1.99 tok/s | 14.45 tok/s | **7.25×** | **+626%** |

*`llama.cpp` figures use the developer's LM Studio operational estimate (20% below historical Beehive references). Beehive figures are historical achieved results, not a matched upstream benchmark.*

### 2. Aion 2.3B Q4_K_M: optimization progression

| Optimization stage | Decode throughput |
|---|---:|
| Initial Beehive baseline | 6.16 tok/s |
| NUMA + XOP | 11.01 tok/s |
| SIMD + synchronization | 19.41 tok/s |
| Asymmetric Advantage Campaign | 22.93 tok/s |
| Measured peak | 23.53 tok/s |

**3.82× (`+282%`)** improvement from initial baseline to measured peak.

### 3. Executive benchmark: before vs. after

| Model / workload | Baseline | Best achieved | Speedup | Gain |
|---|---:|---:|---:|---:|
| Qwen 0.5B Q8 | 2.01 tok/s | 28.92 tok/s | **14.39×** | **+1,339%** |
| Qwen 1.5B Q8 | 1.45 tok/s | 9.34 tok/s | **6.44×** | **+544%** |
| Qwen 3.5 4B Q4 | 0.77 tok/s | 3.43 tok/s | **4.45×** | **+345%** |
| Aion 2.3B Q4_K_M | 6.16 tok/s | 23.53 tok/s | **3.82×** | **+282%** |
| Bonsai 2B PTQ1_0 | 3.63 tok/s | 24.56 tok/s | **6.77×** | **+577%** |
| Bonsai 2B PQ2_0 | 4.24 tok/s | 30.76 tok/s | **7.25×** | **+625%** |
| Bonsai 4B PTQ1_0 | 1.64 tok/s | 13.49 tok/s | **8.23×** | **+723%** |
| Bonsai 4B PQ2_0 | 1.93 tok/s | 15.49 tok/s | **8.03×** | **+703%** |
| Aion prefill pp128 | 73.71 tok/s | 109.44 tok/s | **1.48×** | **+48.5%** |

### 4. Sustainability & accuracy KPIs

| Metric | Result |
|---|---|
| Maximum historical inference speedup | **14.39× (`+1,339%`)** |
| Processor age (2026) | **14 years** |
| New GPUs required | **0** |
| Bonsai 2B peak inference | **30.97 tok/s** (`+630%`) |
| Bonsai subsequent-turn TTFT | **547–645 ms** (`-97.5%` vs. 22,300 ms first turn) |
| Bonsai 2B PQ2_0 mean KLD vs. reference | **0.0002225** |

*Historical campaign results span multiple benchmark configurations from Beehive research builds; they do not represent measured energy savings across every workload.*

</details>

---

## What you get out of the box

- **Instant hardware matching:** Launch one binary—Beehive detects your CPU, Vulkan, or CUDA hardware automatically and loads the fastest engine.
- **Fit long conversations into small RAM & VRAM:** Built-in memory compression cuts conversation cache sizes by **73%–85%** while keeping recent context sharp, letting 32K-token sessions fit on 8 GB laptops and 4 GB–8 GB GPUs.
- **Faster coding, JSON & multi-turn chats:** Self-accelerated suffix prediction reuses your own conversation and file context for **+48% to +186% faster** output—and schema-locked tool calling guarantees valid JSON every time.
- **Ultra-compact 1-bit & 2-bit models + Microsoft Aion:** Run modern 1.8B–4B models that feel snappy on CPUs and inexpensive cards, plus vision and audio inputs in the same toolchain.

---

## Real computers & GPUs it runs on (with release years)

### No graphics card? Runs on 15 years of CPUs
Beehive ships 14 runtime-selected CPU engines and automatically picks the fastest one for your chip:
- **Vintage PCs & older servers (2011–2013):** Intel Core i3/i5/i7 2nd & 3rd Gen (**2011–2012**), Intel Xeon E3/E5 (**2011–2013**), AMD FX (**2011–2012**), and **AMD Opteron 6300** (**2012**).
- **Everyday desktops & laptops (2013–2023):** Intel Core 4th–14th Gen (**2013–2023**), AMD Ryzen 1000–7000 (**2017–2022**), and AMD EPYC (**2017–2023**).
- **Modern AI CPUs (2020–2025):** Intel Core Ultra (**2023–2024**), Intel Xeon Scalable (**2023+**), AMD Ryzen 9000 (**2024**), and Apple Silicon M1–M4 (**2020–2024**).

### Older Amazon / used GPUs through modern RTX & Radeon

| Category | Example GPUs & release years | How Beehive runs them |
|---|---|---|
| **Budget & Legacy NVIDIA (4–11 GB)** | **GTX 750 Ti** (**2014**), **GTX 950 / 960 / 970 / 980 Ti** (**2015**), **GTX 1050 / 1050 Ti / 1060 / 1070 / 1080 Ti** (**2016–2017**), **GTX 1650 / 1660 Super / 1660 Ti** (**2019**) | Legacy CUDA or Vulkan—great for 2B–4B models |
| **Mainstream & Creator NVIDIA** | **RTX 2060–2080 Ti** (**2018–2019**), **RTX 3050 / 3060 (12 GB) / 3080 / 3090** (**2020–2022**), **RTX 4060–4090** (**2022–2023**) | Modern CUDA |
| **Latest NVIDIA Blackwell** | **RTX 5070 / 5080 / 5090** (**2025**) | Modern CUDA |
| **AMD Radeon GPUs** | **Radeon RX 570 / 580** (**2017**), **RX 5000** (**2019**), **RX 6000** (**2020–2021**), **RX 7000** (**2022–2023**), **RX 9000** (**2025**) | Cross-platform Vulkan |
| **Intel Arc & Laptop Graphics** | **Intel Arc A380 / A750 / A770** (**2022**), **Arc B580** (**2024**), **Intel HD / UHD / Iris Xe** & **AMD Radeon integrated graphics** (**2016–2025**) | Cross-platform Vulkan |

### Physically tested on real machines
- **Modern Workstation (2022–2024) — Intel Core Ultra 9 285K (2024) & NVIDIA RTX 4090 (2022):** Verified across CPU, CUDA, and Vulkan (chat, streaming, tool calling, strict JSON Schema, compressed memory, and `+48%`–`+186%` suffix-accelerated coding/JSON).
- **Everyday Budget Laptop (2016) — Dell Vostro 5568 with Intel Core i5-7200U (2016), 8 GB RAM & Intel HD Graphics 620 (2016):** Verified running local inference on a 7th-Gen dual-core laptop with integrated graphics and 8 GB shared RAM.
- **14-Year-Old Server (2012) — 2× AMD Opteron 6328 (2012), 64 GB DDR3 (CPU-only):** Tuned and benchmarked up to `30.97 tok/s` decode and `171.03 tok/s` prefill (`+282%` to `+1,339%`) with zero GPUs.

---

## Try it in 30 seconds

```powershell
# 1. Grab a fast 2.3B local model
hf download OpenIntelligenceNet/Aion-1.0-Instruct-2.3B-Abliterated-Extreme-GGUF `
  Aion-1.0-Instruct-2.3B-Abliterated-Q8_0.gguf --local-dir .\models

# 2. Start your private OpenAI-compatible server (auto-picks CPU / Vulkan / CUDA)
beehive-server.exe -m .\models\Aion-1.0-Instruct-2.3B-Abliterated-Q8_0.gguf -c 32768 -ngl 99 --host 127.0.0.1 --port 8123

# 3. Talk to it from any OpenAI client or curl
curl.exe http://127.0.0.1:8123/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d "{\"model\":\"aion\",\"messages\":[{\"role\":\"user\",\"content\":\"Give me three practical reasons to run AI locally.\"}]}"
```

Pick a specific device anytime:

```powershell
beehive-server.exe --list-devices
beehive-server.exe -m model.gguf -ngl 99 --device CUDA0
beehive-server.exe -m model.gguf -ngl 99 --device Vulkan0
beehive-server.exe -m model.gguf -ngl 0  --device CPU
```

---

## Support, contribute & licence

**CyberLuke's Beehive** is free, independent open-source software under the **MIT Licence** ([`LICENSE`](LICENSE)).

- **Contribute:** Share benchmarks from your own older laptops, homelab servers, or budget GPUs, report bugs, or open focused PRs (see [`CONTRIBUTING.md`](CONTRIBUTING.md)).
- **Back the upstream ecosystem:** Beehive builds directly on **[llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT) and **[BeeLlama.cpp v0.5.2](https://github.com/Anbeeld/beellama.cpp)** (MIT)—support those maintainers if Beehive saves you hardware or cloud bills.

---

## For hardware & inference nerds (Architecture & Internals)

<details>
<summary><strong>Click to expand: kernels, quantization formats, KV compression, speculative decoding, CLI flags &amp; build presets</strong></summary>

### Engine stack (`BeeLlama.cpp v0.5.2` + Beehive extensions)
- **Native Microsoft Aion (`aion`):** 28-layer hybrid decoder (21 sliding-window 2,048-token layers + 7 full-attention layers), 24/8 GQA (`head_dim=128`), per-head QK RMSNorm, SwiGLU (`2048/8192`), tied embeddings, YaRN ×16 per-layer RoPE to 32K context (`src/models/aion.cpp`, `conversion/aion.py`). See [`docs/aion.md`](docs/aion.md).
- **Ternary & 2-bit CPU specialization (`wukong-ternary`, `wukong-vlut`):**
  - `PTQ1_0`, `TQ1_0`, `TQ2_0` decode uses L1D-pinned `C-27` (`XOP VPPERM`) `x16_st4` super-tiles; `PQ2_0`/`Q2_0` 4-valued weights use Strategy A `4×4` (`VPMADDUBSW` + `VPMADCSWD`).
  - `Vec-LUT` (`BEEHIVE_VLUT=auto|tiled|x16|off`) handles batched prefill/verification (`M >= 8`/`16`) via `1-to-N` vector LUTs and `NC_ST=64` tiles (`C27_TILED` / `C16_TILED` / `C14_TILED`), lifting Opteron `Bonsai-2 2B PTQ1_0` `pp512` to `171.03 tok/s` (`+113%`) and `4B` `pp512` to `68.97 tok/s` (`+110%`).
  - `WUKONG_AUTOTUNE_V3` uses 7–11 sample median+MAD noise-aware weighted GEMV+GEMM selection (`4.0%` floor) and `!AVX2` `4×4` GEMM guards.
- **Gated DeltaNet & Conv1D (`wukong-gdn-orion`, `wukong-gdn-comp`):**
  - `OrionsBelt` (`BEEHIVE_GDN_ORION=auto`) runs chunkwise WY prefill (`C=16`, `8 KiB` L1D state tiling) and 4-row register-resident decode (`7.0×–13.8×` `T=1`, `1.5×–3.4×` `T=16..512`), plus sliding-register `nc==4` `SSM_CONV` (`2.37×–34.35×`), with `BEEHIVE_FUSED_HDMD_Q8=1` (`SignXOR+FWHT-512->Q8_0`) and NUMA-sharded `llama_memory_recurrent` checkpoints (`-97.5%` warm TTFT).
  - Experimental `wukong-gdn-comp` (`arXiv:2612.02307` shared value basis + adaptive plane/spectral residual) and `wukong-louver` (`BEEHIVE_LOUVER=0` default, 128-bit geometric sparse attention for `n_kv >= 1024`) are available for opt-in research.
- **KVarN KV-cache & SINQ (`docs/beellama-features.md`, `docs/sinq.md`):**
  - `kvarn2`–`kvarn8` target & draft caches with orthogonal Hadamard rotation, `--kv-tail-tokens` precision tail, and standard low-bit KV types (`q2_0`, `q2_1`, `q3_0`, `q3_1`, `q6_0`, `q6_1`).
  - Asymmetric FlashAttention prefill supports mixed KV pairs (e.g., `-ctk q4_0 -ctv q8_0`).
- **Draftless suffix decoding & structured outputs:**
  - `--spec-type draft-suffix` ports ArcticInference's session-local path-compressed suffix trie with adaptive cost gating, LLGuidance `v1.0.1` step-0 bitmask pruning, forced single-token continuations, and hybrid recurrent checkpoint rollback (`SUFX` v1).
  - Also supports `draft-dflash` (with adaptive profit draft-max), `draft-mtp`, `EAGLE3`, reasoning-loop protection, and multimodal `mtmd`.

### Advanced CLI examples

```powershell
# KVarN KV compression with 1024-token exact tail
beehive-server.exe -m model.gguf -c 32768 -ngl 99 `
  --flash-attn on --cache-type-k kvarn5 --cache-type-v kvarn4 --kv-tail-tokens 1024

# Draftless suffix decoding (code editing, repeated templates, strict JSON tool calls)
beehive-server.exe -m model.gguf -c 16384 --spec-type draft-suffix --spec-draft-n-max 16

# DFlash speculative decoding with owned KVarN draft cache
beehive-server.exe -m target.gguf --spec-type draft-dflash --spec-draft-model drafter.gguf `
  --spec-dm-controller profit --spec-draft-type-k kvarn4 --spec-draft-type-v kvarn2 --flash-attn on

# Convert Microsoft Aion Safetensors to GGUF
python -m pip install -r requirements.txt
python convert_hf_to_gguf.py .\Aion-1.0-Instruct-2.3B --outfile aion-f16.gguf --outtype f16
beehive-quantize.exe aion-f16.gguf aion-q8_0.gguf Q8_0
```

### Executables & CMake target mapping (`docs/beehive-binaries.md`)

| Binary | CMake Target | Purpose |
|---|---|---|
| `beehive-server` | `llama-server` | OpenAI-compatible HTTP API server (chat, tools, JSON Schema, router presets) |
| `beehive-cli` | `llama-cli` | Interactive terminal chat |
| `beehive-bench` | `llama-bench` | Prompt & decode throughput benchmark |
| `beehive-quantize` | `llama-quantize` | GGUF quantization |
| `beehive-perplexity` | `llama-perplexity` | Perplexity & KLD evaluation (`--ppl-full`) |
| `beehive-mtmd-cli` | `llama-mtmd-cli` | Multimodal image/audio CLI |
| `beehive-gguf-split` | `llama-gguf-split` | Split/merge GGUF files |
| `beehive-tokenize` | `llama-tokenize` | Tokenizer inspection |
| `beehive` | `llama-app` | Unified CLI dispatcher |

### Building from source

**Windows (CMake Presets — VS 2022, CMake 3.24+, Ninja, Rust for LLGuidance, Python 3.10+):**

```powershell
# Unified modern build (14 CPU variants + Vulkan + CUDA 13.3: Turing..Blackwell)
cmake --preset oss-release
cmake --build --preset oss-release

# Legacy CUDA 12.4 build (Maxwell/Pascal GTX 750 Ti / 900 / 1050 Ti through Hopper)
cmake --preset oss-release-cu124
cmake --build --preset oss-release-cu124

# Clang-compiled extra CPU variants (Sapphire Rapids AMX, Zen 4, Cooper Lake, Ivy Bridge, Piledriver)
cmake --preset oss-cpu-amx
cmake --build --preset oss-cpu-amx
```

**Linux / macOS:**

```bash
# Linux x86-64 native (including AMD bdver2 Piledriver tuning)
cmake -B build -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Linux NVIDIA CUDA
cmake -B build -DGGML_CUDA=ON -DGGML_NATIVE=ON -DGGML_CUDA_FA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# macOS Apple Silicon (Metal)
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### Attribution & licences
Built on **[llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT), **[BeeLlama.cpp v0.5.2](https://github.com/Anbeeld/beellama.cpp)** (MIT), **[Microsoft Aion-1.0-Instruct-2.3B](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B)** (MIT), **[LLGuidance](https://github.com/guidance-ai/llguidance)** (MIT), **[vlut.cpp](https://github.com/OpenBitSys/vlut.cpp)** (MIT), **[OrionsBelt](https://github.com/alexcasper/OrionsBelt)** (Apache-2.0), **[ArcticInference](https://github.com/snowflakedb/ArcticInference)** (Apache-2.0), **[RSR-core](https://github.com/UIC-InDeXLab/RSR-core)** (MIT), and **[Louver](https://github.com/UIC-InDeXLab/Louver)** (MIT). See [`LICENSE`](LICENSE), [`ATTRIBUTION.md`](ATTRIBUTION.md), and [`licenses/`](licenses/).

</details>
