# Attribution and provenance

CyberLuke's Beehive Open Source Edition is built on public open-source work.

## llama.cpp

Copyright (c) 2023-2026 The ggml authors. MIT License. See `LICENSE`.
Upstream: https://github.com/ggml-org/llama.cpp

## BeeLlama.cpp

Copyright (c) Anbeeld and contributors. MIT License. See `LICENSE`.
Public baseline: Anbeeld/BeeLlama.cpp tag `v0.5.0`, commit
`ac9c54dfeab0a240fb7608478bf2bb9468882c5f`.
Upstream: https://github.com/Anbeeld/beellama.cpp

Inherited functionality includes the BeeLlama KVarN KV-cache compression, standard low-bit KV
formats, speculative decoding, prompt-cache reuse, quantization/KLD tools, the OpenAI-compatible
server and the unified build conventions.

## Microsoft Aion

Microsoft Aion-1.0-Instruct-2.3B, Copyright (c) Microsoft Corporation. MIT License.
Reference implementation used for the native architecture: `modeling_aion_instruct.py` and
`configuration_aion_instruct.py` from https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B
(revision `28902cbfd9f4e0347d6c853aa1301f5d559b2fc0`). See `licenses/LICENSE-AION` and
`licenses/NOTICE-AION`.

## LLGuidance

LLGuidance, Copyright (c) Microsoft Corporation. MIT License. See `licenses/LICENSE-LLGUIDANCE`.
Pinned dependency: https://github.com/guidance-ai/llguidance v1.0.1,
commit `d795912fedc7d393de740177ea9ea761e7905774`. It provides the constrained/structured
generation backend used by the existing upstream sampler integration.

## AtomicChat Aion port patch

The architecture patch `aion-port.patch` from
https://huggingface.co/AtomicChat/Aion-1.0-Instruct-2.3B-GGUF (revision
`e6e2c239ebfcf3b3d6dd084ee104a965d5000e7e`) was used as a starting point and adapted to this tree.
It is retained at `aion-patches/aion-port.patch` for provenance. It is not compiled at build time.

## Community Aion derivatives

Community-abliterated Aion GGUF models (for example OpenIntelligenceNet's Aion Abliterated Extreme)
are third-party derivatives of the Microsoft model. Their model cards, licenses and notices remain
with their repositories. This repository contains architecture support and conversion code only; it
does not distribute model weights.

## Windows runtime libraries

The Windows distributions include redistributable runtime DLLs required by the CPU variants:
`libomp140.x86_64.dll` (LLVM OpenMP runtime, Apache-2.0 WITH LLVM-exception), and the
Microsoft Visual C++ runtime (`vcomp140.dll`, `msvcp140.dll`, `vcruntime140.dll`,
`concrt140.dll`) under the Microsoft Visual Studio redistributable terms. They are included
only to make the unified CPU + Vulkan + CUDA distribution run without a separate toolchain
installation.

## CyberLuke's Beehive contributions

Aion native integration, Beehive executable branding and the unified OSS release profile are
contributed by CyberLuke under the repository's MIT license.

CyberLuke's Beehive Open Source Edition is independent software. It is not affiliated with or
endorsed by Microsoft, Anbeeld, AtomicChat or the ggml authors.
