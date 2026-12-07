# WTKF model-format inventory — F:\_MODELS and D:\_MODELS

Date: 2026-11-27
Scope: all GGUF files under `F:\_MODELS` and `D:\_MODELS`; metadata and tensor
headers only. Actual tensor types were read from the GGUF header, not inferred
from filenames. The machine-readable result is
`benches/wukong-cpu/results/model-inventory-20261127.json`.

## Load-tested models

All load tests used `build-wukong-verify` / `llama-bench` on CPU (`-ngl 0`,
8 threads, default policy), outside the immutable release artifact.

| Model | Size | Context | Actual tensor types | Load |
|---|---:|---:|---|---|
| `LiquidAI/LFM3-Omni-2B-Q8_0` | 1.72 GiB | 128k | F32:133, Q8_0:154 | PASS, `lfm3 1.7B Q8_0` |
| `EEU/Qwen2.5-1.5B-Q5_K_M` | 1.05 GiB | 32k | F32:141, Q5_K:168, Q6_K:29 | PASS, `qwen2 1.5B Q5_K - Medium` |
| `mradermacher/LFM3-Omni-2B-RP-heretic-Q6_K` | 1.33 GiB | 128k | F32:133, Q6_K:154 | PASS, `lfm3 1.7B Q6_K` |
| `mradermacher/Qwen3.5-4B-GLB-3D-Coder-MTP-Q4_K_S` | 2.45 GiB | 262k | F32:184, Q4_K:248, Q5_K:8, Q6_K:1 | PASS, `qwen35 4B Q4_K - Small` |
| `mradermacher/Huihui-Qwen3.5-4B-IQ4_XS` | 2.28 GiB | 262k | F32:177, IQ4_XS:236, Q5_K:12, Q6_K:1 | PASS, `qwen35 4B IQ4_XS - 4.25 bpw` |
| `prithivMLmods/Qwen3-VL-8B-Instruct-abliterated-v2 Q5_K_M` | 5.45 GiB | 262k | F32:145, Q5_K:217, Q6_K:37 | PASS, `qwen3vl 8B Q5_K - Medium` |

Selected SHA-256 values (full set in
`benches/wukong-cpu/results/model-hashes-20261127.json`):

```text
LFM3-Omni-2B-Q8_0
59118F661EAACB93D204723D76355B53347F0940B508C11412F6290FD49158D4

Qwen3.5-4B-GLB-3D-Coder-MTP-Q4_K_S
19F04CF74A7B6977C20698F8DFB48BAE0E38D819ACE3763F37C7BCD0EE1CFAF1

Qwen2.5-1.5B-Q5_K_M
22ED311A24BE1840C2B3FD61B056781B0C0DBD6002E6E666CEE6B2614591187A

LFM3-Omni-2B-RP-heretic-Q6_K
A8E8435CDB0AE3C03AD6D77EAC76D8B9D9FE61E1A0A3D7E8D984ED4D8184378D

Huihui-Qwen3.5-4B-IQ4_XS
31BB3A1CE37E03E861E4FDBA3BF7EEA94B1B33DD9EEC9A83907FCA8D71A338DE

Qwen3-VL-8B-Instruct-abliterated-v2-Q5_K_M
F97C0AAE3B5A4A8D3C0C1C966E86A33A0CEEDDC06171D0856476A525A356EBEA
```

## Actual format coverage

### Q8_0 (P0)

Present in seven LFM3-family files (all `F32` norms + `Q8_0` matrices):
`Duckets/LFM3-VL-2B-BrowserAgent`, `LiquidAI/LFM3-Omni-2B`,
`mohommed/LFM3-1.7B-Frontier-SmartAgent`,
`mradermacher/LFM3-1.7B-egoboost`, `ragraph/LFM3-Omni-2B-RP-heretic`,
`webmp3/Sakura-LFM3-VL-2B-Uncensored`, and
`abliter8-ai/LFM3-VL-2B-Abliter8`.

### Q4_K (P1)

The available Q4_K files are **mixed Q4_K_S**, not a model-wide Q4_K assumption:

- `Qwen3.5-4B-GLB-3D-Coder-MTP-Repacked.Q4_K_S`: Q4_K 248, Q5_K 8, Q6_K 1.
- `ToriiGate-0.5.Q4_K_S`: Q4_K 241, Q5_K 8, Q6_K 1.
- `Qwen3.5-4B-3D-Coder-MTP.Q4_K_S`: Q4_K 248, Q5_K 8, Q6_K 1.

The Qwen3.5-4B MTP variants contain `blk.32.nextn.*` tensors
(`eh_proj.weight` Q4_K, norms F32), so they exercise both mixed Q4_K dispatch
and MTP tensor loading. No standalone `Q4_K_M` model exists in these two roots.
The repo-local `models/gemma-3-4b-it-Q4_K_M.gguf` was not used for acceptance;
the F:/D: inventory is authoritative for this report.

### Q5_K (P1)

- `Qwen3-VL-8B-Instruct-abliterated-v2.Q5_K_M`: Q5_K 217, Q6_K 37, F32 145.
- `Qwen2.5-1.5B-Instruct-abliterated-Q5_K_M`: Q5_K 168, Q6_K 29, F32 141.

### Q6_K (P1)

- `LFM3-Omni-2B-RP-heretic.i1-Q6_K`: Q6_K 154, F32 133.
- `LFM3-VL-2B-heretic-Q6_K`: Q6_K 154, F32 133.

### IQ4_XS / IQ4_NL (P2)

- `Huihui-Qwen3.5-4B-abliterated.IQ4_XS`: IQ4_XS 236, Q5_K 12, Q6_K 1.
- `QwQ-openhands-Code-32B.i1-IQ4_XS`: IQ4_XS 385, Q5_K 64, Q6_K 1.
- `WaifuGemma4-26b-a4b-v1.i1-IQ4_XS`: IQ4_XS 205, **IQ4_NL 60**, Q6_K 1.
  This is the only IQ4_NL source, and it is mixed; no pure IQ4_NL model is
  present.

### IQ3 / IQ2 (P3)

- `ThinkingCap-Qwen3.8-27B-RCO-4.2bpw`: IQ2_S 31, IQ3_S 68, IQ3_XXS 55,
  IQ4_XS 157, Q5_K 61, Q6_K 24, Q8_0 14, BF16 96, F32 360.
- `TerminalTraj-32B.i1-IQ3_M`: actual IQ3_S 313, Q4_K 136, Q6_K 1.
- `JoyFox-Qwen3.6-35B-A3B-RP-Aggressive.i1-IQ3_M`: actual IQ3_S 380,
  Q4_K 62, Q6_K 1.
  The `IQ3_M` filename is a preset label; the actual tensors are IQ3_S plus
  Q4_K. This is a required dispatch distinction.

### Missing formats in these roots

No Q4_0, Q4_1, Q5_0, Q5_1, Q2_K or Q3_K tensors were found. A Q8_0 8B model was
also not found; the only 8B target is Qwen3-VL-8B Q5_K_M. If those formats are
required for WTKF-01 acceptance, they need to be sourced separately.

## Multimodal status

`Qwen3-VL-8B-Instruct-abliterated-v2` has:
- architecture `qwen3vl`, 36 blocks, hidden 4096, context 262144;
- a separate 1.16 GiB F16/F32 `mmproj`;
- Q5_K model weights (no Q8_0 variant).

Both LFM3-Omni-2B Q8_0 + F16 mmproj and Qwen3-VL-8B Q5_K_M + F16 mmproj were
verified through the classic `llama-server --no-beehive` OpenAI-compatible chat
endpoint with an image data URL. LFM3 answered at context 2048. Qwen3-VL needed
context >=8192 for the 4K test image (4096 returned `exceed_context_size_error`);
at 8192 it answered the image prompt successfully. The server processes were
stopped after the test. The earlier direct `llama-cli` image attempt produced no
output and was not used as evidence.

## Recommended WTKF test matrix

### Fast CPU validation (fits ordinary workstation RAM)

- Q8_0: `LFM3-Omni-2B-Q8_0` (1.72 GiB).
- Q5_K: `Qwen2.5-1.5B-Q5_K_M` (1.05 GiB).
- Q6_K: `LFM3-Omni-2B-RP-heretic-Q6_K` (1.33 GiB).
- Q4_K mixed: `Qwen3.5-4B-GLB-3D-Coder-MTP-Q4_K_S` (2.45 GiB); inspect per-tensor
  Q5_K/Q6_K fallbacks.
- IQ4_XS: `Huihui-Qwen3.5-4B-IQ4_XS` (2.28 GiB).

### 8B / cache-exceeding

- `Qwen3-VL-8B-Instruct-abliterated-v2-Q5_K_M` (5.45 GiB) plus mmproj.
- Compare against the same model's existing Q5_K path; do not claim Q8_0
  acceptance for this model.

### Large / advanced (only on a machine with enough RAM)

- `WaifuGemma4-26b-a4b-v1-IQ4_XS` (14 GiB, IQ4_NL + IQ4_XS).
- `ThinkingCap-Qwen3.8-27B-RCO-4.2bpw` (14.3 GiB, IQ2/IQ3/IQ4/Q5/Q6/Q8 mix).
- `TerminalTraj-32B-i1-IQ3_M` / `JoyFox-Qwen3.6-35B-A3B-IQ3_M` (13.8/14.7 GiB,
  actual IQ3_S + Q4_K).

These large models were inventoried but not load-tested in this pass.

## Q4_K delivery status

The Q4_K_S finetune is the first non-Q8 delivery fixture. Q4_K now measures
native vs Q4_Kx8 automatically at model load (>=10% margin required before
changing layout); there is no opt-in switch. The Q4_Kx8 path has a canonical
`to_native` inverse, proven at 427/427 byte-identical on ToriiGate-0.5 and
426/426 emitted base tensors on the Qwen3.5 MTP finetune. See
`docs/wtkf-lowbit-q4k.md` and `benches/wukong-cpu/results/q4k-policy-20261127.json`.

Q5_K and Q6_K remain native on x86; IQ4_XS remains native. No Q5_K/Q6_K or
IQ4_XS speedup is claimed from this inventory.

## WTKF consequences

1. Dispatch must be per tensor, not per filename: Q4_K_S, Q5_K_M and IQ3_M
   presets all contain mixed types.
2. Q4_K is the first P1 kernel target; the available Q4_K_S model is suitable
   for real mixed-dispatch testing.
3. IQ4_NL coverage requires the 26B Waifu model; do not treat IQ4_XS results as
   IQ4_NL evidence.
4. Qwen3-VL-8B is a Q5_K target, not Q8_0; use it for cache-exceeding and
   temporal/multimodal work, with mmproj.
5. Qwen3.5-4B MTP is the available speculative-lane fixture; Qwen3-VL-8B has no
   local MTP/Eagle3 draft.
