# WTKF low-bit delivery — Q4_K automatic load-time selection

Date: 2026-11-27

## Scope

This is the first non-Q8 delivery after the accepted Q8_0 AVX2 4x4 baseline.
It targets the available Qwen3.5-4B-GLB-3D-Coder-MTP Q4_K_S finetune and the
actual mixed tensor types in that file:

```text
Q4_K 248, Q5_K 8, Q6_K 1, F32 184
```

The immutable Q8_0 4x4 artifact is not modified:

```text
release-packages/beellama-v0.4.4-wukong-4x4-win64-cpu.zip
A114625357A2950E6830210976E66939700F966524BCE25822033F54D032119A
```

## Q4_K automatic selection

On AVX2, Q4_K measures the representative matrix **at model load** and chooses
native Q4_K or Q4_Kx8 CPU_REPACK automatically. There is no opt-in switch.

- The calibration uses the actual K dimension (capped at 4096), eight output
  columns, a q8_K activation and the existing native/Q4_Kx8 kernels.
- Q4_Kx8 is selected only if its measured cost is at least 10% below native.
- The decision is cached for the process.
- Unsupported shapes fall back to native.

On the Q4_K_S finetune the measured result was:

```text
cpu-repack: Q4_K auto n=2560 native=0.406us repack=0.438us choose=native
```

Other types (Q5_K, Q6_K, IQ4_XS) remain native because no x86 CPU_REPACK path
is currently qualified for them.

## Canonical Q4_K inverse

The automatically selected Q4_Kx8 path implements a canonical `to_native`
inverse for `block_q4_Kx8`. This lets `llama_model_save_to_file` and
`get_tensor` expose canonical Q4_K bytes instead of aborting.

On ToriiGate-0.5 Q4_K_S, the emitted tensors are **427/427 byte-identical**
(`bad=0`, no missing/extra). On the Qwen3.5-4B MTP Q4_K_S finetune, the emitted
base tensors are 426/426 byte-identical; the current model-save path omits the
15 `blk.32.nextn.*` MTP tensors, which is a separate save-path limitation.

## Actual dispatch

The default Q4_K run selected native after load-time measurement:

```text
cpu-repack: Q4_K auto n=2560 native=0.406us repack=0.438us choose=native
```

If the measurement selects Q4_Kx8, the log becomes:

```text
cpu-repack: Q4_K auto n=... native=...us repack=...us choose=repack
cpu-repack: selected Q4_K 8x8 Q8_K kernel
repack: repack tensor blk.0.attn_gate.weight with q4_K_8x8
```

## Measured evidence

All CPU-only, 8 threads. Values are tok/s.

| Run | Native prefill | Q4_Kx8 prefill | Native decode | Q4_Kx8 decode |
|---|---:|---:|---:|---:|
| 10-rep P-core pinned | 63.29 | 77.53 | 4.68 | 4.86 |
| 5-rep P-core pinned | 91.35 | 64.36 | 6.48 | 7.01 |
| Controlled 5x3 median | 102.04 | 108.69 | 8.11 | 6.74 |

The direction changes with host contention. Auto-selection therefore uses a
bounded local measurement rather than a fixed policy. On this workstation the
Q4_K_S calibration selected native.

## Numerical and regression checks

- `test-wukong-q8-kernels`, `test-quantize-fns`, `test-barrier`,
  `test-backend-ops-seed-static`: PASS.
- Q4_K_S loads and runs with the automatic policy.
- Q4_Kx8 canonical save: ToriiGate 427/427 byte-identical; Qwen3.5 MTP base
  426/426 byte-identical, MTP nextn omitted by the existing save path.
- Q8_0 4x4 dispatch remains unchanged.

## Q5_K / Q6_K / IQ4_XS baseline

These were loaded and benchmarked native; no CPU_REPACK promotion is claimed.

| Model | Prefill tok/s | Decode tok/s |
|---|---:|---:|
| Qwen2.5-1.5B-Q5_K_M | 211.64 | 23.60 |
| LFM3-Omni-2B-Q6_K | 209.70 | 18.23 |
| Huihui-Qwen3.5-4B-IQ4_XS | 127.61 | 9.95 |

These are 3-rep measurements under normal host load, not acceptance-grade
comparisons. Q5_K/Q6_K and IQ4_XS still need optimized x86 kernels before any
speed claim.

## Remaining work

- Q5_K and Q6_K x86 execution remains native; no CPU_REPACK promotion.
- IQ4_XS remains native; only mixed IQ4_NL has an AVX2 8x8 path.
- Q4_Kx8 calibration is a bounded local measurement; a clean-window result can
  be added later without changing the policy.
- Full runtime CUDA/Vulkan packaging remains outstanding.

CPU-only low-bit validation artifact: `release-packages/beellama-v0.4.4-wtqf-lowbit-win64-cpu.zip`, SHA-256 `A275325225299421445218F264BD0E37018F90F443A6E89930EA89E85AD9CE51`.

AAF decision: `9c85a1d2-0ea8-4f60-abb0-2cea2a40b68b`
