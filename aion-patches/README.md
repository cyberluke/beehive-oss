# Aion architecture patch provenance

Retained upstream patch used as the starting point for the native Aion port.

| | |
|---|---|
| Source | `https://huggingface.co/AtomicChat/Aion-1.0-Instruct-2.3B-GGUF/resolve/main/aion-port.patch` |
| Repository | `AtomicChat/Aion-1.0-Instruct-2.3B-GGUF` |
| Repository revision | `e6e2c239ebfcf3b3d6dd084ee104a965d5000e7e` |
| Patch file | `aion-port.patch` |
| Patch SHA-256 | `6ef3d54edefbc28ceee5bc14f3b8048a8771577c0800c6427acdf706a889e8b` |
| Upstream base | llama.cpp `bafa0420c1e57edf04d71587d32fe57d45df7b95` |
| Fetched | 2026-12-01 |

Refresh:

```powershell
curl.exe -L "https://huggingface.co/AtomicChat/Aion-1.0-Instruct-2.3B-GGUF/resolve/main/aion-port.patch" `
  -o aion-patches/aion-port.patch
```

The patch is not applied at build time and is not compiled. The adapted,
reviewable implementation is in the BeeLlama source tree; see `docs/aion.md`.
