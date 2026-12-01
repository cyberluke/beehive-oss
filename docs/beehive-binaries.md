# Beehive binary names

All user-facing executable outputs are branded `beehive*`. CMake target names stay
upstream-compatible (`llama-server`, `llama-cli`, ...), so existing build commands such as
`cmake --build build --target llama-server` keep working; only the produced file name changes.

| CMake target | Produced file |
|---|---|
| `llama-app` | `beehive` |
| `llama-server` | `beehive-server` |
| `llama-cli` | `beehive-cli` |
| `llama-completion` | `beehive-completion` |
| `llama-bench` | `beehive-bench` |
| `llama-perplexity` | `beehive-perplexity` |
| `llama-quantize` | `beehive-quantize` |
| `llama-tokenize` | `beehive-tokenize` |
| `llama-imatrix` | `beehive-imatrix` |
| `llama-gguf` | `beehive-gguf` |
| `llama-gguf-split` | `beehive-gguf-split` |
| `llama-gguf-hash` | `beehive-gguf-hash` |
| `llama-mtmd-cli` | `beehive-mtmd-cli` |
| `llama-mtmd-debug` | `beehive-mtmd-debug` |
| `llama-*` (other tools) | `beehive-*` |
| `llama-server-impl` | `beehive-server-impl` |
| `llama-*-impl` | `beehive-*-impl` |

The rule is applied recursively to every CMake executable and private implementation library whose
output name starts with `llama`.

## Libraries

Private implementation libraries are branded (`beehive-server-impl.dll`, ...). The public C API
libraries keep their upstream ABI names (`llama.dll`, `llama-common.dll`), as do `mtmd.dll` and
`ggml*.dll`. The `beehive-*` executables load them from the same `bin` directory.

## Verify

```powershell
Get-ChildItem build-oss-release\bin\beehive*.exe
build-oss-release\bin\beehive-server.exe --version
build-oss-release\bin\beehive.exe help
```
