#!/usr/bin/env python3
"""
Verify MoE expert weight integrity across CPU_REPACK, -cmoe, --moe-cache-mib,
--no-host, --load-mode none, and GPU selective expert upload.

Checks:
1. Runs `test-moe-repack-integrity` (which verifies rank-3 CPU_REPACK to_native
   roundtrip, MUL_MAT_ID parity, synthetic qwen2moe buffer placement across pure
   CPU vs GPU-attached -cmoe / -ngl 0, and logit parity under moe_cache & op_offload).
2. Runs `test-moe-repack-integrity --expect-abort-on-forced-repack` to confirm
   `sched_copy_experts` fails closed instead of silently uploading CPU_REPACK bytes.
3. Optionally runs `beehive-completion` / `llama-completion` (or `beehive-cli`) on a
   real or synthetic MoE GGUF comparing `--cpu-moe --moe-cache-mib 64 --no-host
   --load-mode none` against `--no-extra-bufts` (or `--no-repack`), verifying both
   buffer placement in verbose load logs and token/perplexity parity.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def run_cmd(cmd, env=None, allow_fail=False):
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    if proc.returncode != 0 and not allow_fail:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n{proc.stdout}"
        )
    return proc.returncode, proc.stdout


def find_bin(build_dir: Path, names):
    for name in names:
        for candidate in [
            build_dir / "bin" / name,
            build_dir / "bin" / f"{name}.exe",
            build_dir / "bin" / "Release" / f"{name}.exe",
        ]:
            if candidate.is_file():
                return candidate
    return None


def main():
    parser = argparse.ArgumentParser(description="Verify MoE CPU_REPACK vs GPU integrity")
    parser.add_argument("--build-dir", required=True, type=Path, help="CMake build directory")
    parser.add_argument("--model", type=Path, default=None, help="Optional MoE GGUF path for CLI parity check")
    args = parser.parse_args()

    build_dir = args.build_dir.resolve()
    test_bin = find_bin(build_dir, ["test-moe-repack-integrity"])
    if test_bin is None:
        print(f"ERROR: test-moe-repack-integrity not found under {build_dir / 'bin'}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="moe-repack-verify-") as tmpdir:
        tmp = Path(tmpdir)

        print(f"[1/3] Running {test_bin.name} ...")
        rc, out = run_cmd([str(test_bin), str(tmp / "fixtures")])
        print(out.strip())

        print(f"[2/3] Running {test_bin.name} --expect-abort-on-forced-repack ...")
        rc_abort, out_abort = run_cmd(
            [str(test_bin), "--expect-abort-on-forced-repack", str(tmp / "fixtures")],
            allow_fail=True,
        )
        if rc_abort == 77:
            print("SKIP: forced-repack abort probe skipped (no GPU or CPU_REPACK available)")
        elif rc_abort == 0:
            print(out_abort, file=sys.stderr)
            raise RuntimeError("Forced CPU_REPACK expert upload did NOT fail closed!")
        else:
            if "CPU_REPACK" not in out_abort and "refusing" not in out_abort and "abort" not in out_abort.lower():
                print(out_abort, file=sys.stderr)
                raise RuntimeError(f"Forced-repack exited non-zero ({rc_abort}) without expected diagnostic")
            print(f"Forced-repack fail-closed OK (rc={rc_abort})")

        cli_bin = find_bin(build_dir, ["beehive-completion", "llama-completion", "beehive-cli", "llama-cli"])
        fixture_gguf = args.model if args.model is not None else (tmp / "fixtures" / "qwen2moe-repack-fixture.gguf")
        if cli_bin is not None and fixture_gguf.is_file():
            print(f"[3/3] Checking {cli_bin.name} -cmoe --moe-cache-mib 64 --no-host --load-mode none vs --no-repack on {fixture_gguf.name} ...")
            log_default = tmp / "cli_default.log"
            log_norepack = tmp / "cli_norepack.log"
            base_args = [
                str(cli_bin),
                "-m", str(fixture_gguf),
                "-p", "abcdef",
                "-no-cnv",
                "-n", "8",
                "--temp", "0",
                "--seed", "42",
                "--no-warmup",
                "--no-host",
                "--load-mode", "none",
                "-ngl", "99",
                "-cmoe",
                "--moe-cache-mib", "64",
                "--log-disable",
            ]
            # First run with verbose log file + default extra bufts (CPU_REPACK enabled)
            _, out_default = run_cmd(base_args[:-1] + ["--verbose", "--log-file", str(log_default)])
            # Second run with --no-repack (canonical CPU reference)
            _, out_norepack = run_cmd(base_args[:-1] + ["--no-repack", "--verbose", "--log-file", str(log_norepack)])

            log_def_txt = log_default.read_text(encoding="utf-8", errors="replace") if log_default.is_file() else out_default
            repack_exps = re.findall(r"repack tensor .*ffn_.*_exps.*|ffn_.*_exps.*CPU_REPACK|CPU_REPACK.*ffn_.*_exps", log_def_txt)
            if repack_exps:
                raise RuntimeError(f"Expert tensor assigned to CPU_REPACK: {repack_exps}")

            def extract_gen(txt: str) -> str:
                lines = []
                for ln in txt.splitlines():
                    # Remove timestamp+level debug prefixes if anything slipped to stdout
                    ln = re.sub(r"\d+\.\d+\.\d+\.\d+\s+[A-Z]\s+[^\r\n]*", "", ln).strip()
                    if not ln or ln.startswith(("[", "build:", "main:", "llama_", "ggml_", "common_", "system_info:", "print_info:", "load_", "sched_", "impl:", "resolve_", "graph_reserve:", "create_tensor:", "done_getting_tensors:", "set_abort_callback:", "attach_threadpool:", "set_adapters_lora:", "adapters_lora_", "~llama_context:", "repack:", "cpu-repack:", "wukong-cpu:", "sampler ", "generate:", "embd_inp", "prompt:", "tokens:", "load:", "init_tokenizer:", "tensor ", "=== ", "--- ", "user_msg_", "assistant_msg_", "reasoning_", "content_", "tool_", "supports_", "per_call_", "func_", "call_id_", "args_", "arg_", "name_field:", "args_field:", "id_field:", "gen_id_field:", "parameter_order:", "repeat_last_n", "dry_", "top_k", "mirostat", "n_ctx:", "tokenize ", "cmn ", "n_remain:")):
                        continue
                    lines.append(ln)
                return "\n".join(lines).strip()

            gen_def = extract_gen(out_default)
            gen_ref = extract_gen(out_norepack)
            if not gen_def or gen_def != gen_ref:
                raise RuntimeError(f"CLI generation mismatch!\n--- default ---\n{gen_def!r}\n--- no-repack ---\n{gen_ref!r}")
            print(f"CLI -cmoe --moe-cache-mib 64 --no-host --load-mode none parity OK (output={gen_def!r})")
        else:
            print("[3/3] Skipping CLI check (no completion/cli binary or GGUF found)")

    print("PASS: verify-moe-expert-integrity")
    return 0


if __name__ == "__main__":
    sys.exit(main())
