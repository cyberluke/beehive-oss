#!/usr/bin/env python3
"""Compare C-27 vs Geometric C-14 bdver2 codegen via llvm-objdump + llvm-mca."""

import argparse
import re
import subprocess
import sys
from pathlib import Path


DEFAULT_SYMBOLS = [
    ("c27_gemv_ptq1", "wukong_c27_gemv_ptq1_0_x16"),
    ("c14_psignw_gemv_ptq1", "??$wt_c14_gemv_ptq1_0_impl@$0A@@@YAXHPEIAMPEIBUblock_ptq1_0_c14x16@@PEIBUblock_q8_0@@PEIBUwukong_c14_triplet_lut@@H@Z"),
    ("c14_xor_gemv_ptq1", "??$wt_c14_gemv_ptq1_0_impl@$00@@YAXHPEIAMPEIBUblock_ptq1_0_c14x16@@PEIBUblock_q8_0@@PEIBUwukong_c14_triplet_lut@@H@Z"),
    ("c14_vpcmov_gemv_ptq1", "??$wt_c14_gemv_ptq1_0_impl@$01@@YAXHPEIAMPEIBUblock_ptq1_0_c14x16@@PEIBUblock_q8_0@@PEIBUwukong_c14_triplet_lut@@H@Z"),
    ("c14_geo_gemv_ptq1", "wukong_c14_geo_gemv_ptq1_0_x16"),
    ("c27_gemv_tq1", "wukong_c27_gemv_tq1_0_x16"),
    ("c14_psignw_gemv_tq1", "??$wt_c14_gemv_tq_impl@$0A@@@YAXHPEIAMPEIBUblock_tq1_0_c14x16@@PEIBUblock_q8_K@@PEIBUwukong_c14_triplet_lut@@H@Z"),
    ("c14_xor_gemv_tq1", "??$wt_c14_gemv_tq_impl@$00@@YAXHPEIAMPEIBUblock_tq1_0_c14x16@@PEIBUblock_q8_K@@PEIBUwukong_c14_triplet_lut@@H@Z"),
    ("c14_vpcmov_gemv_tq1", "??$wt_c14_gemv_tq_impl@$01@@YAXHPEIAMPEIBUblock_tq1_0_c14x16@@PEIBUblock_q8_K@@PEIBUwukong_c14_triplet_lut@@H@Z"),
    ("c14_geo_gemv_tq1", "wukong_c14_geo_gemv_tq1_0_x16"),
    ("c27_gemm_ptq1", "wukong_c27_gemm_ptq1_0_x16"),
    ("c14_psignw_gemm_ptq1", "wukong_c14_psignw_gemm_ptq1_0_x16"),
    ("c14_xor_gemm_ptq1", "wukong_c14_xor_gemm_ptq1_0_x16"),
    ("c14_vpcmov_gemm_ptq1", "wukong_c14_vpcmov_gemm_ptq1_0_x16"),
    ("c14_psignw_gemm_tq1", "??$wt_c14_gemm_tq_impl@$0A@@@YAXHPEIAM_KPEIBUblock_tq1_0_c14x16@@PEIBUblock_q8_K@@1PEIBUwukong_c14_triplet_lut@@1HH@Z"),
    ("c14_xor_gemm_tq1", "??$wt_c14_gemm_tq_impl@$00@@YAXHPEIAM_KPEIBUblock_tq1_0_c14x16@@PEIBUblock_q8_K@@1PEIBUwukong_c14_triplet_lut@@1HH@Z"),
    ("c14_vpcmov_gemm_tq1", "??$wt_c14_gemm_tq_impl@$01@@YAXHPEIAM_KPEIBUblock_tq1_0_c14x16@@PEIBUblock_q8_K@@1PEIBUwukong_c14_triplet_lut@@1HH@Z"),
    ("c27_build_lut_q8_0", "wukong_c27_build_lut_q8_0"),
    ("c14_build_lut_q8_0", "wukong_c14_build_lut_q8_0"),
    ("c14_build_lut_q8_0_geo", "wukong_c14_build_lut_q8_0_geo"),
    ("c27_build_lut_q8_K", "wukong_c27_build_lut_q8_K"),
    ("c14_build_lut_q8_K", "wukong_c14_build_lut_q8_K"),
    ("c14_build_lut_q8_K_geo", "wukong_c14_build_lut_q8_K_geo"),
]


def analyze_symbol(obj_path: str, objdump: str, mca: str, label: str, sym: str, iterations: int) -> str:
    out = subprocess.check_output(
        [objdump, "-d", "--no-show-raw-insn", "--no-leading-addr", f"--disassemble-symbols={sym}", obj_path],
        text=True,
    )
    lines = [
        line.strip()
        for line in out.splitlines()
        if line.strip()
        and not line.startswith(obj_path)
        and not line.startswith("Disassembly")
        and not line.endswith(":")
    ]
    if not lines:
        return f"{label:24s} | NOT FOUND ({sym})"

    blocks = []
    cur = []
    for line in lines:
        if re.match(r"^(j|call|ret|int3|nop|ud2)", line):
            if cur:
                blocks.append(cur)
                cur = []
        else:
            cur.append(line)
    if cur:
        blocks.append(cur)

    if not blocks:
        return f"{label:24s} | tail-call/empty hot block (fn_ins={len(lines)})"
    hot = max(blocks, key=len)
    asm = "\n".join(line.split("#")[0].strip() for line in hot) + "\n"
    res = subprocess.run(
        [mca, "-mcpu=bdver2", f"--iterations={iterations}"],
        input=asm,
        text=True,
        capture_output=True,
    )

    def grab(pattern: str) -> str:
        m = re.search(pattern, res.stdout)
        return m.group(1) if m else "?"

    cyc = grab(r"Total Cycles:\s+(\d+)")
    ipc = grab(r"IPC:\s+([\d.]+)")
    uops = grab(r"Total uOps:\s+(\d+)")
    rtp = grab(r"Block RThroughput:\s+([\d.]+)")
    spills = sum(1 for line in hot if "(%rsp)" in line)
    ymms = sum(1 for line in lines if "ymm" in line)
    return (
        f"{label:24s} | fn_ins={len(lines):4d} hot_ins={len(hot):3d} "
        f"spills={spills:2d} ymm={ymms} | cyc={cyc:>6s} ipc={ipc:>5s} "
        f"uops={uops:>6s} rtp={rtp:>6s}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("obj", help="Path to wukong-ternary.obj / .o")
    ap.add_argument("--objdump", default=r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\Llvm\x64\bin\llvm-objdump.exe")
    ap.add_argument("--mca", default=r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\Llvm\x64\bin\llvm-mca.exe")
    ap.add_argument("--iterations", type=int, default=100)
    args = ap.parse_args()

    if not Path(args.obj).exists():
        print(f"Missing object file: {args.obj}", file=sys.stderr)
        return 1

    print(f"llvm-mca -mcpu=bdver2 ({args.iterations} iterations) on {args.obj}:")
    for label, sym in DEFAULT_SYMBOLS:
        print(analyze_symbol(args.obj, args.objdump, args.mca, label, sym, args.iterations))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
