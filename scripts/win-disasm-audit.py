#!/usr/bin/env python3
"""
BEEHIVE Arrow Lake-S Disassembly & llvm-mca Audit Tool.

Disassembles MSVC cl.exe, LLVM clang-cl.exe, and MSYS2 UCRT64 gcc.exe COFF
kernel objects using llvm-objdump.exe, extracts each kernel's hot inner loop,
counts instruction categories (dot products, shuffles/permutes, sign/bias
fixups, stack spills), and simulates retired instructions, uOps, IPC, and
cycle cost on Lion Cove P-core using `llvm-mca.exe -mcpu=arrowlake-s`.

Note: Intel VTune (vtune.exe) is NOT installed on this host.
"""

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

LLVM_OBJDUMP = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\Llvm\x64\bin\llvm-objdump.exe"
LLVM_MCA     = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\Llvm\x64\bin\llvm-mca.exe"

KERNELS = [
    "q8_0_4x4_avx2",
    "q8_0_4x4_vnni",
    "q8_0_4x4_vnni_int8",
    "pq2_0_4x4_avx2",
    "pq2_0_4x4_vnni",
    "pq2_0_4x4_vnni_int8",
    "q4_k_4x4_avx2",
    "q4_k_4x4_vnni",
    "q4_k_4x4_vnni_int8",
    "ptq1_0_c14_x16",
    "fwht_512_q8_0",
    "gdn_state_128",
]

COMPILERS = [
    ("msvc", "msvc_arl_", "race_msvc.obj"),
    ("clang", "clang_arl_", "race_clang.obj"),
    ("gcc", "gcc_arl_", "race_gcc.obj"),
]

DOT_RE = re.compile(
    r"^(vpdpbssd|vpdpbusd|vpdpwssd|vpdpbsud|vpdpbuud|"
    r"vpmaddubsw|vpmaddwd|vfmadd\w*|vfnmadd\w*|vfmsub\w*|vfnmsub\w*)$"
)
SHUF_RE = re.compile(
    r"^(vpshuf\w*|vperm\w*|vpalignr|vunpck\w*|vinsert\w*|vextract\w*|"
    r"vbroadcast\w*|vpbroadcast\w*|vmovddup|vshufps|vshufpd|vmovhlps|vmovlhps)$"
)
SIGN_RE = re.compile(
    r"^(vpsign\w*|vpabs\w*|vpaddb|vpsub[bwd]|vxor\w*|vpxor\w*)$"
)
SPILL_RE = re.compile(r"\(%r[sb]p\b")
BRANCH_RE = re.compile(r"^j[a-z]+$")
FUNC_HDR_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
INSN_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s*(.+?)\s*$")
JUMP_TARGET_RE = re.compile(r"^0x([0-9a-fA-F]+)\b")


@dataclass
class Insn:
    addr: int
    raw: str
    mnemonic: str
    operands: str
    clean_asm: str


@dataclass
class LoopAudit:
    compiler: str
    kernel: str
    loop_start: int
    loop_end: int
    total_insns: int
    dots: int
    shuffles: int
    sign_fixups: int
    stack_spills: int
    mca_insns: Optional[float] = None
    mca_uops: Optional[float] = None
    mca_ipc: Optional[float] = None
    mca_cycles: Optional[float] = None
    mca_rthroughput: Optional[float] = None


def split_asm(text: str) -> Tuple[str, str, str]:
    # Strip trailing comments like "# <...>"
    no_comment = text.split("#", 1)[0].strip()
    clean = no_comment
    # Strip optional prefix tokens like "{vex}", "{evex}", "lock", "data16"
    parts = no_comment.split()
    while parts and parts[0].startswith("{") and parts[0].endswith("}"):
        parts = parts[1:]
    if not parts:
        return "", "", clean
    mnemonic = parts[0].lower()
    operands = " ".join(parts[1:])
    return mnemonic, operands, clean


def is_zero_idiom(mnemonic: str, operands: str) -> bool:
    if not (mnemonic.startswith("vpxor") or mnemonic.startswith("vxor")):
        return False
    ops = [o.strip() for o in operands.split(",")]
    if len(ops) == 3 and ops[0] == ops[1] and ops[0].startswith("%"):
        return True
    if len(ops) == 2 and ops[0] == ops[1] and ops[0].startswith("%"):
        return True
    return False


def parse_objdump(obj_path: str) -> Dict[str, List[Insn]]:
    res = subprocess.run(
        [LLVM_OBJDUMP, "-d", "--no-show-raw-insn", obj_path],
        capture_output=True,
        text=True,
        check=True,
    )
    funcs: Dict[str, List[Insn]] = {}
    cur_name: Optional[str] = None
    for line in res.stdout.splitlines():
        m_hdr = FUNC_HDR_RE.match(line)
        if m_hdr:
            cur_name = m_hdr.group(1)
            funcs[cur_name] = []
            continue
        if cur_name is None:
            continue
        m_in = INSN_RE.match(line)
        if not m_in:
            continue
        addr = int(m_in.group(1), 16)
        raw = m_in.group(2).strip()
        mnem, ops, clean = split_asm(raw)
        if not mnem:
            continue
        funcs[cur_name].append(Insn(addr=addr, raw=raw, mnemonic=mnem, operands=ops, clean_asm=clean))
    return funcs


def find_hot_inner_loop(insns: List[Insn]) -> List[Insn]:
    if not insns:
        return []
    addr_to_idx = {ins.addr: idx for idx, ins in enumerate(insns)}
    loops: List[Tuple[int, int]] = []
    for idx, ins in enumerate(insns):
        if BRANCH_RE.match(ins.mnemonic) and ins.mnemonic != "jmp":
            m_tgt = JUMP_TARGET_RE.match(ins.operands)
            if m_tgt:
                tgt = int(m_tgt.group(1), 16)
                if tgt < ins.addr and tgt in addr_to_idx:
                    loops.append((addr_to_idx[tgt], idx))
    if not loops:
        return [i for i in insns if not i.mnemonic.startswith("nop")]

    # Score candidate loops: prefer innermost loops that contain vector compute
    candidates = []
    for i0, i1 in loops:
        sub = [x for x in insns[i0 : i1 + 1] if not x.mnemonic.startswith("nop")]
        compute = sum(
            1
            for x in sub
            if DOT_RE.match(x.mnemonic)
            or SHUF_RE.match(x.mnemonic)
            or x.mnemonic.startswith(("vpadd", "vpsub", "vadd", "vsub", "vmul", "vmax"))
        )
        has_dot = sum(1 for x in sub if DOT_RE.match(x.mnemonic))
        encloses_compute = any(
            (j0 > i0 and j1 < i1)
            and sum(1 for x in insns[j0 : j1 + 1] if DOT_RE.match(x.mnemonic) or SHUF_RE.match(x.mnemonic)) >= 4
            for j0, j1 in loops
        )
        candidates.append((0 if encloses_compute else 1, has_dot, compute, -(i1 - i0), i0, i1))

    candidates.sort(reverse=True)
    _, _, _, _, best0, best1 = candidates[0]
    return [x for x in insns[best0 : best1 + 1] if not x.mnemonic.startswith("nop")]


def run_llvm_mca(loop_insns: List[Insn]) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[float]]:
    asm_lines = []
    for ins in loop_insns:
        if BRANCH_RE.match(ins.mnemonic) or ins.mnemonic in ("call", "callq", "ret", "retq"):
            continue
        if ins.mnemonic.startswith("nop") or ins.mnemonic == "int3":
            continue
        asm_lines.append(ins.clean_asm)
    if not asm_lines:
        return None, None, None, None, None

    asm_text = "\n".join(asm_lines) + "\n"
    proc = subprocess.run(
        [LLVM_MCA, "-mcpu=arrowlake-s", "-iterations=100"],
        input=asm_text,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None, None, None, None, None

    insns_tot = uops_tot = cycles_tot = ipc = rtp = None
    for line in proc.stdout.splitlines():
        if line.startswith("Instructions:"):
            insns_tot = float(line.split(":")[1].strip()) / 100.0
        elif line.startswith("Total Cycles:"):
            cycles_tot = float(line.split(":")[1].strip()) / 100.0
        elif line.startswith("Total uOps:"):
            uops_tot = float(line.split(":")[1].strip()) / 100.0
        elif line.startswith("IPC:"):
            ipc = float(line.split(":")[1].strip())
        elif line.startswith("Block RThroughput:"):
            rtp = float(line.split(":")[1].strip())
    return insns_tot, uops_tot, ipc, cycles_tot, rtp


def audit_kernel(compiler: str, kernel: str, insns: List[Insn]) -> LoopAudit:
    loop = find_hot_inner_loop(insns)
    dots = 0
    shufs = 0
    signs = 0
    spills = 0
    body_insns = [x for x in loop if not BRANCH_RE.match(x.mnemonic) and x.mnemonic not in ("ret", "retq")]

    for x in body_insns:
        if DOT_RE.match(x.mnemonic):
            dots += 1
        elif SHUF_RE.match(x.mnemonic):
            shufs += 1
        elif SIGN_RE.match(x.mnemonic) and not is_zero_idiom(x.mnemonic, x.operands):
            signs += 1
        if SPILL_RE.search(x.operands):
            spills += 1

    mca_i, mca_u, mca_ipc, mca_cyc, mca_rtp = run_llvm_mca(body_insns)
    return LoopAudit(
        compiler=compiler,
        kernel=kernel,
        loop_start=loop[0].addr if loop else 0,
        loop_end=loop[-1].addr if loop else 0,
        total_insns=len(body_insns),
        dots=dots,
        shuffles=shufs,
        sign_fixups=signs,
        stack_spills=spills,
        mca_insns=mca_i,
        mca_uops=mca_u,
        mca_ipc=mca_ipc,
        mca_cycles=mca_cyc,
        mca_rthroughput=mca_rtp,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="BEEHIVE Arrow Lake-S Disassembly & llvm-mca Audit")
    parser.add_argument("--dir", default="build-win-vnni-race", help="Build directory containing race_{msvc,clang,gcc}.obj")
    parser.add_argument("--markdown", default="", help="Optional path to write Markdown report")
    args = parser.parse_args()

    for tool in (LLVM_OBJDUMP, LLVM_MCA):
        if not os.path.exists(tool):
            print(f"ERROR: Missing LLVM tool: {tool}", file=sys.stderr)
            return 2

    parsed: Dict[str, Dict[str, List[Insn]]] = {}
    for comp, _, obj_name in COMPILERS:
        obj_path = os.path.join(args.dir, obj_name)
        if not os.path.exists(obj_path):
            print(f"ERROR: Missing object file: {obj_path}", file=sys.stderr)
            return 2
        parsed[comp] = parse_objdump(obj_path)

    audits: List[LoopAudit] = []
    for k in KERNELS:
        for comp, prefix, _ in COMPILERS:
            sym = prefix + k
            if sym not in parsed[comp]:
                print(f"WARNING: symbol {sym} not found in {comp} obj", file=sys.stderr)
                continue
            audits.append(audit_kernel(comp, k, parsed[comp][sym]))

    lines: List[str] = []
    lines.append("# BEEHIVE Arrow Lake-S Disassembly & `llvm-mca -mcpu=arrowlake-s` Audit")
    lines.append("")
    lines.append("> Note: Intel VTune (`vtune.exe`) is NOT installed on this workstation.")
    lines.append("> Instruction counts come from `llvm-objdump -d` on each compiler's COFF `.obj` hot inner loop;")
    lines.append("> retired instructions, uOps, IPC, and cycle estimates come from `llvm-mca -mcpu=arrowlake-s`.")
    lines.append("")
    lines.append("| Kernel / ISA | Compiler | Loop Insns | Dot Ops | Shuffles/Perm | Sign/Bias Fixups | Stack Spills | MCA Insns | MCA uOps | MCA IPC | MCA Cycles | MCA RThru |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in audits:
        mi  = f"{a.mca_insns:.1f}" if a.mca_insns is not None else "n/a"
        mu  = f"{a.mca_uops:.1f}" if a.mca_uops is not None else "n/a"
        ipc = f"{a.mca_ipc:.2f}" if a.mca_ipc is not None else "n/a"
        cyc = f"{a.mca_cycles:.2f}" if a.mca_cycles is not None else "n/a"
        rtp = f"{a.mca_rthroughput:.2f}" if a.mca_rthroughput is not None else "n/a"
        lines.append(
            f"| `{a.kernel}` | `{a.compiler}` | {a.total_insns} | {a.dots} | {a.shuffles} | "
            f"{a.sign_fixups} | {a.stack_spills} | {mi} | {mu} | {ipc} | {cyc} | {rtp} |"
        )

    report = "\n".join(lines)
    print(report)
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as f:
            f.write(report + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
