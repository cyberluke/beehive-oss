#!/usr/bin/env python3
"""Strict AMD Piledriver (bdver2) ISA auditor for binaries and shared libraries.

Disassembles target files with objdump / llvm-objdump in AT&T syntax and fails
if any instruction from disallowed x86-64 extensions is emitted:
  - AVX2 (256-bit packed integer ops on %ymm, vpermd/q/pd/ps, vperm2i128,
          vinserti128, vextracti128, vpgather*/vgather*, vpblendd, vps*vd,
          vpbroadcast*, vbroadcasti128, reg-to-reg vbroadcastss/sd,
          vpmaskmov*, 256-bit vmovntdqa)
  - AVX-512 (%zmm, opmask {kN}/{z}/{1toN}/{sae}, k-mask ops, EVEX-only ops)
  - VNNI / AVX-IFMA / AVX-NE-CONVERT (vpdp*, vpmadd52*, vdpbf16ps, vcvtne*)
  - BMI2 (pext, pdep, mulx, rorx, sarx, shlx, shrx, bzhi)
  - AMX (ldtilecfg, sttilecfg, tileload*, tilestore*, tilezero, tilerelease, tdp*)

Also counts positive Piledriver ISA emissions (XOP, FMA3, FMA4, F16C, vzeroupper).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

# Exact AT&T disassembly line: "  1234:\tde ad be ef \tmnemonic\toperands"
LINE_RE = re.compile(r"^\s*[0-9a-fA-F]+:\s+(?:[0-9a-fA-F]{2}\s+)+\t?([a-zA-Z0-9_.]+)(?:\s+(.*))?$")
FUNC_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")

AVX2_EXPLICIT_MNEMONICS = {
    "vpermd", "vpermq", "vpermpd", "vpermps",
    "vperm2i128", "vinserti128", "vextracti128",
    "vpblendd",
    "vpsllvd", "vpsllvq", "vpsrlvd", "vpsrlvq", "vpsravd",
    "vpbroadcastb", "vpbroadcastw", "vpbroadcastd", "vpbroadcastq", "vbroadcasti128",
    "vpmaskmovd", "vpmaskmovq",
    "vpgatherdd", "vpgatherdq", "vpgatherqd", "vpgatherqq",
    "vgatherdps", "vgatherdpd", "vgatherqps", "vgatherqpd",
}

BMI2_MNEMONICS = {
    "pext", "pextl", "pextq",
    "pdep", "pdepl", "pdepq",
    "mulx", "mulxl", "mulxq",
    "rorx", "rorxl", "rorxq",
    "sarx", "sarxl", "sarxq",
    "shlx", "shlxl", "shlxq",
    "shrx", "shrxl", "shrxq",
    "bzhi", "bzhil", "bzhiq",
}

AVX512_KMASK_MNEMONICS = (
    "kmov", "kadd", "kand", "kor", "kxor", "kxnor", "knot",
    "kshift", "ktest", "kortest", "kunpck",
    "vpternlog", "vpopcnt", "vpcompress", "vpexpand", "vcompress", "vexpand",
    "vpconflict", "vplzcnt", "valign", "vdbpsadbw", "vpermb", "vpermw",
    "vpmultishiftqb", "vpmovm2", "vpmovb2m", "vpmovw2m", "vpmovd2m", "vpmovq2m",
    "vreduce", "vrndscale", "vgetexp", "vgetmant", "vscalef", "vfixupimm", "vfpclass",
)

VNNI_PREFIXES = (
    "vpdpbusd", "vpdpwssd", "vpdpbssd", "vpdpbsud", "vpdpbuud",
    "vpdpwsud", "vpdpwusd", "vpdpwuud",
    "vpmadd52", "vdpbf16ps", "vcvtne",
)

AMX_PREFIXES = (
    "ldtilecfg", "sttilecfg", "tileload", "tilestore",
    "tilezero", "tilerelease", "tdpb", "tdpf", "tdps",
)

XOP_MNEMONICS = {
    "vpmadcswd", "vpmadcsswd",
    "vpmacsdd", "vpmacsdqh", "vpmacsdql", "vpmacssdd", "vpmacssdqh", "vpmacssdql",
    "vpmacsswd", "vpmacssww", "vpmacswd", "vpmacsww",
    "vpperm", "vpcmov",
    "vpermil2ps", "vpermil2pd",
    "vpshlb", "vpshlw", "vpshld", "vpshlq",
    "vpshab", "vpshaw", "vpshad", "vpshaq",
    "vprotb", "vprotw", "vprotd", "vprotq",
    "vphaddbw", "vphaddbd", "vphaddbq", "vphaddwd", "vphaddwq", "vphadddq",
    "vphaddubw", "vphaddubd", "vphaddubq", "vphadduwd", "vphadduwq", "vphaddudq",
    "vphsubbw", "vphsubwd", "vphsubdq",
    "vfrczps", "vfrczpd", "vfrczss", "vfrczsd",
}

# Valid AVX1 / XOP mnemonics starting with "vp" that are allowed on %ymm in bdver2:
# - vptest, vperm2f128, vpermilps, vpermilpd (AVX1)
# - vpcmov, vpermil2ps, vpermil2pd (XOP supports 256-bit %ymm forms on bdver2)
YMM_ALLOWED_VP_MNEMONICS = {
    "vptest", "vperm2f128", "vpermilps", "vpermilpd",
    "vpcmov", "vpermil2ps", "vpermil2pd",
}

FMA3_RE = re.compile(r"^vf(n)?m(add|sub|addsub|subadd)(132|213|231)(ps|pd|ss|sd)$")
FMA4_RE = re.compile(r"^vf(n)?m(add|sub|addsub|subadd)(ps|pd|ss|sd)$")
F16C_MNEMONICS = {"vcvtph2ps", "vcvtps2ph"}

AVX512_OPMASK_RE = re.compile(r"\{k[0-7]\}|\{z\}|\{1to[0-9]+\}|\{r[nduz]-sae\}|\{sae\}")
REG_TO_REG_VBROADCAST_RE = re.compile(r"^%xmm\d+,\s*%[xy]mm\d+$")


def find_objdump(explicit: str | None) -> list[str]:
    if explicit:
        p = shutil.which(explicit) or explicit
        if not Path(p).exists() and shutil.which(explicit) is None:
            raise FileNotFoundError(f"objdump tool not found: {explicit}")
        name = Path(p).name.lower()
        if "llvm-objdump" in name:
            return [p, "-d", "--x86-asm-syntax=att"]
        return [p, "-d", "-M", "att"]

    for cand in ("objdump", "llvm-objdump"):
        found = shutil.which(cand)
        if found:
            if "llvm-objdump" in cand:
                return [found, "-d", "--x86-asm-syntax=att"]
            return [found, "-d", "-M", "att"]

    if os.name == "nt":
        vs_llvm = Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\Llvm\x64\bin\llvm-objdump.exe")
        if vs_llvm.exists():
            return [str(vs_llvm), "-d", "--x86-asm-syntax=att"]
        for vs_edition in ("Professional", "Enterprise", "BuildTools"):
            p = Path(rf"C:\Program Files\Microsoft Visual Studio\2022\{vs_edition}\VC\Tools\Llvm\x64\bin\llvm-objdump.exe")
            if p.exists():
                return [str(p), "-d", "--x86-asm-syntax=att"]

    raise FileNotFoundError("Neither objdump nor llvm-objdump was found on PATH or standard VS LLVM paths")


def classify_disallowed(mnemonic: str, operands: str) -> str | None:
    m = mnemonic.lower()
    ops = operands.lower().strip()
    # Strip AT&T size suffixes only where safe; keep exact checks first.
    if "%zmm" in ops or AVX512_OPMASK_RE.search(ops) or m.startswith(AVX512_KMASK_MNEMONICS):
        return "avx512"
    if m.startswith(VNNI_PREFIXES):
        return "vnni"
    if m.startswith(AMX_PREFIXES):
        return "amx"
    if m in BMI2_MNEMONICS:
        return "bmi2"

    if m in AVX2_EXPLICIT_MNEMONICS:
        return "avx2"
    if m in ("vbroadcastss", "vbroadcastsd") and REG_TO_REG_VBROADCAST_RE.match(ops):
        return "avx2"
    if m == "vmovntdqa" and "%ymm" in ops:
        return "avx2"
    # Any packed integer vp* instruction touching %ymm (except AVX1 vptest and XOP vpcmov/vpermil2ps/pd) is AVX2.
    if m.startswith("vp") and m not in YMM_ALLOWED_VP_MNEMONICS and "%ymm" in ops:
        return "avx2"
    return None


def classify_positive(mnemonic: str, counts: dict[str, int]) -> None:
    m = mnemonic.lower()
    if m in XOP_MNEMONICS or m.startswith("vpcom"):
        counts["xop_total"] += 1
        counts[f"xop:{m}"] = counts.get(f"xop:{m}", 0) + 1
    elif FMA3_RE.match(m):
        counts["fma3_total"] += 1
    elif FMA4_RE.match(m):
        counts["fma4_total"] += 1
    elif m in F16C_MNEMONICS:
        counts["f16c_total"] += 1
        counts[f"f16c:{m}"] = counts.get(f"f16c:{m}", 0) + 1
    elif m in ("vzeroupper", "vzeroall"):
        counts[m] = counts.get(m, 0) + 1


def audit_stream(label: str, lines: Any, max_examples: int) -> dict[str, Any]:
    current_func = "<unknown>"
    disallowed_counts = {"avx2": 0, "avx512": 0, "vnni": 0, "bmi2": 0, "amx": 0}
    positive_counts: dict[str, int] = {
        "xop_total": 0,
        "fma3_total": 0,
        "fma4_total": 0,
        "f16c_total": 0,
    }
    examples: list[dict[str, str]] = []
    total_insns = 0

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        fm = FUNC_RE.match(line)
        if fm:
            current_func = fm.group(1)
            continue
        im = LINE_RE.match(line)
        if not im:
            continue
        total_insns += 1
        mnemonic = im.group(1)
        operands = im.group(2) or ""
        if "#" in operands:
            operands = operands.split("#", 1)[0].strip()

        bad = classify_disallowed(mnemonic, operands)
        if bad is not None:
            disallowed_counts[bad] += 1
            if len(examples) < max_examples:
                examples.append({
                    "category": bad,
                    "function": current_func,
                    "instruction": f"{mnemonic} {operands}".strip(),
                    "line": line.strip(),
                })
        else:
            classify_positive(mnemonic, positive_counts)

    disallowed_total = sum(disallowed_counts.values())
    return {
        "path": label,
        "total_instructions": total_insns,
        "passed": disallowed_total == 0,
        "disallowed_total": disallowed_total,
        "disallowed_counts": disallowed_counts,
        "positive_counts": positive_counts,
        "violation_examples": examples,
    }


def audit_file(target: Path, objdump_cmd: list[str], max_examples: int) -> dict[str, Any]:
    if str(target) == "-":
        return audit_stream("<stdin>", sys.stdin, max_examples)
    if not target.exists():
        raise FileNotFoundError(f"Target binary not found: {target}")

    cmd = [*objdump_cmd, str(target)]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    res = audit_stream(str(target), proc.stdout, max_examples)
    stderr_out = proc.stderr.read() if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"objdump failed ({rc}) on {target}: {stderr_out.strip()}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Strict AMD Piledriver (bdver2) ISA auditor")
    ap.add_argument("targets", nargs="+", help="ELF/PE binaries or shared libraries to audit")
    ap.add_argument("--objdump", default=None, help="Explicit objdump or llvm-objdump executable")
    ap.add_argument("--max-examples", type=int, default=20, help="Max violation examples to capture per file")
    ap.add_argument("--require-xop", action="store_true", help="Also fail if zero XOP instructions were emitted")
    ap.add_argument("--json", action="store_true", help="Print JSON report")
    args = ap.parse_args()

    if all(t == "-" for t in args.targets):
        objdump_cmd = ["stdin"]
    else:
        try:
            objdump_cmd = find_objdump(args.objdump)
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    results = []
    all_passed = True
    for t in args.targets:
        res = audit_file(Path(t), objdump_cmd, args.max_examples)
        if args.require_xop and res["positive_counts"].get("xop_total", 0) == 0:
            res["passed"] = False
            res["require_xop_failed"] = True
        if not res["passed"]:
            all_passed = False
        results.append(res)

    payload = {
        "isa_target": "bdver2",
        "objdump": objdump_cmd,
        "passed": all_passed,
        "results": results,
    }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        for r in results:
            status = "PASS" if r["passed"] else "FAIL"
            d = r["disallowed_counts"]
            p = r["positive_counts"]
            print(
                f"[{status}] {r['path']} (insns={r['total_instructions']}): "
                f"disallowed={r['disallowed_total']} "
                f"(avx2={d['avx2']}, avx512={d['avx512']}, vnni={d['vnni']}, bmi2={d['bmi2']}, amx={d['amx']}) | "
                f"positive: xop={p['xop_total']}, fma3={p['fma3_total']}, fma4={p['fma4_total']}, f16c={p['f16c_total']}"
            )
            for ex in r["violation_examples"]:
                print(f"  VIOLATION [{ex['category']}] in <{ex['function']}>: {ex['instruction']}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
