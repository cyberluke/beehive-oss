[CmdletBinding()]
param(
    [string]$OutDir = "",
    [switch]$Run,
    [switch]$Audit,
    [switch]$TestOnly,
    [int]$PCore = 0
)

$ErrorActionPreference = "Stop"

$RaceDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $RaceDir "..\..")).Path

if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $RepoRoot "build-win-vnni-race"
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$ClangCl = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\Llvm\x64\bin\clang-cl.exe"
$LlvmObjdump = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\Llvm\x64\bin\llvm-objdump.exe"
$LlvmMca = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\Llvm\x64\bin\llvm-mca.exe"
$GccExe = "C:\msys64\ucrt64\bin\gcc.exe"
$Vcvars64 = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

foreach ($req in @($ClangCl, $LlvmObjdump, $LlvmMca, $GccExe, $Vcvars64)) {
    if (-not (Test-Path -LiteralPath $req)) {
        throw "Required toolchain binary missing: $req"
    }
}

# Import MSVC vcvars64 environment if cl.exe is not already active
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    Write-Host "[env] Initializing VS 2022 vcvars64.bat..."
    $envDump = & cmd.exe /d /s /c "`"$Vcvars64`" > nul && set"
    if ($LASTEXITCODE -ne 0) {
        throw "vcvars64.bat failed with exit code $LASTEXITCODE"
    }
    foreach ($line in $envDump) {
        $eq = $line.IndexOf('=')
        if ($eq -gt 0) {
            $k = $line.Substring(0, $eq)
            $v = $line.Substring($eq + 1)
            [System.Environment]::SetEnvironmentVariable($k, $v, "Process")
        }
    }
}

# Prepend MSYS2 UCRT64 bin for gcc.exe runtime DLLs
$UcrtBin = "C:\msys64\ucrt64\bin"
if ($env:PATH -notlike "*$UcrtBin*") {
    $env:PATH = "$UcrtBin;$env:PATH"
}

$KernelsSrc = Join-Path $RaceDir "race_kernels_arrowlake.c"
$BenchSrc   = Join-Path $RaceDir "win_vnni_race_bench.cpp"
$ObjMsvc    = Join-Path $OutDir "race_msvc.obj"
$ObjClang   = Join-Path $OutDir "race_clang.obj"
$ObjGcc     = Join-Path $OutDir "race_gcc.obj"
$ObjBench   = Join-Path $OutDir "win_vnni_race_bench.obj"
$ExeOut     = Join-Path $OutDir "win_vnni_race.exe"

Write-Host "[1/4] Compiling race_kernels_arrowlake.c with MSVC cl.exe..."
& cl.exe /nologo /c /O2 /arch:AVX2 /W3 `
    /D__AVXVNNI__ /D__AVXVNNIINT8__ `
    /DRACE_PREFIX=msvc_arl_ `
    "/DRACE_PROVIDER_NAME=`"msvc`"" `
    "/DRACE_COMPILER_NAME=`"MSVC cl 19.44`"" `
    "/I$RaceDir" `
    "/Fo$ObjMsvc" `
    "$KernelsSrc"
if ($LASTEXITCODE -ne 0) { throw "MSVC cl.exe compilation failed" }

Write-Host "[2/4] Compiling race_kernels_arrowlake.c with LLVM clang-cl.exe..."
& $ClangCl /nologo /c /clang:-O3 /clang:-march=arrowlake-s -Wall -Wextra -Wno-missing-prototypes -Wno-unsafe-buffer-usage `
    /DRACE_PREFIX=clang_arl_ `
    "/DRACE_PROVIDER_NAME=`"clang`"" `
    "/DRACE_COMPILER_NAME=`"LLVM clang-cl 19.1.5`"" `
    "/I$RaceDir" `
    "/Fo$ObjClang" `
    "$KernelsSrc"
if ($LASTEXITCODE -ne 0) { throw "clang-cl.exe compilation failed" }

Write-Host "[3/4] Compiling race_kernels_arrowlake.c with MSYS2 UCRT64 gcc.exe..."
& $GccExe -O3 -march=arrowlake-s -Wall -Wextra -mno-stack-arg-probe -c `
    -DRACE_PREFIX=gcc_arl_ `
    '-DRACE_PROVIDER_NAME="gcc"' `
    '-DRACE_COMPILER_NAME="MSYS2 UCRT64 gcc 16.2.0"' `
    "-I$RaceDir" `
    "$KernelsSrc" `
    -o "$ObjGcc"
if ($LASTEXITCODE -ne 0) { throw "ucrt64 gcc.exe compilation failed" }

Write-Host "[4/4] Compiling & linking win_vnni_race.exe (all 3 C-ABI .obj objects)..."
& cl.exe /nologo /O2 /EHsc /std:c++17 /arch:AVX2 /W3 `
    /DBEEHIVE_WIN_RACE_HAS_MSVC=1 `
    /DBEEHIVE_WIN_RACE_HAS_CLANG=1 `
    /DBEEHIVE_WIN_RACE_HAS_GCC=1 `
    "/I$RaceDir" `
    "/Fo$ObjBench" `
    "/Fe$ExeOut" `
    "$BenchSrc" "$ObjMsvc" "$ObjClang" "$ObjGcc"
if ($LASTEXITCODE -ne 0) { throw "Linking win_vnni_race.exe failed" }

Write-Host "[disasm] Dumping disassembly with llvm-objdump..."
& $LlvmObjdump -d --no-show-raw-insn "$ObjMsvc"  | Out-File -Encoding utf8 (Join-Path $OutDir "race_msvc.s")
& $LlvmObjdump -d --no-show-raw-insn "$ObjClang" | Out-File -Encoding utf8 (Join-Path $OutDir "race_clang.s")
& $LlvmObjdump -d --no-show-raw-insn "$ObjGcc"   | Out-File -Encoding utf8 (Join-Path $OutDir "race_gcc.s")

Write-Host "[ok] Built: $ExeOut"

if ($Run) {
    $argsList = @("--pcore", "$PCore")
    if ($TestOnly) { $argsList += "--test-only" }
    Write-Host "[run] $ExeOut $($argsList -join ' ')"
    & $ExeOut @argsList
    if ($LASTEXITCODE -ne 0) { throw "win_vnni_race.exe failed with exit code $LASTEXITCODE" }
}

if ($Audit) {
    $AuditScript = Join-Path $RepoRoot "scripts\win-disasm-audit.py"
    Write-Host "[audit] python $AuditScript --dir $OutDir"
    & python "$AuditScript" --dir "$OutDir"
    if ($LASTEXITCODE -ne 0) { throw "win-disasm-audit.py failed with exit code $LASTEXITCODE" }
}
