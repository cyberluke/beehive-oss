# Unified Windows incremental build, minor version bump, Azure Artifact Signing,
# WiX MSI installer (OSS), and distribution packaging for Beehive OSS and Premium.
[CmdletBinding()]
param(
    [ValidateSet('oss', 'premium')]
    [string]$Edition = 'oss',
    [int]$Jobs = [Environment]::ProcessorCount,
    [switch]$SkipVersionBump,
    [switch]$SkipBuild,
    [switch]$SkipSign,
    [switch]$SkipMsi,
    [switch]$SkipZip,
    [string]$DistRoot = 'D:\_SATIN_AI_2\beehive-dist'
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$repoRoot = Split-Path -Parent $PSScriptRoot
$bumpScript = Join-Path $PSScriptRoot 'bump-version.py'
$signScript = Join-Path $PSScriptRoot 'sign-windows-azure.ps1'

# --- 1. Bump minor version (or read current) ---
$bumpArgs = @($bumpScript, '--repo', $repoRoot)
if ($SkipVersionBump) { $bumpArgs += '--no-bump' }
$verJson = & python @bumpArgs
if ($LASTEXITCODE -ne 0) { throw 'bump-version.py failed' }
$verInfo = $verJson | ConvertFrom-Json
if ($verInfo.edition -ne $Edition) {
    throw "Repo edition mismatch: expected $Edition, got $($verInfo.edition) at $repoRoot"
}
$productVer = $verInfo.new_version
$msiVer = $verInfo.msi_version
Write-Host "==> Beehive ($Edition) version: $($verInfo.old_version) -> $productVer (MSI $msiVer), Jobs=$Jobs"

# --- 2. Toolchain environment (MSVC + CUDA 13.3 + Vulkan + OpenSSL + Ninja + Cargo) ---
$vcvars = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found at $vcvars" }
cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
    if ($_ -match '^(.*?)=(.*)$') { Set-Item "env:$($matches[1])" -Value $matches[2] }
}
$msvcTools = Get-ChildItem 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC' -Directory |
    Sort-Object Name -Descending | Select-Object -First 1
if ($msvcTools) {
    $clBin = Join-Path $msvcTools.FullName 'bin\Hostx64\x64'
    if (Test-Path (Join-Path $clBin 'cl.exe')) { $env:PATH = "$clBin;$env:PATH" }
}
$cudaPath = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3'
if (-not (Test-Path $cudaPath)) { throw "CUDA 13.3 not found at $cudaPath" }
$env:CUDA_PATH = $cudaPath
$env:PATH = "$cudaPath\bin;$env:PATH"
$vulkanVer = Get-ChildItem 'C:\VulkanSDK' -Directory -ErrorAction SilentlyContinue |
    Sort-Object Name -Descending | Select-Object -First 1
if ($vulkanVer) {
    $env:VULKAN_SDK = $vulkanVer.FullName
    $env:PATH = "$($vulkanVer.FullName)\Bin;$env:PATH"
}
if (Test-Path 'C:\Program Files\OpenSSL-Win64') {
    $env:OPENSSL_ROOT_DIR = 'C:\Program Files\OpenSSL-Win64'
}
$ninjaExe = (Get-Command ninja.exe -ErrorAction SilentlyContinue | Select-Object -First 1).Source
if (-not $ninjaExe) { $ninjaExe = 'C:\Python314\Scripts\ninja.exe' }
if (Test-Path $ninjaExe) { $env:PATH = "$(Split-Path $ninjaExe);$env:PATH" }
if (Test-Path "$env:USERPROFILE\.cargo\bin\cargo.exe") {
    $env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
}

function Sync-VersionInCache([string]$srcDir, [string]$buildDir, [string]$targetVer) {
    $cachePath = Join-Path $buildDir 'CMakeCache.txt'
    if (-not (Test-Path $cachePath)) { return }
    $verLine = Select-String -Path $cachePath -Pattern '^BEEHIVE_PRODUCT_VERSION:STRING=(.*)$' | Select-Object -First 1
    $cachedVer = if ($verLine) { $verLine.Matches[0].Groups[1].Value } else { '' }
    if ($cachedVer -ne $targetVer) {
        Write-Host "==> Updating cached BEEHIVE_PRODUCT_VERSION in $buildDir ($cachedVer -> $targetVer)..."
        & cmake -S $srcDir -B $buildDir "-DBEEHIVE_PRODUCT_VERSION=$targetVer" -DBEEHIVE_UPSTREAM_VERSION=0.5.2 -DGGML_CCACHE=OFF
        if ($LASTEXITCODE -ne 0) { throw "cmake version refresh failed for $buildDir" }
    }
}

# --- 3. Incremental Build ---
if ($Edition -eq 'oss') {
    $mainBuildDir = Join-Path $repoRoot 'build-oss-release'
    $clangCpuDir  = Join-Path $repoRoot 'build-cpu-clang'
    $clangTargets = @(
        'ggml-cpu-ivybridge',
        'ggml-cpu-cooperlake',
        'ggml-cpu-piledriver',
        'ggml-cpu-sapphirerapids',
        'ggml-cpu-zen4'
    )

    $ossTargets = @(
        'llama-server', 'llama-cli', 'llama-bench', 'llama-perplexity',
        'llama-quantize', 'llama-mtmd-cli', 'llama-gguf-split', 'llama-tokenize',
        'llama-completion', 'llama-fit-params', 'llama-imatrix', 'llama-batched-bench',
        'llama-tts', 'llama-app', 'ggml-cuda', 'ggml-vulkan',
        'ggml-cpu-x64', 'ggml-cpu-sse42', 'ggml-cpu-sandybridge', 'ggml-cpu-haswell',
        'ggml-cpu-skylakex', 'ggml-cpu-cannonlake', 'ggml-cpu-cascadelake',
        'ggml-cpu-icelake', 'ggml-cpu-alderlake', 'ggml-cpu-arrowlake'
    )

    if (-not $SkipBuild) {
        Sync-VersionInCache $repoRoot $mainBuildDir $productVer
        Write-Host "==> Incremental build: $mainBuildDir (-j $Jobs)..."
        & cmake --build $mainBuildDir --parallel $Jobs --target @ossTargets
        if ($LASTEXITCODE -ne 0) { throw "Build failed in $mainBuildDir" }

        if (Test-Path (Join-Path $clangCpuDir 'build.ninja')) {
            $llvmBin = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\Llvm\x64\bin'
            if (Test-Path $llvmBin) { $env:PATH = "$llvmBin;$env:PATH" }
            Sync-VersionInCache $repoRoot $clangCpuDir $productVer
            Write-Host "==> Incremental clang-cl extra CPU variants: $clangCpuDir (-j $Jobs)..."
            & cmake --build $clangCpuDir --parallel $Jobs --target @clangTargets
            if ($LASTEXITCODE -ne 0) { throw "Clang CPU variant build failed in $clangCpuDir" }
        }
    }

    # --- 4. Stage clean OSS distribution ---
    $stageDir = Join-Path $DistRoot "oss-v$productVer"
    if (Test-Path $stageDir) { Remove-Item -LiteralPath $stageDir -Recurse -Force }
    New-Item -ItemType Directory -Path $stageDir -Force | Out-Null

    $mainBin = Join-Path $mainBuildDir 'bin'
    $excludeStage = @(
        'beehive-numa-matrix.exe', 'beehive-open64-race.exe', 'beehive-win-vnni-race.exe',
        'beehive-rsr-screen.exe', 'beehive-results.exe', 'beehive-mtmd-debug.exe',
        'beehive-llava-cli.exe', 'beehive-gemma3-cli.exe', 'beehive-minicpmv-cli.exe', 'beehive-qwen2vl-cli.exe'
    )
    $payloadExts = @('.exe', '.dll')
    Get-ChildItem -LiteralPath $mainBin -File | Where-Object {
        ($_.Extension -in $payloadExts) -and ($_.Name -notin $excludeStage)
    } | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $stageDir -Force
    }

    if (Test-Path (Join-Path $clangCpuDir 'bin')) {
        foreach ($t in $clangTargets) {
            $dll = Join-Path $clangCpuDir "bin\$t.dll"
            if (Test-Path $dll) {
                Copy-Item -LiteralPath $dll -Destination $stageDir -Force
                Copy-Item -LiteralPath $dll -Destination $mainBin -Force
            }
        }
    }

    # Bundle NVIDIA CUDA 13.3 runtime DLLs required by ggml-cuda.dll
    $cudaBin = Join-Path $cudaPath 'bin\x64'
    if (-not (Test-Path $cudaBin)) { $cudaBin = Join-Path $cudaPath 'bin' }
    foreach ($cuDll in @('cudart64_13.dll', 'cublas64_13.dll', 'cublasLt64_13.dll')) {
        $src = Join-Path $cudaBin $cuDll
        if (Test-Path $src) { Copy-Item -LiteralPath $src -Destination $stageDir -Force }
    }

    foreach ($docName in @('LICENSE', 'README.md', 'ATTRIBUTION.md')) {
        $p = Join-Path $repoRoot $docName
        if (Test-Path $p) { Copy-Item -LiteralPath $p -Destination $stageDir -Force }
    }
    foreach ($sub in @('licenses', 'docs')) {
        $p = Join-Path $repoRoot $sub
        if (Test-Path $p) { Copy-Item -LiteralPath $p -Destination (Join-Path $stageDir $sub) -Recurse -Force }
    }

    # --- 5. Sign payloads with Azure Artifact Signing (NAI2 / NAIPublic) ---
    if (-not $SkipSign) {
        & $signScript -BinDir $stageDir
        if ($LASTEXITCODE -ne 0) { throw 'Azure payload signing failed' }
    }

    # --- 6. Build and sign WiX v4 MSI installer ---
    if (-not $SkipMsi) {
        $wxsPath = Join-Path $repoRoot 'packaging\wix\Beehive.wxs'
        $wixExe = (Get-Command wix.exe -ErrorAction SilentlyContinue | Select-Object -First 1).Source
        if (-not $wixExe) { $wixExe = Join-Path $env:USERPROFILE '.dotnet\tools\wix.exe' }
        if (-not (Test-Path $wixExe)) { throw 'wix.exe not found' }
        $msiOut = Join-Path $DistRoot "beehive-oss-v$productVer-windows-x64.msi"
        Write-Host "==> Building MSI installer: $msiOut..."
        Push-Location (Split-Path -Parent $wxsPath)
        try {
            & $wixExe build (Split-Path -Leaf $wxsPath) -d "BinDir=$stageDir" -o $msiOut
            if ($LASTEXITCODE -ne 0) { throw 'wix build failed' }
        } finally {
            Pop-Location
        }
        if (-not $SkipSign) {
            & $signScript -MsiPath $msiOut
            if ($LASTEXITCODE -ne 0) { throw 'Azure MSI signing failed' }
        }
        $msiHash = (Get-FileHash -LiteralPath $msiOut -Algorithm SHA256).Hash.ToLowerInvariant()
        "$msiHash *$(Split-Path -Leaf $msiOut)" | Set-Content -LiteralPath "$msiOut.sha256" -Encoding ascii
    }

    # --- 7. Package signed ZIP + SHA256SUMS + PE verification ---
    $sumLines = Get-ChildItem -LiteralPath $stageDir -File | Sort-Object Name | ForEach-Object {
        $h = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        "$h *$($_.Name)"
    }
    $sumLines | Set-Content -LiteralPath (Join-Path $stageDir 'SHA256SUMS.txt') -Encoding ascii

    if (-not $SkipZip) {
        $zipOut = Join-Path $DistRoot "beehive-oss-v$productVer-windows-x64.zip"
        if (Test-Path $zipOut) { Remove-Item -LiteralPath $zipOut -Force }
        Write-Host "==> Creating ZIP archive: $zipOut..."
        Compress-Archive -Path (Join-Path $stageDir '*') -DestinationPath $zipOut -CompressionLevel Optimal
        $zipHash = (Get-FileHash -LiteralPath $zipOut -Algorithm SHA256).Hash.ToLowerInvariant()
        "$zipHash *$(Split-Path -Leaf $zipOut)" | Set-Content -LiteralPath "$zipOut.sha256" -Encoding ascii
    }

    $verifyScript = Join-Path $repoRoot 'scripts\verify-windows-package.py'
    if (Test-Path $verifyScript) {
        & python $verifyScript $stageDir
        if ($LASTEXITCODE -ne 0) { throw 'verify-windows-package.py failed' }
    }
} else {
    $mainBuildDir = Join-Path $repoRoot 'build-win-ext-full'
    $guardScript  = Join-Path $PSScriptRoot 'ninja_log_guard.ps1'
    if (Test-Path $guardScript) { & $guardScript -BuildDir $mainBuildDir }

    if (-not $SkipBuild) {
        Sync-VersionInCache $repoRoot $mainBuildDir $productVer
        $targets = @(
            'llama-server', 'llama-cli', 'llama-bench', 'llama-perplexity',
            'llama-quantize', 'llama-mtmd-cli', 'llama-gguf-split', 'llama-tokenize',
            'llama-completion', 'llama-fit-params', 'llama-imatrix', 'llama-app',
            'ggml-cuda', 'ggml-vulkan'
        )
        Write-Host "==> Incremental Premium build: $mainBuildDir (-j $Jobs)..."
        & cmake --build $mainBuildDir --parallel $Jobs --target @targets
        if ($LASTEXITCODE -ne 0) { throw "Premium build failed in $mainBuildDir" }
    }

    $stageDir = Join-Path $DistRoot "premium-v$productVer"
    if (Test-Path $stageDir) { Remove-Item -LiteralPath $stageDir -Recurse -Force }
    New-Item -ItemType Directory -Path $stageDir -Force | Out-Null

    $mainBin = Join-Path $mainBuildDir 'bin'
    Get-ChildItem -LiteralPath $mainBin -File | Where-Object {
        $_.Extension -in '.exe', '.dll'
    } | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $stageDir -Force
    }
    $cudaBin = Join-Path $cudaPath 'bin\x64'
    if (-not (Test-Path $cudaBin)) { $cudaBin = Join-Path $cudaPath 'bin' }
    foreach ($cuDll in @('cudart64_13.dll', 'cublas64_13.dll', 'cublasLt64_13.dll')) {
        $src = Join-Path $cudaBin $cuDll
        if (Test-Path $src) { Copy-Item -LiteralPath $src -Destination $stageDir -Force }
    }
    if (-not $SkipSign) {
        & $signScript -BinDir $stageDir
        if ($LASTEXITCODE -ne 0) { throw 'Azure Premium payload signing failed' }
    }
    $sumLines = Get-ChildItem -LiteralPath $stageDir -File | Sort-Object Name | ForEach-Object {
        $h = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        "$h *$($_.Name)"
    }
    $sumLines | Set-Content -LiteralPath (Join-Path $stageDir 'SHA256SUMS.txt') -Encoding ascii
    if (-not $SkipZip) {
        $zipOut = Join-Path $DistRoot "beehive-premium-v$productVer-windows-x64.zip"
        if (Test-Path $zipOut) { Remove-Item -LiteralPath $zipOut -Force }
        Compress-Archive -Path (Join-Path $stageDir '*') -DestinationPath $zipOut -CompressionLevel Optimal
        $zipHash = (Get-FileHash -LiteralPath $zipOut -Algorithm SHA256).Hash.ToLowerInvariant()
        "$zipHash *$(Split-Path -Leaf $zipOut)" | Set-Content -LiteralPath "$zipOut.sha256" -Encoding ascii
    }
}

Write-Host "==> DONE: Beehive $Edition v$productVer staged in $stageDir"
