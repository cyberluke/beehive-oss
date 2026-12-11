# Authenticode-sign Beehive Windows binaries (.exe, .dll) and optional .msi
# using Azure Artifact Signing. Configure via parameters or AZURE_CODESIGNING_* env vars.
[CmdletBinding()]
param(
    [string]$BinDir = '',
    [string[]]$Files = @(),
    [string]$MsiPath = '',
    [string]$Endpoint = $env:AZURE_CODESIGNING_ENDPOINT,
    [string]$AccountName = $env:AZURE_CODESIGNING_ACCOUNT,
    [string]$ProfileName = $env:AZURE_CODESIGNING_PROFILE,
    [string]$ExpectedOid = $env:AZURE_CODESIGNING_EKU_OID,
    [string]$TimestampUrl = 'http://timestamp.acs.microsoft.com'
)

$ErrorActionPreference = 'Stop'

if (-not $Endpoint -or -not $AccountName -or -not $ProfileName) {
    throw 'Azure Artifact Signing requires -Endpoint/-AccountName/-ProfileName or AZURE_CODESIGNING_ENDPOINT/ACCOUNT/PROFILE env vars.'
}

# Redistributables already signed by Microsoft or NVIDIA must not be re-signed.
$skipPrefixes = @(
    'cublas', 'cudart', 'cudnn', 'cufft', 'curand', 'cusolver', 'cusparse',
    'nvrtc', 'nvjitlink', 'vcruntime', 'msvcp', 'concrt', 'vcomp', 'libomp',
    'api-ms-win-', 'ucrtbase'
)

function Test-ShouldSkipRedist([string]$name) {
    $lower = $name.ToLowerInvariant()
    foreach ($p in $skipPrefixes) {
        if ($lower.StartsWith($p)) { return $true }
    }
    return $false
}

$targets = [System.Collections.Generic.List[string]]::new()

if ($BinDir) {
    $resolvedDir = (Resolve-Path -LiteralPath $BinDir -ErrorAction Stop).Path
    $candidates = Get-ChildItem -LiteralPath $resolvedDir -File | Where-Object {
        ($_.Extension -in '.exe', '.dll') -and (-not (Test-ShouldSkipRedist $_.Name))
    }
    foreach ($c in $candidates) {
        $targets.Add($c.FullName)
    }
}

foreach ($f in $Files) {
    if ($f) {
        $targets.Add((Resolve-Path -LiteralPath $f -ErrorAction Stop).Path)
    }
}

if ($MsiPath) {
    $targets.Add((Resolve-Path -LiteralPath $MsiPath -ErrorAction Stop).Path)
}

$uniqueFiles = @($targets | Select-Object -Unique)
if ($uniqueFiles.Count -eq 0) {
    throw 'No signable targets found. Pass -BinDir, -Files, or -MsiPath.'
}

$moduleVersion = '0.5.8'
$module = Get-Module -ListAvailable -Name TrustedSigning |
    Where-Object { $_.Version -eq [version]$moduleVersion } |
    Select-Object -First 1
if (-not $module) {
    $module = Get-Module -ListAvailable -Name TrustedSigning |
        Sort-Object Version -Descending |
        Select-Object -First 1
}
if (-not $module) {
    throw 'TrustedSigning PowerShell module not found. Install TrustedSigning 0.5.8.'
}
Import-Module -ModuleInfo $module -Force

Write-Host "==> Signing $($uniqueFiles.Count) file(s) via Azure Artifact Signing ($AccountName / $ProfileName)..."
Invoke-TrustedSigning `
    -Endpoint $Endpoint `
    -CodeSigningAccountName $AccountName `
    -CertificateProfileName $ProfileName `
    -Files ($uniqueFiles -join ',') `
    -FileDigest 'SHA256' `
    -TimestampDigest 'SHA256' `
    -TimestampRfc3161 $TimestampUrl `
    -ExcludeEnvironmentCredential `
    -ExcludeWorkloadIdentityCredential `
    -ExcludeManagedIdentityCredential `
    -ExcludeSharedTokenCacheCredential `
    -ExcludeVisualStudioCredential `
    -ExcludeVisualStudioCodeCredential `
    -ExcludeAzureCliCredential:$false `
    -ExcludeAzurePowerShellCredential `
    -ExcludeAzureDeveloperCliCredential `
    -ExcludeInteractiveBrowserCredential

foreach ($file in $uniqueFiles) {
    $sig = Get-AuthenticodeSignature -LiteralPath $file
    if ($sig.Status -ne 'Valid' -or $null -eq $sig.SignerCertificate -or $null -eq $sig.TimeStamperCertificate) {
        throw "Authenticode verification failed for $($file): $($sig.Status) - $($sig.StatusMessage)"
    }
    $ekuExt = $sig.SignerCertificate.Extensions |
        Where-Object { $_ -is [System.Security.Cryptography.X509Certificates.X509EnhancedKeyUsageExtension] }
    $oids = @($ekuExt.EnhancedKeyUsages | ForEach-Object { $_.Value })
    if ($ExpectedOid -and ($oids -notcontains $ExpectedOid)) {
        throw "Signer EKU mismatch for $($file): expected $ExpectedOid, got $($oids -join ', ')"
    }
    Write-Host "    OK: $($sig.Status) | thumb=$($sig.SignerCertificate.Thumbprint) | $($file)"
}
$global:LASTEXITCODE = 0
