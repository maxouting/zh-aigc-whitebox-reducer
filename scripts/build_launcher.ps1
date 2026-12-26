# Build standalone Windows no-console launcher EXE using built-in .NET Framework csc.exe
$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (-not (Test-Path $Csc)) {
    throw "csc.exe not found at $Csc"
}
$Src = Join-Path $PSScriptRoot 'launcher.cs'
$Ico = Join-Path $RepoRoot 'resources\app.ico'
$OutExe = Join-Path $RepoRoot 'ZhAigcDetector.exe'

$argsList = @(
    '/nologo',
    '/target:winexe',
    '/optimize+',
    "/out:$OutExe",
    '/reference:System.dll',
    '/reference:System.Windows.Forms.dll'
)
if (Test-Path $Ico) {
    $argsList += "/win32icon:$Ico"
}
$argsList += $Src

& $Csc @argsList
if ($LASTEXITCODE -ne 0) {
    throw "csc.exe failed with exit code $LASTEXITCODE"
}
Write-Host "Built launcher successfully: $OutExe"
