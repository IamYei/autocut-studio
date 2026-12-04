$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
$Sln = Join-Path $RootDir "desktop\AutoCut.sln"
$DesktopProj = Join-Path $RootDir "desktop\AutoCut.Desktop\AutoCut.Desktop.csproj"
$Dist = Join-Path $RootDir "dist"

Write-Host "==> Running Python backend tests..."
python -m unittest discover -s (Join-Path $RootDir "tests") -v

foreach ($Edition in @("External", "Internal")) {
    Write-Host "==> Testing and publishing $Edition Edition..."
    dotnet test $Sln -c Release -p:AutoCutEdition=$Edition
    $OutDir = Join-Path $Dist $Edition
    dotnet publish $DesktopProj -c Release -p:AutoCutEdition=$Edition -o $OutDir
    Copy-Item (Join-Path $RootDir "LICENSE") $OutDir -Force
    Copy-Item (Join-Path $RootDir "THIRD_PARTY_LICENSES.md") $OutDir -Force
}

Write-Host "==> Dual-edition build complete: $Dist"
