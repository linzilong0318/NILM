# build.ps1 —— Windows PowerShell 一键构建（优先 mingw32-make，失败则直接调用 gcc）
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$make = Get-Command mingw32-make -ErrorAction SilentlyContinue
if (-not $make) { $make = Get-Command make -ErrorAction SilentlyContinue }
if ($make) {
    & $make.Source clean all footprint
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    New-Item -ItemType Directory -Force build | Out-Null
    $src = @("src/nilm_context.c", "src/nilm_features.c", "src/nilm_knn.c",
             "src/nilm_events.c", "src/nilm_model_data.c")
    $flags = @("-std=c99", "-Os", "-Wall", "-Wextra", "-Werror", "-pedantic",
               "-ffunction-sections", "-fdata-sections", "-Iinclude", "-Wl,--gc-sections")
    & gcc @flags @src "src/nilm_cli.c" -o "build/nilm_cli.exe" -lm
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & gcc @flags @src "tests/test_nilm.c" -o "build/test_nilm.exe" -lm
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & gcc @flags @src "tests/footprint_main.c" -o "build/footprint.exe" -lm
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Output "build ok:"
Get-ChildItem build -Filter "*.exe" | ForEach-Object { Write-Output ("  " + $_.Name) }
