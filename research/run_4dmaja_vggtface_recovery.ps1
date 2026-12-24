param([string]$Python = 'research-data/dense-cuda-build-venv/Scripts/python.exe')

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$pythonPath = (Resolve-Path -LiteralPath $Python).Path
$data = Join-Path $root 'research-data'
$work = Join-Path $data 'dense-benchmark/vggtface/4dmaja-real-all'
$source = Join-Path $work 'subjects/0'
$recovery = Join-Path $work 'relaxed-bundle-adjustment/0'
foreach ($folder in 'mv_image', 'uv', 'mask') {
    $original = Join-Path $source $folder
    $target = Join-Path $recovery $folder
    New-Item -ItemType Directory -Path $target -Force | Out-Null
    Get-ChildItem -LiteralPath $original -File | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $target
    }
}

$env:PATH = "$(Join-Path $data 'dense-cuda/bin');$env:PATH"
$env:TORCH_HOME = Join-Path $data 'dense-torch-cache'
$env:HF_HOME = Join-Path $data 'dense-hf-cache'
$upstream = Join-Path $data 'vggtface'
$log = Join-Path $work 'infer-relaxed.log'
$mesh = Join-Path $recovery 'result.ply'
$before = (Get-Item -LiteralPath $mesh -ErrorAction SilentlyContinue).LastWriteTimeUtc
Push-Location $upstream
try {
    $timer = [System.Diagnostics.Stopwatch]::StartNew()
    & $pythonPath -u (Join-Path $PSScriptRoot 'run_dense_benchmark.py') --upstream (Join-Path $upstream 'vggtface_infer.py') `
        --BASE_PATHS $recovery --mx_reproj_error 12 --min_inlier_per_frame 128 *> $log
    $status = $LASTEXITCODE
    $seconds = $timer.Elapsed.TotalSeconds.ToString('F3', [cultureinfo]::InvariantCulture)
    Add-Content -LiteralPath $log -Value "BENCHMARK wall_seconds=$seconds exit_code=$status"
    $after = (Get-Item -LiteralPath $mesh -ErrorAction SilentlyContinue).LastWriteTimeUtc
    if ($status -ne 0 -or $null -eq $after -or $after -eq $before) {
        throw 'Relaxed VGGTFace produced no mesh. See infer-relaxed.log.'
    }
} finally {
    Pop-Location
}
