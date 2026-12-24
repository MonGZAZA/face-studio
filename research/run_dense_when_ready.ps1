$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$data = Join-Path $root 'research-data'
$python = Join-Path $data 'dense-cuda-build-venv/Scripts/python.exe'
$cudaBin = Join-Path $data 'dense-cuda/bin'
$env:PATH = "$cudaBin;$env:PATH"
$env:PYTHONUNBUFFERED = '1'
$deadline = (Get-Date).AddHours(3)

function Wait-BenchmarkFiles([string[]]$Files) {
    while ($true) {
        $pending = @($Files | Where-Object { -not (Test-Path -LiteralPath $_) })
        if ($pending.Count -eq 0) { return }
        if ((Get-Date) -gt $deadline) { throw "Timed out waiting for $($pending -join ', ')" }
        Write-Output "Still waiting for $($pending -join ', ')"
        Start-Sleep -Seconds 30
    }
}

$weights = Join-Path $data 'dense-weights'
$uvWeights = Join-Path $weights 'uv.ckpt.verified.json'
$vggtWeights = Join-Path $weights 'vggt_weights.pt.verified.json'
$fusionWeights = Join-Path $weights 'fusion_net.pth.verified.json'
$parserWeights = Join-Path $data 'dense-torch-cache/hub/checkpoints/face_parsing.farl.celebm.main_ema_181500_jit.pt.verified.json'
Wait-BenchmarkFiles @($uvWeights, $parserWeights)

$probe = "import torch,cv2,facer,pytorch_lightning,timm,environs,omegaconf,einops,pycolmap,largesteps,nvdiffrast,igl; assert torch.cuda.is_available() and pycolmap.__version__ == '3.11.1'"
while ($true) {
    $probeOutput = & $python -c $probe 2>&1
    if ($LASTEXITCODE -eq 0) { break }
    Write-Output ($probeOutput | Select-Object -Last 1)
    if ((Get-Date) -gt $deadline) { throw 'Preprocessor dependencies did not become available.' }
    Start-Sleep -Seconds 30
}

$ready = @()
foreach ($model in @('uvfacefusion', 'vggtface')) {
    if ($model -eq 'uvfacefusion') { Wait-BenchmarkFiles @($vggtWeights, $fusionWeights) }
    else { Wait-BenchmarkFiles @($vggtWeights) }
    & $python research/run_dense_benchmark.py $model --subjects 0
    if ($LASTEXITCODE -eq 0) { $ready += $model }
    else { Write-Output "$model smoke inference failed. See the subject 0 run logs." }
}

foreach ($model in $ready) {
    & $python research/run_dense_benchmark.py $model
    & $python research/score_dense_benchmark.py
}

& $python research/score_dense_benchmark.py
exit $LASTEXITCODE
