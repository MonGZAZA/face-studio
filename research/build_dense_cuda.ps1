param([string]$PythonPath)

$ErrorActionPreference = 'Stop'
$researchRoot = Split-Path -Parent $PSScriptRoot
$cudaToolkit = Join-Path $researchRoot 'research-data/dense-cuda'
$researchPython = if ($PythonPath) { (Resolve-Path -LiteralPath $PythonPath).Path } else { Join-Path $researchRoot 'research-data/uvff-venv/Scripts/python.exe' }
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vsRoot = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsRoot) { throw 'Visual Studio x64 C++ Build Tools are required for this extension.' }
$vcvars = Join-Path $vsRoot 'VC/Auxiliary/Build/vcvars64.bat'
if (-not (Test-Path -LiteralPath (Join-Path $cudaToolkit 'bin/nvcc.exe'))) { throw 'Run fetch_dense_cuda.py first.' }
& cmd.exe /d /c "`"$vcvars`" >nul && set" | ForEach-Object {
    if ($_ -match '^([A-Za-z0-9_()]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process') }
}
if ($LASTEXITCODE -ne 0) { throw 'The x64 C++ compiler environment did not initialize.' }
$env:CUDA_HOME = $cudaToolkit
$env:CUDA_PATH = $cudaToolkit
$env:PATH = "$(Join-Path $cudaToolkit 'bin');$env:PATH"
$env:TORCH_CUDA_ARCH_LIST = '12.0'
$env:DISTUTILS_USE_SDK = '1'
$env:MAX_JOBS = '3'
& uv pip install --python $researchPython --no-deps --no-build-isolation 'git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $researchPython -c "import torch; import nvdiffrast.torch as dr; print(torch.cuda.get_device_name(0)); print(dr.RasterizeCudaContext(device='cuda'))"
exit $LASTEXITCODE
