#Requires -Version 5.1
param(
    [switch]$ParserFree,
    [string]$VenvDir,
    [string]$WeightsDir = (Join-Path $env:USERPROFILE 'mori-weights')
)

$ErrorActionPreference = 'Stop'

if (!$VenvDir) {
    $venvName = if ($ParserFree) { 'mori-vton-flat-lay' } else { 'mori-vton' }
    $VenvDir = Join-Path $env:USERPROFILE ".venvs\$venvName"
}
$venv = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($VenvDir)
$weights = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($WeightsDir)
$python = Join-Path $venv 'Scripts\python.exe'
$source = Join-Path $venv 'fashn-src'
$repository = 'https://github.com/fashn-AI/fashn-vton-1.5'
$sourceRevision = '7c0f10af3f91ad4048fe9729c470a13ef905d25a'
$sample = Join-Path $PSScriptRoot '..\data\mau\model.webp'

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program failed with exit code $LASTEXITCODE ($($Arguments[0]))."
    }
}

function Test-Native {
    param([string]$Program, [string[]]$Arguments)
    # PowerShell 5.1 converts redirected native stderr into error records.
    $ErrorActionPreference = 'Continue'
    & $Program @Arguments *> $null
    return $LASTEXITCODE -eq 0
}

if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    Invoke-Checked py @('-3.12', '-m', 'venv', $venv)
}
Invoke-Checked $python @('-c', 'import sys; assert sys.version_info[:2] == (3, 12)')

$patchedVersion = 'from importlib.metadata import version; assert version(''fashn-vton'') == ''1.5.0+mori.1'''
if ($ParserFree -and !(Test-Native $python @('-c', 'from importlib.util import find_spec; assert find_spec(''fashn_human_parser'') is None'))) {
    throw 'Use a separate environment without fashn-human-parser for -ParserFree.'
}
if (!$ParserFree -and (Test-Native $python @('-c', $patchedVersion))) {
    throw 'This environment is parser-free. Use -ParserFree or a separate -VenvDir for research.'
}

$pip = @('-m', 'pip', '--isolated', '--disable-pip-version-check')
$pypi = 'https://pypi.org/simple'
$cpuIndex = 'https://download.pytorch.org/whl/cpu'
$torchReady = 'import torch, torchvision; assert torch.version.cuda is None and torch.version.hip is None; assert torchvision.__version__.endswith(''+cpu'')'
if (!(Test-Native $python @('-c', $torchReady))) {
    Invoke-Checked $python ($pip + @('install', '--index-url', $cpuIndex, 'torch==2.7.1+cpu', 'torchvision==0.22.1+cpu'))
    Invoke-Checked $python @('-c', $torchReady)
}

$downloader = Join-Path $source 'scripts\download_weights.py'
if (!(Test-Path -LiteralPath (Join-Path $source '.git') -PathType Container)) {
    Invoke-Checked git @('init', $source)
}
if (!(Test-Native git @('-C', $source, 'rev-parse', '--verify', 'HEAD'))) {
    Invoke-Checked git @('-C', $source, 'fetch', '--depth', '1', $repository, $sourceRevision)
    Invoke-Checked git @('-C', $source, '-c', 'core.autocrlf=false', 'checkout', '--detach', 'FETCH_HEAD')
}
$revision = & git -C $source rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $revision -ne $sourceRevision) {
    throw "Expected FASHN source at $sourceRevision. Use a fresh -VenvDir."
}

if ($ParserFree) {
    $patchFile = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\patches\fashn-vton-parser-free.patch')).Path
    # A patch applied to the MORI checkout can get CRLF before .gitattributes takes effect.
    $normalizedPatch = Join-Path $source '.git\mori-vton.patch'
    [IO.File]::WriteAllText($normalizedPatch, [IO.File]::ReadAllText($patchFile).Replace("`r`n", "`n"))
    $apply = @('-C', $source, '-c', 'core.autocrlf=false', 'apply')
    if (!(Test-Native git ($apply + @('--reverse', '--check', $normalizedPatch)))) {
        Invoke-Checked git ($apply + @($normalizedPatch))
    }

    if (!(Test-Native $python @('-c', $patchedVersion))) {
        Invoke-Checked $python ($pip + @('install', '--index-url', $pypi, $source))
    }
    Invoke-Checked $python @('-c', $patchedVersion)
    Invoke-Checked $python @('-c', 'from importlib.util import find_spec; assert find_spec(''fashn_human_parser'') is None')
} else {
    # Check metadata here so a broken ONNX Runtime import can reach the CPU fallback.
    if (!(Test-Native $python @('-m', 'pip', '--disable-pip-version-check', 'show', 'fashn-vton'))) {
        Invoke-Checked $python ($pip + @('install', '--index-url', $pypi, $source))
    }
}
Invoke-Checked $python @('-c', $torchReady)

# The upstream downloader caches the human parser under HF_HOME.
# Check the local files directly to avoid acquiring downloader locks on reruns.
$weightsReady = (Test-Path -LiteralPath (Join-Path $weights 'model.safetensors') -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $weights 'dwpose\yolox_l.onnx') -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $weights 'dwpose\dw-ll_ucoco_384.onnx') -PathType Leaf)
if ($weightsReady -and !$ParserFree) {
    $oldOffline = $env:HF_HUB_OFFLINE
    try {
        $env:HF_HUB_OFFLINE = '1'
        $weightsReady = Test-Native $python @('-c', 'from fashn_human_parser import FashnHumanParser; FashnHumanParser(device=''cpu'')')
    } finally {
        $env:HF_HUB_OFFLINE = $oldOffline
    }
}
if (!$weightsReady) {
    $downloadArgs = @('-X', 'utf8', $downloader, '--weights-dir', $weights)
    if ($ParserFree) {
        $downloadArgs += '--skip-human-parser'
    }
    Invoke-Checked $python $downloadArgs
}

$checkPose = @'
import sys
from pathlib import Path
import cv2
import onnxruntime as ort
from fashn_vton.dwpose.wholebody import Wholebody

image = cv2.imread(sys.argv[2])
assert image is not None, 'Cannot read the DWPose smoke-test image'
pose = Wholebody(str(Path(sys.argv[1]) / 'dwpose'), device='cpu')
for session in (pose.session_det, pose.session_pose):
    assert session.get_providers() == ['CPUExecutionProvider']
keypoints, scores = pose(image)
assert keypoints.size and scores.size, 'DWPose did not detect the sample person'
print(f'DWPose OK: ONNX Runtime {ort.__version__}, CPUExecutionProvider')
'@
& $python -c $checkPose $weights $sample
if ($LASTEXITCODE -ne 0) {
    if (!(Test-Native $python @('-m', 'pip', '--disable-pip-version-check', 'show', 'onnxruntime-gpu'))) {
        throw 'DWPose failed with CPUExecutionProvider.'
    }
    # Both distributions install the onnxruntime module. Remove GPU before
    # installing CPU. FASHN metadata still declares onnxruntime-gpu.
    Invoke-Checked $python ($pip + @('uninstall', '-y', 'onnxruntime-gpu'))
    Invoke-Checked $python ($pip + @('install', '--index-url', $pypi, '--force-reinstall', '--no-deps', 'onnxruntime>=1.14.0'))
    Invoke-Checked $python @('-c', $checkPose, $weights, $sample)
}

Invoke-Checked git @('-C', $source, 'rev-parse', 'HEAD')
Invoke-Checked $python @('-m', 'pip', '--disable-pip-version-check', 'freeze')
