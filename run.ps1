$ErrorActionPreference = "Stop"

# Pick the Python env that has qwen-tts + torch installed.
# Override with READALONG_PYTHON if needed.
if (-not $env:READALONG_PYTHON) {
  $candidates = @(
    (Join-Path $PSScriptRoot ".venv\Scripts\python.exe"),
    "$env:USERPROFILE\anaconda3\envs\qwen3-tts\python.exe",
    "$env:LOCALAPPDATA\miniconda3\envs\qwen3-tts\python.exe",
    "$env:USERPROFILE\miniconda3\envs\qwen3-tts\python.exe"
  )
  $found = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
  $env:READALONG_PYTHON = if ($found) { $found } else { "python" }
}

$repoRoot = Split-Path -Parent $PSScriptRoot
if ($env:PYTHONPATH) { $env:PYTHONPATH = "$repoRoot;$env:PYTHONPATH" } else { $env:PYTHONPATH = $repoRoot }
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:PYTHONIOENCODING = "utf-8"

Set-Location $PSScriptRoot
& $env:READALONG_PYTHON -m server.main @args
