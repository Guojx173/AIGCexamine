param(
    [Parameter(Position = 0)]
    [ValidateSet("sync", "run", "test", "eval", "sweep", "lint")]
    [string]$Task = "test",

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"

# 若本机存在 E:\environment 外置环境目录，则默认将虚拟环境与缓存指向该目录（其他机器回退系统默认）
if (Test-Path "E:\environment") {
    if (-not $env:UV_PROJECT_ENVIRONMENT) { $env:UV_PROJECT_ENVIRONMENT = "E:\environment\venvs\AIGCexamine" }
    if (-not $env:UV_CACHE_DIR) { $env:UV_CACHE_DIR = "E:\environment\cache\uv" }
    if (-not $env:PIP_CACHE_DIR) { $env:PIP_CACHE_DIR = "E:\environment\cache\pip" }
    if (-not $env:HF_HOME) { $env:HF_HOME = "E:\environment\cache\huggingface" }
    if (-not $env:TORCH_HOME) { $env:TORCH_HOME = "E:\environment\cache\torch" }
}

switch ($Task) {
    "sync" {
        & uv sync @ExtraArgs
    }
    "run" {
        & uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 @ExtraArgs
    }
    "test" {
        & uv run pytest -m "not gpu" @ExtraArgs
    }
    "eval" {
        & uv run python -m eval.run @ExtraArgs
    }
    "sweep" {
        & uv run python -m eval.sweep @ExtraArgs
    }
    "lint" {
        & uv run ruff check . @ExtraArgs
    }
}

exit $LASTEXITCODE
