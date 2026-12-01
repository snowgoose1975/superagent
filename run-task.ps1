# Native Windows wrapper for the same portable entry point as run-task.sh.
if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3 -I (Join-Path $PSScriptRoot 'run_task.py') @args
} else {
    & python -I (Join-Path $PSScriptRoot 'run_task.py') @args
}
exit $LASTEXITCODE
