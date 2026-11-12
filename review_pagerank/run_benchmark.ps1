param(
    [string]$Sizes = "500,1000,2000",
    [string]$Densities = "0.001,0.01,0.1,0.5",
    [int]$FixedIterations = 20,
    [int]$MaxIterations = 100,
    [int]$Repeats = 5,
    [int]$GraphSamples = 3,
    [int]$BuildRepeats = 3,
    [int]$Seed = 7,
    [double]$MaxDenseMiB = 512,
    [double]$MaxEstimatedMiB = 8192,
    [switch]$DetailedOutput
)

$python = Get-Command python -CommandType Application -ErrorAction SilentlyContinue |
    Select-Object -First 1
$benchmark = Join-Path $PSScriptRoot 'pagerank_benchmark.py'

if (-not $python) {
    throw 'Python was not found. Activate your project environment or add Python to PATH.'
}

$extraArgs = @()
if ($DetailedOutput) {
    $extraArgs += '--verbose-output'
}

& $python.Source $benchmark `
    --sizes $Sizes `
    --densities $Densities `
    --fixed-iterations $FixedIterations `
    --max-iterations $MaxIterations `
    --repeats $Repeats `
    --graph-samples $GraphSamples `
    --build-repeats $BuildRepeats `
    --seed $Seed `
    --max-dense-mib $MaxDenseMiB `
    --max-estimated-mib $MaxEstimatedMiB `
    @extraArgs

exit $LASTEXITCODE
