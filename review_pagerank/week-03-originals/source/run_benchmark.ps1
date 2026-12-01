param(
    [ValidateSet('main', 'norm', 'both')][string]$Experiment = 'main',
    [string]$Norms = 'l1,l2,linf',
    [double]$Tolerance = 1e-10,
    [string]$Tolerances = '',
    [double]$Damping = 0.85,
    [int]$TopK = 10,
    [double]$ReferenceTolerance = 1e-14,
    [int]$ReferenceMaxIterations = 10000,
    [string]$OutputDir = (Join-Path $PSScriptRoot 'results'),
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

$python = Join-Path $PSScriptRoot '..\work\pagerank-venv\Scripts\python.exe'
$benchmark = Join-Path $PSScriptRoot 'pagerank_benchmark.py'

if (-not (Test-Path -LiteralPath $python)) {
    throw "The project Python environment was not found: $python"
}

$extraArgs = @()
if ($DetailedOutput) {
    $extraArgs += '--verbose-output'
}
if ($Tolerances) {
    $extraArgs += @('--tolerances', $Tolerances)
}

& $python $benchmark `
    --experiment $Experiment `
    --norms $Norms `
    --tolerance $Tolerance `
    --damping $Damping `
    --top-k $TopK `
    --reference-tolerance $ReferenceTolerance `
    --reference-max-iterations $ReferenceMaxIterations `
    --output-dir $OutputDir `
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
