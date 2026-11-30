param(
    [ValidateSet('Scale', 'Density', 'Norm', 'Crossover', 'All')]
    [string]$Study = 'All',
    [int]$Repeats = 3,
    [int]$GraphSamples = 3,
    [int]$BuildRepeats = 3,
    [int]$FixedIterations = 20,
    [int]$MaxIterations = 1000,
    [double]$Tolerance = 1e-10,
    [string]$NormTolerances = '1e-4,1e-6,1e-8,1e-10',
    [int]$TopK = 10,
    [int]$Seed = 7,
    [string]$CrossoverDensities = '0.60,0.65,0.70,0.75,0.80',
    [string]$OutputRoot = (Join-Path $PSScriptRoot 'results'),
    [switch]$DetailedOutput
)

$runner = Join-Path $PSScriptRoot 'run_benchmark.ps1'
if (-not (Test-Path -LiteralPath $runner)) {
    throw "Benchmark runner was not found: $runner"
}

$common = @{
    Repeats = $Repeats
    GraphSamples = $GraphSamples
    BuildRepeats = $BuildRepeats
    FixedIterations = $FixedIterations
    MaxIterations = $MaxIterations
    Tolerance = $Tolerance
    TopK = $TopK
    Seed = $Seed
}
if ($DetailedOutput) {
    $common.DetailedOutput = $true
}

function Invoke-Study {
    param(
        [string]$Name,
        [string]$Experiment,
        [string]$Sizes,
        [string]$Densities,
        [string]$Tolerances = ''
    )
    $outputDir = Join-Path $OutputRoot $Name.ToLowerInvariant()
    Write-Host "`n=== $Name experiment ==="
    $specific = @{
        Experiment = $Experiment
        Sizes = $Sizes
        Densities = $Densities
        OutputDir = $outputDir
    }
    if ($Tolerances) {
        $specific.Tolerances = $Tolerances
    }
    & $runner @common @specific
    if ($LASTEXITCODE -ne 0) {
        throw "$Name experiment failed with exit code $LASTEXITCODE"
    }
}

if ($Study -in @('Scale', 'All')) {
    Invoke-Study -Name 'Scale' -Experiment 'main' `
        -Sizes '500,1000,2000,4000,8000' -Densities '0.01'
}
if ($Study -in @('Density', 'All')) {
    Invoke-Study -Name 'Density' -Experiment 'main' `
        -Sizes '2000' -Densities '0.001,0.01,0.05,0.10,0.20,0.40,0.60,0.80'
}
if ($Study -in @('Norm', 'All')) {
    Invoke-Study -Name 'Norm' -Experiment 'norm' `
        -Sizes '2000' -Densities '0.001,0.10,0.60' -Tolerances $NormTolerances
}
if ($Study -eq 'Crossover') {
    Invoke-Study -Name 'Crossover' -Experiment 'main' `
        -Sizes '2000' -Densities $CrossoverDensities
}
