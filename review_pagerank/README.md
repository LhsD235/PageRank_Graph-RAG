# PageRank storage-format experiment

This project tests which storage format is most efficient for PageRank as graph
size and sparsity change. The compared formats are Dense, CSR, and CSC. COO is
used only as a common graph-construction representation and is not benchmarked.

## Fairness controls

- Every format is built from the exact same unique edge coordinates.
- All data values use `float64`; sparse indices use `int32` where supported.
- All PageRank kernels use single-threaded Numba code.
- Dense stores the transposed transition matrix contiguously and uses pull.
- CSR uses source-oriented push; CSC uses destination-oriented pull.
- Initial rank, damping, dangling-node redistribution, and tolerance are equal.
- Compilation and one warm-up call are excluded from timing.
- Method order is randomized; median, Q1, Q3, minimum, and maximum are recorded.
- Every size/density condition uses multiple independently generated graphs.
- Format-construction time is measured repeatedly and reported as a median.
- Dense, CSR, and CSC results are checked for numerical agreement.
- The experiment reports final residual and explicit convergence success.
- Fixed mode omits convergence checking so it measures the update kernel itself.
- Overlapping timing IQRs are reported as a tie instead of forcing a winner.

## Run in VS Code

Open `pagerank_benchmark.py` and press the Python run button, or run this in the
VS Code terminal from the repository root:

```powershell
python -m pip install -r review_pagerank/requirements.txt
.\review_pagerank\run_benchmark.ps1
```

Default experiment:

- vertices: `500, 1000, 2000`
- densities: `0.001, 0.01, 0.1, 0.5` (0.1%, 1%, 10%, 50%)
- fixed iterations: 20
- convergence tolerance: `1e-10`
- repeats: 5, with the median reported
- graph samples per condition: 3
- format construction repeats: 3

Custom experiment:

```powershell
.\review_pagerank\run_benchmark.ps1 `
  -Sizes "500,1000,2000,4000" `
  -Densities "0.001,0.005,0.01,0.05,0.1,0.25,0.5" `
  -Repeats 7 `
  -GraphSamples 5 `
  -BuildRepeats 5
```

The default Dense memory safety limit is 512 MiB. A size whose Dense matrix
would exceed that limit is skipped. A second 8 GiB safety limit estimates peak
memory for the canonical COO arrays, Dense, CSR, CSC, and conversion temporaries.
Change these only when enough RAM is available:

```powershell
.\review_pagerank\run_benchmark.ps1 -Sizes "8000" -MaxDenseMiB 1024 -MaxEstimatedMiB 8192
```

## Output

Two CSV files are produced:

- `pagerank_experiment_summary.csv`: one aggregated row per graph condition and
  mode, with separate Dense, CSR, and CSC median/Q1/Q3 columns. This is the
  easiest file to read in Excel.
- `pagerank_experiment_results.csv`: detailed long-format data with one format
  per graph sample and format. It includes seeds, timing dispersion, convergence
  status, residuals, build-time dispersion, and accuracy checks.

The terminal also prints a dynamically sized table for every graph condition.
By default it shows only progress lines and two compact final tables. Detailed
per-graph tables remain in the CSV files. To also print every graph sample:

```powershell
.\review_pagerank\run_benchmark.ps1 -DetailedOutput
```

Each graph condition has two measurement modes:

- `fixed`: exactly the same number of PageRank iterations, for kernel comparison.
- `converged`: runs until the same convergence tolerance is reached or the
  maximum iteration count is reached. Always check `convergence_reached`.

`format_max_error` measures agreement with Dense; it is not a convergence error.
`final_residual` is the L1 change between consecutive PageRank vectors and is the
value used by the convergence test.

For the project report, use the fixed-mode rows to compare calculation speed and
the converged rows to describe practical total PageRank time. Report conversion
time and memory separately instead of mixing them into kernel time.

The benchmark intentionally compares controlled, single-threaded Numba kernels.
Its conclusions therefore apply to these implementations, not automatically to
multi-threaded BLAS, GPU, or other library implementations.
