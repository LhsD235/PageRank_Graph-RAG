from __future__ import annotations

import argparse
import csv
import gc
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from numba import njit
from scipy import sparse

"결과를 저장하는 클래스"
@dataclass
class FormatData:
    name: str
    arrays: tuple[np.ndarray, ...]
    conversion_seconds: float
    conversion_q1_seconds: float
    conversion_q3_seconds: float
    conversion_min_seconds: float
    conversion_max_seconds: float
    memory_bytes: int


"PageRank 실행 결과를 저장하는 클래스"
@dataclass
class TimedResult:
    rank: np.ndarray
    iterations: int
    seconds: float
    q1_seconds: float
    q3_seconds: float
    min_seconds: float
    max_seconds: float
    final_residual: float
    converged: bool

"크기와 밀도 목록 해석"
def parse_number_list(text: str, cast: Callable[[str], float | int]) -> list:
    return [cast(part.strip()) for part in text.split(",") if part.strip()]

"Dense, CSR, CSC 형식에서 공유되는 재현 가능한 정규화된 그래프 생성"
def make_normalized_coo(
    vertices: int, density: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create one reproducible normalized graph shared by every format."""
    if vertices <= 0:
        raise ValueError("vertices must be positive")
    if not 0.0 <= density <= 1.0:
        raise ValueError("density must be between 0 and 1")

    rng = np.random.default_rng(seed)
    adjacency = sparse.random(
        vertices,
        vertices,
        density=density,
        format="coo",
        dtype=np.float64,
        random_state=rng,
        data_rvs=lambda size: np.ones(size, dtype=np.float64),
    )
    adjacency.sum_duplicates()

    rows = np.ascontiguousarray(adjacency.row, dtype=np.int32)
    columns = np.ascontiguousarray(adjacency.col, dtype=np.int32)
    out_degree = np.bincount(rows, minlength=vertices).astype(np.float64)
    dangling = np.ascontiguousarray(out_degree == 0.0)

    weights = np.empty(rows.size, dtype=np.float64)
    if rows.size:
        weights[:] = 1.0 / out_degree[rows]
    return rows, columns, weights, dangling


def timing_statistics(values: list[float]) -> tuple[float, float, float, float, float]:
    samples = np.asarray(values, dtype=np.float64)
    return (
        float(np.median(samples)),
        float(np.quantile(samples, 0.25)),
        float(np.quantile(samples, 0.75)),
        float(np.min(samples)),
        float(np.max(samples)),
    )

"자료구조 생성시간 반복 측정"
def measure_builder(builder: Callable[[], object], repeats: int) -> tuple[float, ...]:
    """Measure construction repeatedly without retaining temporary formats."""
    samples: list[float] = []
    for _ in range(repeats):
        gc.collect()
        started = time.perf_counter()
        candidate = builder()
        samples.append(time.perf_counter() - started)
        del candidate
    gc.collect()
    return timing_statistics(samples)

"Dense, CSR, CSC 생성"
def build_formats(
    vertices: int,
    rows: np.ndarray,
    columns: np.ndarray,
    weights: np.ndarray,
    repeats: int,
    rng: np.random.Generator,
) -> dict[str, FormatData]:
    """Build Dense, CSR, and CSC from the same normalized COO coordinates."""
    shape = (vertices, vertices)

    def make_dense() -> np.ndarray:
        matrix = np.zeros(shape, dtype=np.float64)
        matrix[columns, rows] = weights
        return matrix

    def make_csr() -> sparse.csr_matrix:
        matrix = sparse.coo_matrix((weights, (rows, columns)), shape=shape).tocsr()
        matrix.sort_indices()
        return matrix

    def make_csc() -> sparse.csc_matrix:
        matrix = sparse.coo_matrix((weights, (rows, columns)), shape=shape).tocsc()
        matrix.sort_indices()
        return matrix

    builders: dict[str, Callable[[], object]] = {
        "Dense": make_dense,
        "CSR": make_csr,
        "CSC": make_csc,
    }
    conversion_stats: dict[str, tuple[float, ...]] = {}
    names = np.array(list(builders), dtype=object)
    for name in rng.permutation(names):
        conversion_stats[str(name)] = measure_builder(builders[str(name)], repeats)

    dense_transpose = make_dense()
    csr = make_csr()
    csc = make_csc()
    dense_stats = conversion_stats["Dense"]
    csr_stats = conversion_stats["CSR"]
    csc_stats = conversion_stats["CSC"]

    return {
        "Dense": FormatData(
            "Dense", (dense_transpose,), *dense_stats, dense_transpose.nbytes
        ),
        "CSR": FormatData(
            "CSR",
            (csr.indptr, csr.indices, csr.data),
            *csr_stats,
            csr.indptr.nbytes + csr.indices.nbytes + csr.data.nbytes,
        ),
        "CSC": FormatData(
            "CSC",
            (csc.indptr, csc.indices, csc.data),
            *csc_stats,
            csc.indptr.nbytes + csc.indices.nbytes + csc.data.nbytes,
        ),
    }


@njit(cache=True)
def _pagerank_dense(
    transition_transpose: np.ndarray,
    dangling: np.ndarray,
    damping: float,
    tolerance: float,
    iteration_limit: int,
    stop_on_convergence: bool,
) -> tuple[np.ndarray, int, float, bool]:
    """Dense pull using a contiguous, pre-transposed transition matrix."""
    n = dangling.size
    rank = np.full(n, 1.0 / n, dtype=np.float64)
    next_rank = np.empty(n, dtype=np.float64)

    for iteration in range(1, iteration_limit + 1):
        dangling_mass = 0.0
        for u in range(n):
            if dangling[u]:
                dangling_mass += rank[u]
        base = (1.0 - damping) / n + damping * dangling_mass / n

        for v in range(n):
            incoming = 0.0
            for u in range(n):
                incoming += transition_transpose[v, u] * rank[u]
            next_rank[v] = base + damping * incoming

        error = np.nan
        if stop_on_convergence:
            error = 0.0
            for v in range(n):
                error += abs(next_rank[v] - rank[v])
        rank, next_rank = next_rank, rank

        if stop_on_convergence and error < tolerance:
            return rank, iteration, error, True
    return rank, iteration_limit, error, False


@njit(cache=True)
def _pagerank_csr(
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    dangling: np.ndarray,
    damping: float,
    tolerance: float,
    iteration_limit: int,
    stop_on_convergence: bool,
) -> tuple[np.ndarray, int, float, bool]:
    """CSR push over outgoing edges."""
    n = dangling.size
    rank = np.full(n, 1.0 / n, dtype=np.float64)
    next_rank = np.empty(n, dtype=np.float64)

    for iteration in range(1, iteration_limit + 1):
        dangling_mass = 0.0
        for u in range(n):
            if dangling[u]:
                "나가는 간선이 없는 정점의 점수를 합산"
                dangling_mass += rank[u]
        "합산한 점수를 모든 정점에 균등하게 분배"
        base = (1.0 - damping) / n + damping * dangling_mass / n
        next_rank.fill(base)

        for u in range(n):
            scaled_rank = damping * rank[u]
            for p in range(indptr[u], indptr[u + 1]):
                next_rank[indices[p]] += scaled_rank * weights[p]

        error = np.nan
        if stop_on_convergence:
            error = 0.0
            for v in range(n):
                error += abs(next_rank[v] - rank[v])
        rank, next_rank = next_rank, rank

        if stop_on_convergence and error < tolerance:
            return rank, iteration, error, True
    return rank, iteration_limit, error, False


@njit(cache=True)
def _pagerank_csc(
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    dangling: np.ndarray,
    damping: float,
    tolerance: float,
    iteration_limit: int,
    stop_on_convergence: bool,
) -> tuple[np.ndarray, int, float, bool]:
    """CSC pull over incoming edges."""
    n = dangling.size
    rank = np.full(n, 1.0 / n, dtype=np.float64)
    next_rank = np.empty(n, dtype=np.float64)

    for iteration in range(1, iteration_limit + 1):
        dangling_mass = 0.0
        for u in range(n):
            if dangling[u]:
                dangling_mass += rank[u]
        base = (1.0 - damping) / n + damping * dangling_mass / n

        for v in range(n):
            incoming = 0.0
            for p in range(indptr[v], indptr[v + 1]):
                incoming += rank[indices[p]] * weights[p]
            next_rank[v] = base + damping * incoming

        error = np.nan
        if stop_on_convergence:
            error = 0.0
            for v in range(n):
                error += abs(next_rank[v] - rank[v])
        rank, next_rank = next_rank, rank

        "수렴 판정"
        if stop_on_convergence and error < tolerance:
            return rank, iteration, error, True
    return rank, iteration_limit, error, False


def make_calls(
    formats: dict[str, FormatData],
    dangling: np.ndarray,
    damping: float,
    tolerance: float,
    iteration_limit: int,
    stop_on_convergence: bool,
) -> dict[str, Callable[[], tuple[np.ndarray, int, float, bool]]]:
    dense = formats["Dense"].arrays
    csr = formats["CSR"].arrays
    csc = formats["CSC"].arrays
    common = (dangling, damping, tolerance, iteration_limit, stop_on_convergence)
    return {
        "Dense": lambda: _pagerank_dense(dense[0], *common),
        "CSR": lambda: _pagerank_csr(csr[0], csr[1], csr[2], *common),
        "CSC": lambda: _pagerank_csc(csc[0], csc[1], csc[2], *common),
    }

"실행시간 측정 및 결과 반환"
def benchmark_calls(
    calls: dict[str, Callable[[], tuple[np.ndarray, int, float, bool]]],
    repeats: int,
    rng: np.random.Generator,
) -> dict[str, TimedResult]:
    """Warm each method, randomize run order, and return median timings."""
    for call in calls.values():
        call()

    samples: dict[str, list[tuple[float, np.ndarray, int, float, bool]]] = {
        name: [] for name in calls
    }
    names = np.array(list(calls), dtype=object)
    for _ in range(repeats):
        for name in rng.permutation(names):
            started = time.perf_counter()
            rank, iterations, residual, converged = calls[str(name)]()
            elapsed = time.perf_counter() - started
            samples[str(name)].append(
                (elapsed, rank, iterations, residual, converged)
            )

    results: dict[str, TimedResult] = {}
    for name, values in samples.items():
        ordered = sorted(values, key=lambda item: item[0])
        seconds, rank, iterations, residual, converged = ordered[repeats // 2]
        stats = timing_statistics([value[0] for value in values])
        results[name] = TimedResult(
            rank,
            iterations,
            stats[0],
            stats[1],
            stats[2],
            stats[3],
            stats[4],
            residual,
            converged,
        )
    return results


def memory_mib(byte_count: int) -> float:
    return byte_count / (1024.0 * 1024.0)

"메모리 사용량 추정"
def estimate_peak_memory_mib(vertices: int, density: float) -> float:
    """Conservative estimate including COO, all formats, and conversion temporaries."""
    cells = vertices * vertices
    edges = int(round(cells * density))
    persistent_bytes = (
        8 * cells                 # Dense float64
        + 16 * edges              # canonical COO: row, column, value
        + 24 * edges              # CSR and CSC: index and value
        + 8 * (vertices + 1)      # CSR and CSC indptr
    )
    return memory_mib(int(persistent_bytes * 1.75))

"승자 선택: IQR이 겹치는 경우 동점 처리"
def choose_winner(results: dict[str, TimedResult]) -> str:
    """Declare a tie when timing interquartile ranges overlap the best result."""
    best_name = min(results, key=lambda name: results[name].seconds)
    best = results[best_name]
    tied = [
        name
        for name, result in results.items()
        if result.q1_seconds <= best.q3_seconds
        and result.q3_seconds >= best.q1_seconds
    ]
    return best_name if len(tied) == 1 else "Tie(" + "/".join(tied) + ")"


def choose_winner_from_intervals(
    metrics: dict[str, tuple[float, float, float]],
) -> str:
    best_name = min(metrics, key=lambda name: metrics[name][0])
    _, best_q1, best_q3 = metrics[best_name]
    tied = [
        name
        for name, (_, q1, q3) in metrics.items()
        if q1 <= best_q3 and q3 >= best_q1
    ]
    return best_name if len(tied) == 1 else "Tie(" + "/".join(tied) + ")"


def aggregate_summary_rows(
    detailed_rows: list[dict[str, int | float | str | bool]],
) -> list[dict[str, int | float | str | bool]]:
    """Aggregate per-graph results into one wide row per condition and mode."""
    keys = sorted(
        {
            (int(row["vertices"]), float(row["density"]), str(row["mode"]))
            for row in detailed_rows
        }
    )
    summary: list[dict[str, int | float | str | bool]] = []
    for vertices, density, mode in keys:
        matching = [
            row
            for row in detailed_rows
            if int(row["vertices"]) == vertices
            and float(row["density"]) == density
            and str(row["mode"]) == mode
        ]
        base = matching[0]
        row_out: dict[str, int | float | str | bool] = {
            "vertices": vertices,
            "density": density,
            "density_percent": density * 100.0,
            "sparsity": 1.0 - density,
            "sparsity_percent": (1.0 - density) * 100.0,
            "stored_edges_median": float(
                np.median([float(row["stored_edges"]) for row in matching])
            ),
            "graph_samples": len({int(row["graph_sample"]) for row in matching}),
            "mode": mode,
            "graph_model": str(base["graph_model"]),
        }
        winner_metrics: dict[str, tuple[float, float, float]] = {}
        for name in ("Dense", "CSR", "CSC"):
            format_rows = [row for row in matching if row["format"] == name]
            ms_values = [float(row["ms_per_iteration"]) for row in format_rows]
            second_values = [float(row["seconds"]) for row in format_rows]
            build_values = [float(row["conversion_seconds"]) for row in format_rows]
            iteration_values = [float(row["iterations"]) for row in format_rows]
            ms_stats = timing_statistics(ms_values)
            second_stats = timing_statistics(second_values)
            build_stats = timing_statistics(build_values)
            row_out[f"{name}_iterations_median"] = float(np.median(iteration_values))
            row_out[f"{name}_seconds_median"] = second_stats[0]
            row_out[f"{name}_seconds_q1"] = second_stats[1]
            row_out[f"{name}_seconds_q3"] = second_stats[2]
            row_out[f"{name}_ms_per_iteration_median"] = ms_stats[0]
            row_out[f"{name}_ms_per_iteration_q1"] = ms_stats[1]
            row_out[f"{name}_ms_per_iteration_q3"] = ms_stats[2]
            row_out[f"{name}_conversion_seconds_median"] = build_stats[0]
            row_out[f"{name}_memory_mib_median"] = float(
                np.median([float(row["memory_mib"]) for row in format_rows])
            )
            if mode == "converged":
                row_out[f"{name}_converged_all"] = all(
                    bool(row["convergence_reached"]) for row in format_rows
                )
                row_out[f"{name}_final_residual_median"] = float(
                    np.median([float(row["final_residual"]) for row in format_rows])
                )
            metric_stats = second_stats if mode == "converged" else ms_stats
            winner_metrics[name] = metric_stats[:3]
        row_out["fastest_format"] = choose_winner_from_intervals(winner_metrics)
        summary.append(row_out)
    return summary


def print_dynamic_table(headers: list[str], rows: list[list[str]]) -> None:
    """Print a table whose column widths adapt to the actual values."""
    widths = [len(header) for header in headers]
    for row in rows:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))

    def render(row: list[str], header: bool = False) -> str:
        cells = []
        for index, value in enumerate(row):
            if header or index < 2:
                cells.append(value.ljust(widths[index]))
            else:
                cells.append(value.rjust(widths[index]))
        return " | ".join(cells)

    print(render(headers, header=True))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(render(row))


def print_compact_summary(
    summary_rows: list[dict[str, int | float | str | bool]],
) -> None:
    fixed_rows: list[list[str]] = []
    converged_rows: list[list[str]] = []
    for row in summary_rows:
        common = [
            f"{int(row['vertices']):,}",
            f"{float(row['density_percent']):g}%",
        ]
        if row["mode"] == "fixed":
            fixed_rows.append(
                common
                + [
                    f"{float(row['Dense_ms_per_iteration_median']):.4f}",
                    f"{float(row['CSR_ms_per_iteration_median']):.4f}",
                    f"{float(row['CSC_ms_per_iteration_median']):.4f}",
                    str(row["fastest_format"]),
                ]
            )
        else:
            all_converged = all(
                bool(row[f"{name}_converged_all"])
                for name in ("Dense", "CSR", "CSC")
            )
            converged_rows.append(
                common
                + [
                    f"{float(row['Dense_iterations_median']):.0f}",
                    f"{float(row['Dense_seconds_median']) * 1000.0:.3f}",
                    f"{float(row['CSR_seconds_median']) * 1000.0:.3f}",
                    f"{float(row['CSC_seconds_median']) * 1000.0:.3f}",
                    "yes" if all_converged else "NO",
                    str(row["fastest_format"]),
                ]
            )

    print("\nFixed iterations: median kernel time")
    print_dynamic_table(
        ["Vertices", "Density", "Dense ms/iter", "CSR ms/iter", "CSC ms/iter", "Winner"],
        fixed_rows,
    )
    print("\nConvergence: median total time")
    print_dynamic_table(
        [
            "Vertices", "Density", "Iterations", "Dense ms", "CSR ms", "CSC ms",
            "All converged", "Winner",
        ],
        converged_rows,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="500,1000,2000")
    parser.add_argument("--densities", default="0.001,0.01,0.1,0.5")
    parser.add_argument("--fixed-iterations", type=int, default=20)
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("--damping", type=float, default=0.85)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--graph-samples", type=int, default=3)
    parser.add_argument("--build-repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-dense-mib", type=float, default=512.0)
    parser.add_argument("--max-estimated-mib", type=float, default=8192.0)
    parser.add_argument("--verbose-output", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("pagerank_experiment_results.csv"),
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=Path(__file__).with_name("pagerank_experiment_summary.csv"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sizes = parse_number_list(args.sizes, int)
    densities = parse_number_list(args.densities, float)
    if not sizes or not densities:
        raise ValueError("sizes and densities must not be empty")
    if args.repeats <= 0 or args.repeats % 2 == 0:
        raise ValueError("repeats must be a positive odd number")
    if args.graph_samples <= 0:
        raise ValueError("graph-samples must be positive")
    if args.build_repeats <= 0 or args.build_repeats % 2 == 0:
        raise ValueError("build-repeats must be a positive odd number")
    if args.fixed_iterations <= 0 or args.max_iterations <= 0:
        raise ValueError("iteration limits must be positive")
    if not 0.0 < args.damping < 1.0:
        raise ValueError("damping must be between 0 and 1")
    if args.tolerance <= 0.0:
        raise ValueError("tolerance must be positive")
    if args.max_dense_mib <= 0.0 or args.max_estimated_mib <= 0.0:
        raise ValueError("memory limits must be positive")

    fields = [
        "vertices", "density", "sparsity", "stored_edges", "graph_model",
        "graph_sample", "graph_seed", "self_loops", "estimated_peak_mib",
        "format", "mode", "iterations", "seconds", "timing_q1_seconds",
        "timing_q3_seconds", "timing_min_seconds", "timing_max_seconds",
        "ms_per_iteration", "conversion_seconds", "conversion_q1_seconds",
        "conversion_q3_seconds", "conversion_min_seconds",
        "conversion_max_seconds", "memory_bytes", "memory_mib",
        "convergence_reached", "final_residual", "format_max_error", "rank_sum",
    ]
    output_rows: list[dict[str, int | float | str | bool]] = []
    order_rng = np.random.default_rng(args.seed + 1)
    build_rng = np.random.default_rng(args.seed + 2)

    print("Single-threaded Numba experiment: Dense vs CSR vs CSC")
    print(
        f"sizes={sizes}, densities={densities}, timing_median_of={args.repeats}, "
        f"graph_samples={args.graph_samples}, build_median_of={args.build_repeats}\n"
    )

    for size_index, vertices in enumerate(sizes):
        dense_mib = memory_mib(vertices * vertices * np.dtype(np.float64).itemsize)
        if dense_mib > args.max_dense_mib:
            print(
                f"SKIP N={vertices:,}: Dense requires {dense_mib:,.1f} MiB "
                f"> limit {args.max_dense_mib:,.1f} MiB"
            )
            continue

        for density_index, density in enumerate(densities):
            estimated_peak_mib = estimate_peak_memory_mib(vertices, density)
            if estimated_peak_mib > args.max_estimated_mib:
                print(
                    f"SKIP N={vertices:,}, density={density:.4%}: estimated peak "
                    f"{estimated_peak_mib:,.1f} MiB > limit "
                    f"{args.max_estimated_mib:,.1f} MiB"
                )
                continue

            print(
                f"Running N={vertices:,}, density={density:.4%}, "
                f"graph samples={args.graph_samples}..."
            )

            for graph_sample in range(1, args.graph_samples + 1):
                graph_seed = (
                    args.seed
                    + size_index * 1_000_000
                    + density_index * 10_000
                    + graph_sample - 1
                )
                rows, columns, weights, dangling = make_normalized_coo(
                    vertices, density, graph_seed
                )
                formats = build_formats(
                    vertices, rows, columns, weights, args.build_repeats, build_rng
                )
                self_loops = int(np.count_nonzero(rows == columns))
                if args.verbose_output:
                    print(
                        f"N={vertices:,}, density={density:.4%}, "
                        f"sample={graph_sample}/{args.graph_samples}, "
                        f"edges={rows.size:,}, dangling={int(dangling.sum()):,}, "
                        f"self_loops={self_loops}"
                    )

                modes = [
                    ("fixed", args.fixed_iterations, False),
                    ("converged", args.max_iterations, True),
                ]
                condition_table_rows: list[list[str]] = []
                for mode, iteration_limit, stop_on_convergence in modes:
                    calls = make_calls(
                        formats, dangling, args.damping, args.tolerance,
                        iteration_limit, stop_on_convergence,
                    )
                    results = benchmark_calls(calls, args.repeats, order_rng)
                    reference = results["Dense"].rank

                    for name in ("Dense", "CSR", "CSC"):
                        result = results[name]
                        error = float(np.max(np.abs(result.rank - reference)))
                        if not np.allclose(
                            result.rank, reference, rtol=1e-9, atol=1e-12
                        ):
                            raise RuntimeError(
                                f"PageRank mismatch: N={vertices}, "
                                f"density={density}, sample={graph_sample}, "
                                f"mode={mode}, format={name}, max_error={error}"
                            )
                        format_data = formats[name]
                        milliseconds = result.seconds * 1000.0 / result.iterations
                        residual_value: float | str = (
                            result.final_residual if stop_on_convergence else ""
                        )
                        convergence_value: bool | str = (
                            result.converged if stop_on_convergence else ""
                        )
                        output_rows.append(
                            {
                                "vertices": vertices,
                                "density": density,
                                "sparsity": 1.0 - density,
                                "stored_edges": rows.size,
                                "graph_model": "directed_uniform_random",
                                "graph_sample": graph_sample,
                                "graph_seed": graph_seed,
                                "self_loops": self_loops,
                                "estimated_peak_mib": estimated_peak_mib,
                                "format": name,
                                "mode": mode,
                                "iterations": result.iterations,
                                "seconds": result.seconds,
                                "timing_q1_seconds": result.q1_seconds,
                                "timing_q3_seconds": result.q3_seconds,
                                "timing_min_seconds": result.min_seconds,
                                "timing_max_seconds": result.max_seconds,
                                "ms_per_iteration": milliseconds,
                                "conversion_seconds": format_data.conversion_seconds,
                                "conversion_q1_seconds": (
                                    format_data.conversion_q1_seconds
                                ),
                                "conversion_q3_seconds": (
                                    format_data.conversion_q3_seconds
                                ),
                                "conversion_min_seconds": (
                                    format_data.conversion_min_seconds
                                ),
                                "conversion_max_seconds": (
                                    format_data.conversion_max_seconds
                                ),
                                "memory_bytes": format_data.memory_bytes,
                                "memory_mib": memory_mib(format_data.memory_bytes),
                                "convergence_reached": convergence_value,
                                "final_residual": residual_value,
                                "format_max_error": error,
                                "rank_sum": float(result.rank.sum()),
                            }
                        )

                        timing_iqr = (
                            f"{result.q1_seconds * 1000 / result.iterations:.4f}-"
                            f"{result.q3_seconds * 1000 / result.iterations:.4f}"
                        )
                        status = (
                            "yes" if result.converged else "NO"
                        ) if stop_on_convergence else "-"
                        residual_text = (
                            f"{result.final_residual:.2e}"
                            if stop_on_convergence else "-"
                        )
                        condition_table_rows.append(
                            [
                                mode, name, str(result.iterations),
                                f"{milliseconds:.4f}", timing_iqr,
                                f"{format_data.conversion_seconds * 1000.0:.3f}",
                                f"{memory_mib(format_data.memory_bytes):.3f}",
                                status, residual_text, f"{error:.3e}",
                            ]
                        )

                    if args.verbose_output:
                        winner = choose_winner(results)
                        print(f"  {mode} winner: {winner}")

                if args.verbose_output:
                    print_dynamic_table(
                        [
                            "Mode", "Format", "Iterations", "Median ms/iter",
                            "IQR ms/iter", "Build ms", "Memory MiB", "Converged",
                            "Residual", "Format error",
                        ],
                        condition_table_rows,
                    )
                    print()

                del formats, rows, columns, weights, dangling
                gc.collect()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    summary_rows = aggregate_summary_rows(output_rows)
    print_compact_summary(summary_rows)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_output.open("w", newline="", encoding="utf-8-sig") as handle:
        summary_fields = list(summary_rows[0]) if summary_rows else []
        if summary_fields:
            writer = csv.DictWriter(handle, fieldnames=summary_fields)
            writer.writeheader()
            writer.writerows(summary_rows)

    print(f"Saved {len(output_rows)} detailed rows to {args.output.resolve()}")
    print(
        f"Saved {len(summary_rows)} row/column summary rows to "
        f"{args.summary_output.resolve()}"
    )


if __name__ == "__main__":
    main()
