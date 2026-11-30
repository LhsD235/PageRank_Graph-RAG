from __future__ import annotations

import gc
import time
from dataclasses import dataclass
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
    possible_edges = vertices * (vertices - 1)
    edge_count = int(round(possible_edges * density))
    # Sample off-diagonal coordinates without replacement. Flat index q is
    # mapped into a conceptual N x (N-1) grid, skipping column == row.
    flat = rng.choice(possible_edges, size=edge_count, replace=False)
    rows64 = flat // (vertices - 1) if vertices > 1 else np.empty(0, dtype=np.int64)
    columns64 = flat % (vertices - 1) if vertices > 1 else np.empty(0, dtype=np.int64)
    columns64 += columns64 >= rows64
    rows = np.ascontiguousarray(rows64, dtype=np.int32)
    columns = np.ascontiguousarray(columns64, dtype=np.int32)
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
def residual_norm(next_rank, rank, norm_code):
    error = 0.0
    for v in range(rank.size):
        delta = abs(next_rank[v] - rank[v])
        if norm_code == 1:
            error += delta
        elif norm_code == 2:
            error += delta * delta
        else:
            error = max(error, delta)
    return np.sqrt(error) if norm_code == 2 else error


@njit(cache=True)
def _pagerank_dense(
    transition_transpose: np.ndarray,
    dangling: np.ndarray,
    damping: float,
    tolerance: float,
    iteration_limit: int,
    stop_on_convergence: bool,
    norm_code: int = 1,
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
            error = residual_norm(next_rank, rank, norm_code)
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
    norm_code: int = 1,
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
            error = residual_norm(next_rank, rank, norm_code)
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
    norm_code: int = 1,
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
            error = residual_norm(next_rank, rank, norm_code)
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
    norm_code: int = 1,
) -> dict[str, Callable[[], tuple[np.ndarray, int, float, bool]]]:
    dense = formats["Dense"].arrays
    csr = formats["CSR"].arrays
    csc = formats["CSC"].arrays
    common = (dangling, damping, tolerance, iteration_limit, stop_on_convergence, norm_code)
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


if __name__ == "__main__":
    from pagerank_study import main
    main()

