"""Experiment orchestration; numerical kernels live in pagerank_benchmark.py."""
import argparse
import csv
import gc
import json
import platform
import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy
import numba
from scipy.stats import spearmanr

from pagerank_benchmark import (
    make_normalized_coo, build_formats, make_calls, benchmark_calls,
    timing_statistics, memory_mib, estimate_peak_memory_mib, print_dynamic_table,
    choose_winner_from_intervals,
)

NORMS = {"l1": 1, "l2": 2, "linf": 3}


def stable_graph_seed(base_seed, vertices, density, sample):
    """Keep a graph invariant when experiment lists or their order change."""
    key = f"{base_seed}|{vertices}|{density:.17g}|{sample}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", choices=("main", "norm", "both"), default="main")
    p.add_argument("--sizes", default="500,1000,2000")
    p.add_argument("--densities", default="0.001,0.01,0.1,0.5")
    p.add_argument("--norms", default="l1,l2,linf")
    p.add_argument("--tolerance", type=float, default=1e-10)
    p.add_argument("--tolerances", help="Norm-study tolerance list; otherwise use --tolerance")
    p.add_argument("--fixed-iterations", type=int, default=20)
    p.add_argument("--max-iterations", type=int, default=100)
    p.add_argument("--damping", type=float, default=0.85)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--graph-samples", type=int, default=3)
    p.add_argument("--build-repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--reference-tolerance", type=float, default=1e-14)
    p.add_argument("--reference-max-iterations", type=int, default=10000)
    p.add_argument("--max-dense-mib", type=float, default=512)
    p.add_argument("--max-estimated-mib", type=float, default=8192)
    p.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results")
    p.add_argument("--verbose-output", action="store_true")
    a = p.parse_args()
    a.sizes = list(dict.fromkeys(int(x.strip()) for x in a.sizes.split(",") if x.strip()))
    a.densities = list(dict.fromkeys(float(x.strip()) for x in a.densities.split(",") if x.strip()))
    a.norms = list(dict.fromkeys(x.strip().lower() for x in a.norms.split(",") if x.strip()))
    a.tolerances = list(dict.fromkeys(float(x.strip()) for x in (a.tolerances or str(a.tolerance)).split(",") if x.strip()))
    if not a.sizes or any(n <= 0 or n > np.iinfo(np.int32).max for n in a.sizes):
        p.error("sizes must be positive int32 values")
    if not a.densities or any(not np.isfinite(d) or not 0 <= d <= 1 for d in a.densities):
        p.error("densities must be finite values in [0, 1]")
    if not a.norms or any(n not in NORMS for n in a.norms):
        p.error("norms must be l1,l2,linf")
    for key in ("fixed_iterations", "max_iterations", "graph_samples", "top_k", "reference_max_iterations"):
        if getattr(a, key) <= 0:
            p.error(f"{key} must be positive")
    for key in ("repeats", "build_repeats"):
        if getattr(a, key) <= 0 or getattr(a, key) % 2 == 0:
            p.error(f"{key} must be positive and odd")
    if not 0 < a.damping < 1 or a.seed < 0:
        p.error("damping must be in (0,1); seed must be nonnegative")
    positives = [a.tolerance, a.reference_tolerance, a.max_dense_mib, a.max_estimated_mib] + a.tolerances
    if not a.tolerances or any(not np.isfinite(x) or x <= 0 for x in positives):
        p.error("tolerances and memory limits must be finite and positive")
    if a.reference_tolerance >= min([a.tolerance] + a.tolerances):
        p.error("reference tolerance must be stricter than all experiment tolerances")
    return a


def reference_vector(vertices, rows, columns, weights, dangling, a):
    """Independent SciPy SpMV reference, excluded from all benchmark timers."""
    transition = scipy.sparse.coo_matrix((weights, (columns, rows)), shape=(vertices, vertices)).tocsr()
    rank = np.full(vertices, 1.0 / vertices)
    for iteration in range(1, a.reference_max_iterations + 1):
        base = (1 - a.damping) / vertices + a.damping * rank[dangling].sum() / vertices
        new = base + a.damping * (transition @ rank)
        residual = float(np.abs(new - rank).sum())
        rank = new
        if residual < a.reference_tolerance:
            return rank, iteration, residual, True
    return rank, iteration, residual, False


def accuracy_metrics(rank, reference, valid, k):
    metrics = {"accuracy_valid": valid, "rank_sum": float(rank.sum()),
               "rank_min": float(rank.min()), "negative_count": int((rank < 0).sum()),
               "rank_finite": bool(np.isfinite(rank).all()), "top_k_effective": min(k, rank.size)}
    names = ("reference_error_l1", "reference_error_l2", "reference_error_linf", "top_k_overlap", "spearman", "reference_top_k_gap")
    if not valid:
        metrics.update(dict.fromkeys(names, ""))
        return metrics
    diff = rank - reference
    k = metrics["top_k_effective"]
    # Descending score, then ascending vertex ID for exact ties.
    ids = np.arange(rank.size)
    actual_order = np.lexsort((ids, -rank))
    reference_order = np.lexsort((ids, -reference))
    metrics.update(reference_error_l1=float(np.abs(diff).sum()),
                   reference_error_l2=float(np.linalg.norm(diff)),
                   reference_error_linf=float(np.abs(diff).max()),
                   top_k_overlap=float(np.intersect1d(actual_order[:k], reference_order[:k]).size / k),
                   reference_top_k_gap=float(reference[reference_order[k-1]] - reference[reference_order[k]]) if k < rank.size else "")
    # Constant vectors have no defined Spearman correlation.
    metrics["spearman"] = float(spearmanr(rank, reference).statistic) if np.ptp(rank) > 0 and np.ptp(reference) > 0 else ""
    return metrics


def summarize(rows):
    keys = sorted({(r["vertices"], r["density"], r["mode"], r["norm"], r["tolerance"]) for r in rows})
    summary = []
    numeric = ("seconds", "ms_per_iteration", "iterations", "final_residual", "conversion_seconds", "memory_mib",
               "reference_error_l1", "reference_error_l2", "reference_error_linf", "top_k_overlap", "spearman", "rank_sum", "reference_top_k_gap")
    for key in keys:
        matching = [r for r in rows if (r["vertices"], r["density"], r["mode"], r["norm"], r["tolerance"]) == key]
        row = dict(zip(("vertices", "density", "mode", "norm", "tolerance"), key))
        row["graph_samples"] = len({r["graph_sample"] for r in matching})
        winner = {}
        for name in ("Dense", "CSR", "CSC"):
            group = [r for r in matching if r["format"] == name]
            for metric in numeric:
                values = [r[metric] for r in group if r[metric] != "" and np.isfinite(r[metric])]
                stats = timing_statistics(values) if values else ("",) * 5
                for label, value in zip(("median", "q1", "q3", "min", "max"), stats):
                    row[f"{name}_{metric}_{label}"] = value
            row[f"{name}_converged_all"] = all(r["convergence_reached"] is True for r in group) if key[2] != "fixed" else ""
            row[f"{name}_accuracy_valid_count"] = sum(r["accuracy_valid"] for r in group)
            row[f"{name}_negative_count_max"] = max(r["negative_count"] for r in group)
            metric = "ms_per_iteration" if key[2] == "fixed" else "seconds"
            winner[name] = tuple(row[f"{name}_{metric}_{label}"] for label in ("median", "q1", "q3"))
        row["fastest_format"] = choose_winner_from_intervals(winner)
        summary.append(row)
    return summary


def write_csv(path, rows):
    if not rows:
        return
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_norm_summary(summary):
    """Group conditions and align format times; CSR accuracy is labeled explicitly."""
    print("Times: median total ms. Iter/error/Top-k: CSR representative values.")
    print("All format-specific accuracy values remain in CSV. Top-k is a percentage.")
    print("Same tolerance does not mean same accuracy. Smaller Ref L1 is better.")
    conditions = sorted({(int(r['vertices']), float(r['density'])) for r in summary})
    for n, density in conditions:
        print(f"\nN={n:,} | density={density:.2%}")
        selected = [r for r in summary if int(r['vertices']) == n and float(r['density']) == density]
        selected.sort(key=lambda r: (-float(r['tolerance']), NORMS[r['norm']]))
        table = []
        for r in selected:
            err = r['CSR_reference_error_l1_median']
            top = r['CSR_top_k_overlap_median']
            valid = all(int(r[f'{name}_accuracy_valid_count']) == int(r['graph_samples']) for name in ('Dense', 'CSR', 'CSC'))
            converged = all(str(r[f'{name}_converged_all']).lower() == 'true' for name in ('Dense', 'CSR', 'CSC'))
            table.append([f"{float(r['tolerance']):.0e}", r['norm'].upper(),
                          *[f"{float(r[f'{name}_seconds_median'])*1000:.4f}" for name in ('Dense', 'CSR', 'CSC')],
                          f"{float(r['CSR_iterations_median']):g}",
                          f"{float(err):.2e}" if err != '' else 'invalid',
                          f"{float(top)*100:.1f}%" if top != '' else 'invalid',
                          'OK' if valid and converged else 'CHECK'])
        print_dynamic_table(['Tol', 'Norm', 'Dense ms', 'CSR ms', 'CSC ms', 'CSR iter', 'CSR Ref L1', 'CSR Top-k', 'Status'], table)


def main():
    a = parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = a.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(exist_ok=False)
    metadata = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    metadata.update(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__, platform=platform.platform())
    (run_dir / "settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    datasets = {"main": [], "norm": []}
    order_rng = np.random.default_rng(a.seed + 1)
    build_rng = np.random.default_rng(a.seed + 2)
    for si, n in enumerate(a.sizes):
        for di, density in enumerate(a.densities):
            estimated = estimate_peak_memory_mib(n, density)
            if memory_mib(8*n*n) > a.max_dense_mib or estimated > a.max_estimated_mib:
                print(f"SKIP N={n}, density={density}: memory limit")
                continue
            print(f"Running N={n:,}, density={density:.4%}, samples={a.graph_samples}", flush=True)
            for sample in range(1, a.graph_samples + 1):
                seed = stable_graph_seed(a.seed, n, density, sample)
                rows, columns, weights, dangling = make_normalized_coo(n, density, seed)
                # Reference temporaries are released before all formats are retained.
                ref, ref_iterations, ref_residual, ref_ok = reference_vector(n, rows, columns, weights, dangling, a)
                if not ref_ok:
                    print(f"Reference NOT converged: seed={seed}; accuracy fields will be blank")
                formats = build_formats(n, rows, columns, weights, a.build_repeats, build_rng)
                cases = []
                if a.experiment in ("main", "both"):
                    cases += [("main", "fixed", "l1", a.tolerance, a.fixed_iterations, False),
                              ("main", "converged", "l1", a.tolerance, a.max_iterations, True)]
                if a.experiment in ("norm", "both"):
                    cases += [("norm", "converged", norm, tol, a.max_iterations, True) for norm in a.norms for tol in a.tolerances]
                # Randomize norm/tolerance case order as well as format run order.
                for case_index in order_rng.permutation(len(cases)):
                    experiment, mode, norm, tol, limit, stopping = cases[case_index]
                    results = benchmark_calls(make_calls(formats, dangling, a.damping, tol, limit, stopping, NORMS[norm]), a.repeats, order_rng)
                    for name, result in results.items():
                        fmt = formats[name]
                        row = dict(vertices=n, density=density, sparsity=1-density, stored_edges=int(rows.size),
                                   graph_model="directed_uniform_random", graph_sample=sample, graph_seed=seed,
                                   self_loops=int((rows == columns).sum()), dangling_nodes=int(dangling.sum()), estimated_peak_mib=estimated,
                                   experiment=experiment, format=name, mode=mode, norm=norm if stopping else "none", tolerance=tol if stopping else "",
                                   damping=a.damping, iterations=result.iterations, seconds=result.seconds,
                                   timing_q1_seconds=result.q1_seconds, timing_q3_seconds=result.q3_seconds,
                                   timing_min_seconds=result.min_seconds, timing_max_seconds=result.max_seconds,
                                   ms_per_iteration=1000*result.seconds/result.iterations,
                                   conversion_seconds=fmt.conversion_seconds, conversion_q1_seconds=fmt.conversion_q1_seconds,
                                   conversion_q3_seconds=fmt.conversion_q3_seconds, conversion_min_seconds=fmt.conversion_min_seconds,
                                   conversion_max_seconds=fmt.conversion_max_seconds, memory_bytes=fmt.memory_bytes, memory_mib=memory_mib(fmt.memory_bytes),
                                   convergence_reached=result.converged if stopping else "", final_residual=result.final_residual if stopping else "",
                                   format_max_error=float(np.abs(result.rank-results["Dense"].rank).max()),
                                   reference_method="scipy_spmv", reference_norm="l1", reference_tolerance=a.reference_tolerance,
                                   reference_max_iterations=a.reference_max_iterations, reference_iterations=ref_iterations,
                                   reference_residual=ref_residual, reference_converged=ref_ok,
                                   top_k_requested=a.top_k)
                        row.update(accuracy_metrics(result.rank, ref, ref_ok and np.isfinite(ref).all(), a.top_k))
                        datasets[experiment].append(row)
                        if a.verbose_output:
                            print(f"{experiment} {mode} {norm} tol={tol:g} {name}: iter={result.iterations}, ms={1000*result.seconds:.4f}, residual={row['final_residual']}, L1 error={row['reference_error_l1']}")
                    del results
                del formats, rows, columns, weights, dangling, ref
                gc.collect()
    for experiment, rows in datasets.items():
        if not rows:
            continue
        summary = summarize(rows)
        write_csv(run_dir / f"{experiment}_details.csv", rows)
        write_csv(run_dir / f"{experiment}_summary.csv", summary)
        print(f"\n{experiment}: medians across graph samples; times exclude reference and compilation")
        if experiment == "main":
            for mode in ("fixed", "converged"):
                table = []
                for r in summary:
                    if r["mode"] != mode:
                        continue
                    metric = "ms_per_iteration" if mode == "fixed" else "seconds"
                    scale = 1 if mode == "fixed" else 1000
                    cells = [str(r["vertices"]), f"{r['density']:.2%}"]
                    if mode == "converged":
                        cells.append("/".join(f"{r[f'{name}_iterations_median']:g}" for name in ("Dense", "CSR", "CSC")))
                    cells += [f"{r[f'{name}_{metric}_median']*scale:.4f}" for name in ("Dense", "CSR", "CSC")]
                    if mode == "converged":
                        cells.append(str(all(r[f"{name}_converged_all"] for name in ("Dense", "CSR", "CSC"))))
                    table.append(cells + [r["fastest_format"]])
                print(f"\n{mode}")
                headers = ["N", "Density"]
                if mode == "converged":
                    headers.append("Iter D/R/C")
                unit = "ms/iter" if mode == "fixed" else "ms"
                headers += [f"{name} {unit}" for name in ("Dense", "CSR", "CSC")]
                if mode == "converged":
                    headers.append("All converged")
                print_dynamic_table(headers + ["Winner"], table)
        else:
            print_norm_summary(summary)
    print(f"\nSaved run: {run_dir.resolve()}")


if __name__ == "__main__":
    main()
