"""Windows memory diagnostics in an unchanged PR9 environment (stdlib monitor).

Run with the frozen environment's Python. No packages are installed and no
original result is overwritten. Each method/repetition runs in a fresh process.
"""
import argparse
import ctypes
from ctypes import wintypes
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import threading
import time


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class Counters(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
         'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
         'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]


def memory():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    value = Counters()
    value.cb = ctypes.sizeof(value)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(value), value.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {'rss_bytes': int(value.WorkingSetSize),
            'os_lifetime_peak_rss_bytes': int(value.PeakWorkingSetSize)}


class Monitor:
    def __init__(self, interval=.01):
        self.interval = interval
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.phase = None
        self.trace = []
        self.phases = {}
        self.started = time.perf_counter()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def sample(self):
        with self.lock:
            current = memory()
            self.trace.append({'elapsed_s': time.perf_counter() - self.started,
                               'phase': self.phase, **current})
            return current

    def loop(self):
        while not self.stop_event.wait(self.interval):
            self.sample()

    def begin(self, phase):
        with self.lock:
            self.phase = phase
        self.phases[phase] = {'start': self.sample(), 'start_s': time.perf_counter()}

    def end(self):
        value = self.sample()
        entry = self.phases[self.phase]
        entry['end'] = value
        entry['seconds'] = time.perf_counter() - entry.pop('start_s')
        samples = [r for r in self.trace if r['phase'] == self.phase]
        entry['sampled_peak_rss_bytes'] = max(r['rss_bytes'] for r in samples)
        entry['samples'] = len(samples)
        entry['largest_observed_sample_gap_s'] = max(
            (b['elapsed_s'] - a['elapsed_s'] for a, b in zip(samples, samples[1:])), default=0)
        with self.lock:
            self.phase = None


def verify_environment(root, manifest):
    frozen = json.loads(manifest.read_text(encoding='utf-8'))
    packages = sorted(({'name': d.metadata['Name'], 'version': d.version}
                       for d in importlib.metadata.distributions()), key=lambda d: (d['name'], d['version']))
    checks = {'python': sys.version == frozen['python'], 'platform': platform.platform() == frozen['platform'],
              'packages': packages == frozen['packages']}
    mismatches = []
    for section, paths in [('data', frozen['inputs_sha256']),
                           ('artifacts', frozen['backend']['artifacts']),
                           ('sources', {str(root / n): h for n, h in frozen['source_sha256'].items()})]:
        wrong = [name for name, expected in paths.items() if not Path(name).is_file() or sha(name) != expected]
        checks[section] = not wrong
        mismatches.extend({'section': section, 'path': n} for n in wrong)
    return {'matches': all(checks.values()), 'checks': checks, 'mismatches': mismatches,
            'package_count': len(packages), 'python': sys.version, 'platform': platform.platform(),
            'cpu': platform.processor(), 'logical_cpus': os.cpu_count(),
            'manifest_sha256': sha(manifest), 'frozen': frozen}


def worker(args):
    monitor = Monitor()
    monitor.thread.start()
    monitor.begin('imports_and_backend_setup')
    sys.path.insert(0, str(args.root.resolve()))
    from integration.run import load_study, retrieve_method
    from study_backend import create_backend
    documents, questions = load_study(args.root / 'data/hotpotqa_study', 'final')
    _, warmups = load_study(args.root / 'data/hotpotqa_study', 'dev')
    backend = create_backend(documents)
    monitor.end()
    graph = backend.graph.incoming
    csr = {name: {'nbytes': int(array.nbytes), 'size': int(array.size), 'dtype': str(array.dtype)}
           for name, array in [('data', graph.data), ('indices', graph.indices), ('indptr', graph.indptr)]}
    csr['total_bytes'] = sum(csr[name]['nbytes'] for name in ('data', 'indices', 'indptr'))
    csr.update(shape=list(graph.shape), nnz=int(graph.nnz),
               dangling_bytes=int(backend.graph.dangling.nbytes),
               document_vectors_bytes=int(backend.vectors.nbytes))
    expected = [json.loads(s) for s in (args.original / 'per_query.jsonl').read_text(encoding='utf-8').splitlines()]
    ranks = {(r['query_id'], r['method'], r['repeat_index']): r['retrieved_doc_ids'] for r in expected}
    docs = {r['doc_id']: r for r in documents}
    monitor.begin('warmup')
    for q in warmups[:5]:
        row = retrieve_method(backend, q, docs, args.method, 10, 10, -1)
        if row['status'] != 'ok':
            raise RuntimeError('warmup failed')
    monitor.end()
    measured = []
    monitor.begin('queries')
    for question in questions:
        for repeat in range(3):
            row = retrieve_method(backend, question, docs, args.method, 10, 10, repeat)
            if row['status'] != 'ok' or row['retrieved_doc_ids'] != ranks[question['query_id'], args.method, repeat]:
                raise RuntimeError('query failed or rankings differ from frozen final results')
            measured.append({'query_id': question['query_id'], 'repeat': repeat,
                             'rss_bytes': memory()['rss_bytes'], 'status': row['status']})
    monitor.end()
    final_memory = memory()
    monitor.stop_event.set()
    monitor.thread.join()
    report = {'method': args.method, 'cache_state': args.cache_state,
              'classification': 'new_memory_diagnostic_not_historical_final_run_measurement',
              'pid': os.getpid(), 'csr': csr, 'phases': monitor.phases,
              'os_lifetime_peak_rss_bytes_at_measurement_end': final_memory['os_lifetime_peak_rss_bytes'],
              'query_attempts': len(measured), 'failures': 0, 'frozen_rankings_match': True,
              'sampling_target_interval_s': monitor.interval, 'samples': len(monitor.trace)}
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    args.output.with_suffix('.samples.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in monitor.trace), encoding='utf-8')
    args.output.with_suffix('.queries.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in measured), encoding='utf-8')
    print(json.dumps({'output': str(args.output), 'method': args.method,
                      'cache': args.cache_state, 'attempts': len(measured),
                      'lifetime_peak': report['os_lifetime_peak_rss_bytes_at_measurement_end']}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='unchanged original PR9 source root')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--original', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--method', choices=['vector', 'ppr'])
    parser.add_argument('--cache-state', default='warm')
    parser.add_argument('--include-cold', action='store_true')
    args = parser.parse_args()
    if os.name != 'nt':
        raise RuntimeError('This monitor measures Windows working sets; do not relabel Linux/macOS values')
    if args.worker:
        return worker(args)
    args.manifest = args.manifest or args.root / 'results/study-freeze.json'
    args.original = args.original or args.root / 'results/20261123-163933-b7ca0b60'
    args.output.mkdir(parents=True, exist_ok=False)
    before = verify_environment(args.root, args.manifest)
    if not before['matches']:
        (args.output / 'environment-mismatch.json').write_text(json.dumps(before, indent=2), encoding='utf-8')
        raise RuntimeError('Frozen environment mismatch: do not present this as the original environment')
    original_hashes = {str(p): sha(p) for p in args.original.iterdir() if p.is_file()}
    original_hashes[str(args.manifest)] = sha(args.manifest)
    reports = []
    rng = random.Random(42)
    jobs = []
    for repeat in range(3):
        methods = ['vector', 'ppr']
        rng.shuffle(methods)
        jobs.extend((repeat, method, args.root, 'warm') for method in methods)
    if args.include_cold:
        cold = args.output / 'cold-runtime'
        cold.mkdir()
        for name in before['frozen']['source_sha256']:
            destination = cold / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.root / name, destination)
        for original in before['frozen']['inputs_sha256']:
            destination = cold / 'data/hotpotqa_study' / Path(original).name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, destination)
        shutil.copyfile(args.root / 'study-models.json', cold / 'study-models.json')
        # New directory: no document vector/entity cache, never remove original caches.
        jobs.append((0, 'ppr', cold, 'cold_rebuild'))
    for repeat, method, runtime, cache in jobs:
        destination = args.output / f'{cache}-{method}-{repeat}.json'
        command = [sys.executable, '-B', str(Path(__file__).resolve()), '--worker',
                   '--root', str(runtime.resolve()), '--original', str(args.original.resolve()),
                   '--output', str(destination.resolve()), '--method', method, '--cache-state', cache]
        print('Starting', cache, method, repeat, flush=True)
        with destination.with_suffix('.log').open('w', encoding='utf-8') as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        reports.append(json.loads(destination.read_text(encoding='utf-8')))
    after = verify_environment(args.root, args.manifest)
    assert after['matches'], 'original frozen environment changed during diagnostics'
    assert all(Path(name).is_file() and sha(name) == expected for name, expected in original_hashes.items()), 'original results changed'
    result = {'classification': 'new_memory_diagnostic_in_verified_PR9_environment',
              'historical_memory_was_not_recorded': True, 'measurement_date': '2026-11-28',
              'environment_before': before, 'environment_after': after,
              'original_results_unchanged': True, 'original_result_sha256': original_hashes,
              'reports': reports, 'execution_order': [f'{cache}-{method}-{repeat}' for repeat, method, _, cache in jobs],
              'limitations': ['Phase peaks are sampled working sets, not resettable OS high-water marks.',
                             'Windows PeakWorkingSetSize is the lifetime high-water mark up to measurement end.',
                             'Both vector/PPR use the same full backend, including the resident graph.',
                             'Sampling, result checking and allocator reuse affect measurements; no timing result is replaced.',
                             'Cold rebuild is one diagnostic process, not a statistical comparison.']}
    (args.output / 'memory-report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('PASS:', args.output / 'memory-report.json', flush=True)


if __name__ == '__main__':
    main()
