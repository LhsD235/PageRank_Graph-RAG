"""Regression tests for the research protocol (no model or network needed)."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from integration.evaluate import summarize, summarize_queries, time_statistics
from integration.run import load_study, main, retrieve


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


class StudyTests(unittest.TestCase):
    def test_failures_and_completely_missing_questions_cannot_inflate_quality(self):
        rows = [dict(query_id='ok', method=m, repeat_index=i, status='ok',
                     retrieved_doc_ids=['A', 'B'], seed_doc_ids=['A'],
                     recall_at_k=1., retrieval_total_ms=10 + i)
                for m in ('vector', 'ppr') for i in range(3)]
        # A failed attempt contains perfect-looking results: it MUST still score zero.
        rows += [dict(rows[0], query_id='failed', method=m, repeat_index=0,
                      status='error', retrieval_total_ms=999) for m in ('vector', 'ppr')]
        gold = {q: ['A', 'B'] for q in ('ok', 'failed', 'missing')}
        summary, valid = summarize(rows, list(gold), gold, 3,
                                   {'ok': 'bridge', 'failed': 'comparison', 'missing': 'bridge'})
        self.assertEqual(valid, ['ok'])
        for s in [s for s in summary if s['question_type'] == 'all' and s['k'] == 2]:
            self.assertEqual(s['total_queries'], 3)
            self.assertAlmostEqual(s['mean_recall'], 1 / 3)
            self.assertAlmostEqual(s['mean_precision'], 1 / 3)
            self.assertAlmostEqual(s['all_evidence_rate'], 1 / 3)
            self.assertAlmostEqual(s['mean_seed_recall'], 1 / 6)
            self.assertEqual(s['failed_attempts'], 6)
            self.assertEqual(s['missing_attempts'], 5)
            self.assertEqual(s['query_median_mean_ms'], 11)
            self.assertEqual(s['failed_attempt_mean_ms'], 999)
        comparison = [s for s in summary if s['question_type'] == 'comparison']
        self.assertTrue(all(s['mean_recall'] == 0 for s in comparison))

    def test_partial_failure_counts_zero_per_attempt_and_timings_remain_separate(self):
        rows = [dict(query_id='q', method='ppr', repeat_index=i, status=status,
                     retrieved_doc_ids=['A'], seed_doc_ids=['A'], recall_at_k=1., retrieval_total_ms=t)
                for i, (status, t) in enumerate([('ok', 10), ('error', 999), ('ok', 30)])]
        result = summarize_queries(rows, ['q'], {'q': ['A']}, 3)
        ppr = next(r for r in result if r['method'] == 'ppr')
        self.assertEqual(ppr['query_median_ms'], 20)
        self.assertEqual(ppr['metrics_at_k']['1']['recall'], 2 / 3)
        self.assertEqual(ppr['failed_times_ms'], [999])
        vector = next(r for r in result if r['method'] == 'vector')
        self.assertIsNone(vector['query_median_ms'])
        self.assertEqual(vector['metrics_at_k']['1']['recall'], 0)

    def test_time_distribution_uses_linear_interpolation(self):
        stats = time_statistics([10, 20, 30, 40])
        self.assertEqual(stats, dict(count=4, mean_ms=25, median_ms=25, iqr_ms=15, p95_ms=38.5))
        self.assertIsNone(time_statistics([])['p95_ms'])
        self.assertEqual(time_statistics([3])['iqr_ms'], 0)

    def test_independent_search_top_ten_prefixes_uniform_seeds_and_full_timer(self):
        clock = [0.]
        events = []

        class Backend:
            def embed_query(self, question):
                events.append('embed')
                clock[0] += .002
                return question

            def vector_search_embedding(self, embedding, count):
                events.append(('search', count))
                clock[0] += .003
                return [dict(doc_id=str(i), score=10-i) for i in range(10)]

            def ppr_search(self, seeds, k):
                events.append(('ppr', k))
                self_seeds.extend(seeds)
                clock[0] += .005
                return dict(results=[dict(doc_id=str(i), score=10-i) for i in range(10)],
                            converged=True, iterations=4)

        self_seeds = []
        docs = {str(i): {} for i in range(10)}
        question = dict(query_id='q', question='text', gold_doc_ids=['0', '2'], type='bridge')
        with patch('integration.run.time.perf_counter', side_effect=lambda: clock[0]):
            ppr, vector = retrieve(Backend(), question, docs, 10, 10, 0, order=('ppr', 'vector'))
        self.assertEqual(events, ['embed', ('search', 10), ('ppr', 10), 'embed', ('search', 10)])
        self.assertEqual(self_seeds, [dict(doc_id=str(i), score=.2) for i in range(5)])
        self.assertAlmostEqual(ppr['retrieval_total_ms'], 10)
        self.assertAlmostEqual(vector['retrieval_total_ms'], 5)
        self.assertAlmostEqual(ppr['query_embedding_ms'], 2)
        self.assertAlmostEqual(ppr['vector_search_ms'], 3)
        self.assertAlmostEqual(ppr['ppr_ms'], 5)
        self.assertIsNotNone(ppr['seed_selection_ms'])
        self.assertIsNotNone(ppr['document_sort_ms'])
        self.assertEqual(ppr['question_type'], 'bridge')
        self.assertEqual(ppr['seed_recall'], 1)
        self.assertEqual(ppr['metrics_at_k']['1'], dict(recall=.5, precision=1., all_evidence_rate=0.))
        self.assertEqual(ppr['metrics_at_k']['2']['recall'], .5)
        self.assertEqual(ppr['metrics_at_k']['5']['recall'], 1)
        self.assertEqual(ppr['metrics_at_k']['10']['precision'], .2)

    def test_order_is_reproducible_and_default_counts_follow_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = main(['--demo', '--retrieval-only', '--output', tmp])
            second = main(['--demo', '--retrieval-only', '--output', tmp])
            rows = read_rows(first / 'per_query.jsonl')
            self.assertEqual(len(read_rows(first / 'warmup.jsonl')), 10)
            self.assertEqual(len(rows), 12)
            order = lambda run: [(r['query_id'], r['repeat_index'], r['method']) for r in read_rows(run / 'per_query.jsonl')]
            self.assertEqual(order(first), order(second))
            self.assertEqual({rows[i]['method'] for i in range(0, len(rows), 2)}, {'vector', 'ppr'})
            self.assertTrue(all(set(r['metrics_at_k']) == {'1', '2', '5', '10'} for r in rows))
            self.assertEqual((first / 'answers.jsonl').read_text(encoding='utf-8'), '')

    def test_duplicate_measurement_is_rejected(self):
        row = dict(query_id='q', method='vector', repeat_index=0, status='error')
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            summarize([row, row], ['q'], {'q': ['A']}, 1)

    def test_final_freeze_precedes_measurement_and_changes_are_rejected(self):
        # A tiny deterministic test double checks the 240-question orchestration,
        # not model quality. Its artifacts and all outputs live in a temp directory.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def write(name, rows):
                (root / name).write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
            write('documents.jsonl', [dict(id='A', text='A')])
            for split, count in [('dev', 5), ('final', 240)]:
                write(f'{split}_queries.jsonl', [dict(id=f'{split}{i}', question='q', type='bridge') for i in range(count)])
                write(f'{split}_gold.jsonl', [dict(id=f'{split}{i}', evidence=[dict(document_id='A')]) for i in range(count)])
            (root / 'audit.json').write_text('{}', encoding='utf-8')
            artifact = root / 'index.bin'
            artifact.write_bytes(b'test fixture only')
            calls = []
            class Backend:
                def embed_query(self, question):
                    calls.append('embed')
                    return question
                def vector_search_embedding(self, embedding, count):
                    return [dict(doc_id='A', score=1)]
                def ppr_search(self, seeds, k):
                    return dict(results=seeds, converged=True, iterations=1)
                def experiment_metadata(self):
                    return dict(synthetic=False, models=[dict(name='unit-test-fixture', revision='v1')],
                                settings=dict(graph='test fixture'),
                                artifacts={str(artifact): hashlib.sha256(artifact.read_bytes()).hexdigest()})
            module = SimpleNamespace(__file__=__file__, create_backend=lambda docs: Backend())
            manifest = root / 'frozen.json'
            args = ['--dataset', str(root), '--split', 'final', '--backend', 'fixture', '--retrieval-only', '--output', str(root / 'out')]
            with patch('integration.run.importlib.import_module', return_value=module):
                main(args + ['--freeze-only', str(manifest)])
                self.assertEqual(calls, [])
                run = main(args + ['--manifest', str(manifest)])
                self.assertEqual(len(read_rows(run / 'per_query.jsonl')), 240 * 3 * 2)
                self.assertEqual(len(read_rows(run / 'warmup.jsonl')), 5 * 2)
                with (run / 'summary.csv').open(encoding='utf-8', newline='') as f:
                    self.assertTrue(all(int(r['total_queries']) == 240 for r in csv.DictReader(f)))
                before = len(calls)
                for option in (['--random-seed', '43'], ['--repeats', '4']):
                    with self.assertRaises(ValueError):
                        main(args + ['--manifest', str(manifest)] + option)
                    self.assertEqual(len(calls), before)
                artifact.write_bytes(b'changed test fixture')
                with self.assertRaisesRegex(ValueError, 'differs'):
                    main(args + ['--manifest', str(manifest)])
                self.assertEqual(len(calls), before)
                artifact.write_bytes(b'test fixture only')
                query_path = root / 'final_queries.jsonl'
                original = query_path.read_bytes()
                query_path.write_bytes(original + b'\n')
                with self.assertRaisesRegex(ValueError, 'differs'):
                    main(args + ['--manifest', str(manifest)])
                self.assertEqual(len(calls), before)
                query_path.write_bytes(original)
                # A mid-run change must be flagged even when artifact validation raises.
                frozen_metadata = Backend().experiment_metadata()
                original_search = Backend.ppr_search
                def mutate_then_search(instance, seeds, k):
                    artifact.write_bytes(b'changed during execution')
                    return original_search(instance, seeds, k)
                with patch.object(Backend, 'experiment_metadata', return_value=frozen_metadata), patch.object(
                        Backend, 'ppr_search', mutate_then_search):
                    with self.assertRaisesRegex(RuntimeError, 'INVALID_RUN'):
                        main(args + ['--manifest', str(manifest)])
                self.assertEqual(len(list((root / 'out').glob('*/INVALID_RUN.txt'))), 1)
                # Even a valid final backend cannot run without the prior manifest.
                with self.assertRaises(SystemExit):
                    main(args)

    def test_real_prepared_data_can_be_loaded_without_exposing_gold_to_backend(self):
        dataset = Path(__file__).resolve().parents[1] / 'data' / 'hotpotqa_study'
        documents, final = load_study(dataset, 'final')
        _, dev = load_study(dataset, 'dev')
        self.assertEqual(len(final), 240)
        self.assertEqual(len(dev), 60)
        self.assertTrue(all('gold_doc_ids' not in d and 'evidence' not in d for d in documents))
        self.assertFalse({q['query_id'] for q in final} & {q['query_id'] for q in dev})


if __name__ == '__main__':
    unittest.main()
