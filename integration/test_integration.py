import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from integration.evaluate import recall_at_k, summarize_common_success
from integration.run import answer, main, retrieve, validate_inputs, validate_results


class EvaluationTests(unittest.TestCase):
    def test_recall(self):
        for got, expected in [(['C', 'D'], 0), (['A', 'C'], .5), (['A', 'B'], 1), (['A', 'A', 'B'], 1), ([], 0)]:
            self.assertEqual(recall_at_k(got, ['A', 'A', 'B'], 2), expected)
        self.assertIsNone(recall_at_k(['A'], [], 2))
        for k in [0, -1, 1.5, True]:
            with self.assertRaises(ValueError):
                recall_at_k([], [], k)

    def test_pairing_requires_every_repeat(self):
        rows = [dict(query_id=q, method=m, repeat_index=i, status='ok', recall_at_k=score, retrieval_total_ms=10)
                for q in ['complete', 'missing', 'failed'] for m, score in [('vector', .5), ('ppr', 1)] for i in range(2)]
        rows = [r for r in rows if not (r['query_id'] == 'missing' and r['method'] == 'ppr' and r['repeat_index'] == 1)]
        next(r for r in rows if r['query_id'] == 'failed' and r['method'] == 'vector')['status'] = 'error'
        summary, valid = summarize_common_success(rows, ['complete', 'missing', 'failed'], {q: ['A'] for q in ['complete', 'missing', 'failed']}, 2)
        self.assertEqual(valid, ['complete'])
        self.assertEqual([s['mean_recall'] for s in summary], [.5, 1])
        self.assertEqual([s['failed_attempts'] for s in summary], [1, 1])

    def test_invalid_inputs_and_results(self):
        docs = [{'doc_id': 'A', 'text': 'text'}]
        for questions in [[{'query_id': 'q', 'question': 'x', 'gold_doc_ids': ['missing']}],
                          [{'query_id': 'q', 'question': 'x', 'gold_doc_ids': []}]*2]:
            with self.assertRaises(ValueError):
                validate_inputs(docs, questions)
        for item in [{'doc_id': 'missing', 'score': 1}, {'doc_id': 'A', 'score': math.nan}, {'doc_id': 'A', 'score': True}]:
            with self.assertRaises(ValueError):
                validate_results([item], {'A': docs[0]}, 1)

    def test_nonconvergence_and_answer_failure(self):
        class Backend:
            def vector_search(self, question, count):
                return [{'doc_id': 'A', 'score': 1}]
            def ppr_search(self, candidates, k):
                return {'results': candidates, 'converged': False, 'iterations': 3}
            def generate_answer(self, question, context, prompt):
                raise RuntimeError('secret')
        q = {'query_id': 'q', 'question': 'x', 'gold_doc_ids': ['A']}
        docs = {'A': {'text': 'hello'}}
        v, p = retrieve(Backend(), q, docs, 1, 1, 0)
        self.assertEqual(v['recall_at_k'], 1)
        self.assertEqual(p['status'], 'ppr_not_converged')
        self.assertEqual(p['retrieved_doc_ids'], ['A'])
        a = answer(Backend(), q, v, docs, 10)
        self.assertEqual(a['status'], 'error')
        self.assertEqual(a['error'], 'RuntimeError')
        self.assertNotIn('secret', str(a))

    def test_citation_validation_and_budget(self):
        class Backend:
            def generate_answer(self, question, context, prompt):
                return {'answer': 'wrong [B]', 'citations': ['B']}
        q = {'question': 'x'}
        row = {'query_id': 'q', 'method': 'vector', 'repeat_index': 0, 'status': 'ok', 'retrieved_doc_ids': ['A']}
        result = answer(Backend(), q, row, {'A': {'text': 'abcdefgh'}}, 7)
        self.assertEqual(result['status'], 'invalid_citation')
        self.assertEqual(result['context'], [{'doc_id': 'A', 'text': 'abc'}])

    def test_failures_are_persisted_end_to_end(self):
        class Backend:
            def vector_search(self, question, count):
                return [{'doc_id': '문서A', 'score': 1.0}]
            def ppr_search(self, candidates, k):
                return {'results': candidates, 'converged': False, 'iterations': 5}
            def generate_answer(self, question, context, prompt):
                raise RuntimeError('private')
        class Module:
            @staticmethod
            def create_backend(documents):
                return Backend()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            documents, questions = root / 'docs.jsonl', root / 'questions.jsonl'
            documents.write_text(json.dumps({'doc_id': '문서A', 'text': '본문'}, ensure_ascii=False) + '\n', encoding='utf-8')
            questions.write_text(json.dumps({'query_id': '질문1', 'question': '질문?', 'gold_doc_ids': ['문서A']}, ensure_ascii=False) + '\n', encoding='utf-8')
            with patch('integration.run.importlib.import_module', return_value=Module()):
                run = main(['--documents', str(documents), '--questions', str(questions), '--backend', 'custom', '--k', '1', '--ks', '1', '--candidate-count', '1', '--warmup', '0', '--repeats', '1', '--output', tmp])
            rows = [json.loads(x) for x in (run / 'per_query.jsonl').read_text(encoding='utf-8').splitlines()]
            answers = [json.loads(x) for x in (run / 'answers.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual({x['method']: x['status'] for x in rows}, {'vector': 'ok', 'ppr': 'ppr_not_converged'})
            self.assertEqual({x['method']: x['status'] for x in answers}, {'vector': 'error', 'ppr': 'retrieval_failed'})
            self.assertNotIn('private', (run / 'answers.jsonl').read_text(encoding='utf-8'))
            self.assertTrue((run / 'failed_times.jsonl').read_text(encoding='utf-8'))

    def test_generation_does_not_repeat_with_search_measurements(self):
        from integration.demo import DemoBackend
        for repeats in (1, 5):
            backend = DemoBackend()
            with tempfile.TemporaryDirectory() as tmp, patch(
                    'integration.demo.create_backend', return_value=backend), patch.object(
                    backend, 'generate_answer', wraps=backend.generate_answer) as generate:
                run = main(['--demo', '--repeats', str(repeats), '--output', tmp])
                self.assertEqual(generate.call_count, 4)
                rows = [json.loads(x) for x in (run / 'per_query.jsonl').read_text(encoding='utf-8').splitlines()]
                self.assertEqual(len(rows), 4 * repeats)

    def test_demo_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = main(['--demo', '--warmup', '0', '--repeats', '2', '--output', tmp])
            rows = [json.loads(x) for x in (run / 'per_query.jsonl').read_text(encoding='utf-8').splitlines()]
            answers = [json.loads(x) for x in (run / 'answers.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(len(rows), 8)
            self.assertEqual(len(answers), 4)
            self.assertTrue(all(x['repeat_index'] == 0 for x in answers))
            self.assertTrue(all(x['status'] == 'ok' for x in rows + answers))
            self.assertTrue(json.loads((run / 'config.json').read_text(encoding='utf-8'))['demo_is_synthetic'])
            self.assertIn('mean_precision', (run / 'summary.csv').read_text(encoding='utf-8'))
            self.assertIn('diagnostic_common_success_only', (run / 'diagnostic_common_success.csv').read_text(encoding='utf-8'))
            self.assertTrue((run / 'cases.md').exists())
            second = main(['--demo', '--warmup', '0', '--repeats', '1', '--output', tmp])
            self.assertNotEqual(run, second)

if __name__ == '__main__':
    unittest.main()
