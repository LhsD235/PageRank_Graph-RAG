"""Offline regression tests; real-model handoff verification is a separate command."""
import unittest
from unittest.mock import patch
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from study_backend import token_windows, combine_windows, document_rows
from study_graph_ppr import DocumentEntityPPR, PPRBackendAdapter
from integration.run import validate_results, main


class BackendTests(unittest.TestCase):
    def test_long_input_preserves_every_content_token_without_overlap(self):
        ids = list(range(600))
        windows = token_windows(ids)
        self.assertEqual([len(w) for w in windows], [254, 254, 92])
        self.assertEqual(sum(windows, []), ids)

    def test_content_weighting_then_l2(self):
        actual = combine_windows([[1., 0.], [0., 1.]], [254, 46])
        expected = np.array([254., 46.])
        np.testing.assert_allclose(actual, expected / np.linalg.norm(expected))
        self.assertAlmostEqual(np.linalg.norm(actual), 1.)

    def test_id_preservation_pilot_conversion_and_gold_removal(self):
        actual = document_rows([{'id': 'original', 'paragraphs': [{'text': 'one'}, {'text': 'two'}],
                                 'gold_doc_ids': ['secret'], 'evidence': ['secret']}])
        self.assertEqual(actual, [{'doc_id': 'original', 'text': 'one\ntwo'}])
        for rows in ([{'id': 'A', 'doc_id': 'B', 'text': 'x'}],
                     [{'id': 'A', 'text': 'x'}] * 2, [{'text': 'x'}],
                     [{'id': '', 'text': 'x'}], [{'id': 'A'}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                document_rows(rows)

    def test_duplicate_and_unknown_rankings_fail(self):
        for rows in ([{'doc_id': 'A', 'score': 1.}] * 2,
                     [{'doc_id': 'missing', 'score': 1.}]):
            with self.assertRaises(ValueError):
                validate_results(rows, {'A': {}}, 10)

    def test_vector_query_is_recomputed_independently(self):
        class Vector:
            def embed_query(self, question):
                return [1.]
            def vector_search_embedding(self, embedding, candidate_count):
                return [{'doc_id': 'A', 'score': 1.}]
        vector = Vector()
        backend = PPRBackendAdapter(vector, DocumentEntityPPR([{'id': 'A', 'text': 'a'}], lambda _: []))
        with patch.object(vector, 'embed_query', wraps=vector.embed_query) as encode:
            backend.embed_query('same question')
            backend.embed_query('same question')
            self.assertEqual(encode.call_count, 2)

    def test_runner_does_not_forward_gold_document_fields(self):
        observed = []
        class Backend:
            def vector_search(self, question, candidate_count):
                return [{'doc_id': 'A', 'score': 1.}]
            def ppr_search(self, seeds, k):
                return {'results': [{'doc_id': 'A', 'score': 1.}],
                        'converged': True, 'iterations': 1}
        def factory(documents):
            observed.extend(documents)
            return Backend()
        module = SimpleNamespace(create_backend=factory, __file__=__file__)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            docs = directory / 'docs.jsonl'
            queries = directory / 'queries.jsonl'
            docs.write_text(json.dumps({'doc_id': 'A', 'text': 'source', 'answer': 'secret',
                                        'evidence': ['secret'], 'gold_doc_ids': ['secret']}), encoding='utf-8')
            queries.write_text(json.dumps({'query_id': 'q', 'question': 'text', 'gold_doc_ids': ['A']}), encoding='utf-8')
            with patch('integration.run.importlib.import_module', return_value=module):
                main(['--documents', str(docs), '--questions', str(queries), '--backend', 'fake',
                      '--k', '1', '--ks', '1', '--candidate-count', '1', '--warmup', '0',
                      '--repeats', '1', '--retrieval-only', '--output', str(directory / 'results')])
        self.assertEqual(observed, [{'doc_id': 'A', 'text': 'source'}])


if __name__ == '__main__':
    unittest.main()
