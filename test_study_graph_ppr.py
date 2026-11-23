import unittest

import numpy as np

from study_graph_ppr import DocumentEntityPPR, PPRBackendAdapter
from integration.run import retrieve_method


class StudyGraphTests(unittest.TestCase):
    def make_graph(self, **kwargs):
        docs = [{'doc_id': 'A', 'text': 'one'}, {'doc_id': 'B', 'text': 'two'},
                {'doc_id': 'C', 'text': 'empty'}]
        entities = {'one': ['Shared', ' SHARED '], 'two': ['shared'], 'empty': []}
        return DocumentEntityPPR(docs, lambda text: entities[text], **kwargs)

    def test_direct_solution_uniform_dangling_and_unseeded_document(self):
        graph = self.make_graph()
        result = graph.ppr_search([{'doc_id': 'C', 'score': 1.}], 3)
        # Independently build the transition matrix: A<->entity, B<->entity,
        # C is dangling and redistributes uniformly to all four nodes.
        transition = np.array([[0, 0, .25, .5], [0, 0, .25, .5],
                               [0, 0, .25, 0], [1, 1, .25, 0]])
        expected = np.linalg.solve(np.eye(4) - .85 * transition,
                                   .15 * np.array([0., 0., 1., 0.]))
        scores = {row['doc_id']: row['score'] for row in result['results']}
        np.testing.assert_allclose([scores[x] for x in 'ABC'], expected[:3], atol=1e-9)
        self.assertAlmostEqual(result['rank_mass'], 1.)
        self.assertEqual(len(graph.entity_index), 1)
        self.assertEqual(graph.incoming.nnz, 4)
        self.assertGreater(scores['A'], 0)
        self.assertEqual([x['doc_id'] for x in result['results']], ['A', 'B', 'C'])

    def test_validation_and_failure(self):
        graph = self.make_graph()
        for seeds in ([], [{'doc_id': 'missing', 'score': 1.}],
                      [{'doc_id': 'A', 'score': .7}, {'doc_id': 'B', 'score': .3}],
                      [{'doc_id': 'A', 'score': .5}, {'doc_id': 'A', 'score': .5}]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                graph.ppr_search(seeds, 10)
        with self.assertRaises(ValueError):
            DocumentEntityPPR([{'id': 'A', 'text': ''}] * 2, lambda _: [])
        with self.assertRaises(RuntimeError):
            self.make_graph(max_iterations=1).ppr_search([{'doc_id': 'A', 'score': 1.}], 3)

    def test_integration_contract_without_gold_in_search(self):
        # Synthetic vector component tests the interface, not model quality.
        class Vector:
            def embed_query(self, question):
                self.question = question
                return [1.]

            def vector_search_embedding(self, embedding, count):
                return [{'doc_id': 'A', 'score': .9}, {'doc_id': 'B', 'score': .4}][:count]

        vector = Vector()
        backend = PPRBackendAdapter(vector, self.make_graph())
        query = {'query_id': 'q', 'question': 'example', 'gold_doc_ids': ['B']}
        row = retrieve_method(backend, query, {x: {} for x in 'ABC'}, 'ppr', 10, 10, 0)
        self.assertEqual(row['status'], 'ok')
        self.assertEqual(vector.question, 'example')
        self.assertEqual(row['seed_doc_ids'], ['A', 'B'])
        self.assertEqual(len(row['retrieved_doc_ids']), 3)
        self.assertGreater(row['iterations'], 0)


if __name__ == '__main__':
    unittest.main()
