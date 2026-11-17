import unittest

import numpy as np

from graph_ppr import build_graph, personalized_pagerank


class GraphPPRTests(unittest.TestCase):
    def test_direction_duplicates_and_dangling_mass(self):
        edge = {"source": "A", "target": "B"}
        graph = build_graph({"A": 0, "B": 1, "C": 2}, [edge, edge])
        matrix, dangling = graph
        self.assertEqual(matrix.nnz, 1)
        self.assertEqual(matrix[1, 0], 1)
        np.testing.assert_array_equal(dangling, [False, True, True])
        rank = personalized_pagerank(graph, [1, 0, 0], 1)
        np.testing.assert_allclose(rank, [1 / 1.85, .85 / 1.85, 0], atol=1e-9)
        self.assertAlmostEqual(rank.sum(), 1)

    def test_no_links_and_no_scores(self):
        graph = build_graph({"A": 0, "B": 1}, [])
        np.testing.assert_allclose(personalized_pagerank(graph, [3, 1], 2), [.75, .25])
        np.testing.assert_array_equal(personalized_pagerank(graph, [0, 0], 1), [0, 0])
        np.testing.assert_array_equal(personalized_pagerank(graph, [1, 1], 1), [1, 0])

    def test_invalid_inputs_are_rejected(self):
        graph = build_graph({"A": 0, "B": 1}, [])
        for scores in ([1], [[1, 0]], [np.nan, 0], [np.inf, 0], [-1, 2]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                personalized_pagerank(graph, scores, 1)
        for kwargs in ({"seed_count": 0}, {"seed_count": True}, {"seed_count": 1.5},
                       {"damping": 1}, {"damping": -1}, {"damping": np.nan},
                       {"tolerance": 0}, {"tolerance": np.nan}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                personalized_pagerank(graph, [1, 0], **({"seed_count": 1} | kwargs))

    def test_unknown_edge_is_rejected(self):
        with self.assertRaises(KeyError):
            build_graph({"A": 0}, [{"source": "A", "target": "missing"}])

    def test_nonconvergence_is_reported(self):
        graph = build_graph({"A": 0, "B": 1}, [
            {"source": "A", "target": "B"}, {"source": "B", "target": "A"}])
        with self.assertRaises(RuntimeError):
            personalized_pagerank(graph, [1, 0], 1, damping=.999999, tolerance=1e-15)


if __name__ == "__main__":
    unittest.main()
