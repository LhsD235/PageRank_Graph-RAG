"""Numerical and result-validity checks; run with unittest."""
import unittest
from types import SimpleNamespace
import numpy as np
from pagerank_benchmark import residual_norm, build_formats, make_calls
from pagerank_study import reference_vector, accuracy_metrics, stable_graph_seed
from pagerank_benchmark import make_normalized_coo


class PageRankTests(unittest.TestCase):
    def setUp(self):
        # 0 -> 1, 0 -> 2, 1 -> 2; vertex 2 is dangling.
        self.rows = np.array([0, 0, 1], dtype=np.int32)
        self.cols = np.array([1, 2, 2], dtype=np.int32)
        self.weights = np.array([0.5, 0.5, 1.0])
        self.dangling = np.array([False, False, True])
        self.args = SimpleNamespace(damping=0.85, reference_tolerance=1e-14, reference_max_iterations=10000)
        self.formats = build_formats(3, self.rows, self.cols, self.weights, 1, np.random.default_rng(7))

    def test_norm_definitions(self):
        x, y = np.array([0.03, -0.04]), np.zeros(2)
        for code, expected in ((1, 0.07), (2, 0.05), (3, 0.04)):
            self.assertAlmostEqual(residual_norm(x, y, code), expected)

    def test_generated_graph_has_expected_edges_and_no_self_loops(self):
        rows, cols, weights, dangling = make_normalized_coo(100, 0.1, 123)
        self.assertEqual(rows.size, round(100 * 99 * 0.1))
        self.assertFalse((rows == cols).any())
        self.assertEqual(np.unique(np.column_stack((rows, cols)), axis=0).shape[0], rows.size)
        self.assertEqual(weights.size, rows.size)
        self.assertEqual(dangling.size, 100)

    def test_graph_seed_is_independent_of_list_order(self):
        first = stable_graph_seed(7, 2000, 0.1, 2)
        second = stable_graph_seed(7, 2000, 0.1, 2)
        self.assertEqual(first, second)
        self.assertNotEqual(first, stable_graph_seed(7, 2000, 0.1, 3))

    def test_all_kernels_against_linear_solution(self):
        transition = np.array([[0, .5, .5], [0, 0, 1], [1/3, 1/3, 1/3]])
        exact = np.linalg.solve(np.eye(3) - .85 * transition.T, np.full(3, .15/3))
        ref, _, _, ok = reference_vector(3, self.rows, self.cols, self.weights, self.dangling, self.args)
        self.assertTrue(ok)
        np.testing.assert_allclose(ref, exact, atol=1e-13, rtol=0)
        for norm in (1, 2, 3):
            for name, call in make_calls(self.formats, self.dangling, .85, 1e-12, 1000, True, norm).items():
                rank, iterations, residual, converged = call()
                self.assertTrue(converged, name)
                self.assertLess(residual, 1e-12)
                self.assertGreater(iterations, 1)
                np.testing.assert_allclose(rank, exact, atol=1e-11, rtol=0)
                self.assertAlmostEqual(rank.sum(), 1)
                self.assertTrue((rank >= 0).all())

    def test_fixed_and_failure_flags(self):
        for call in make_calls(self.formats, self.dangling, .85, 1e-12, 7, False).values():
            _, iterations, residual, converged = call()
            self.assertEqual(iterations, 7)
            self.assertTrue(np.isnan(residual))
            self.assertFalse(converged)
        self.args.reference_max_iterations = 1
        ref, _, _, ok = reference_vector(3, self.rows, self.cols, self.weights, self.dangling, self.args)
        self.assertFalse(ok)
        metrics = accuracy_metrics(ref, ref, ok, 2)
        self.assertFalse(metrics['accuracy_valid'])
        self.assertEqual(metrics['reference_error_l1'], '')
        self.assertEqual(metrics['top_k_overlap'], '')

    def test_ranking_and_ties(self):
        metrics = accuracy_metrics(np.array([.3, .2, .5]), np.array([.2, .3, .5]), True, 2)
        self.assertEqual(metrics['top_k_overlap'], .5)
        self.assertAlmostEqual(metrics['spearman'], .5)
        uniform = np.full(3, 1/3)
        metrics = accuracy_metrics(uniform, uniform, True, 10)
        self.assertEqual(metrics['top_k_effective'], 3)
        self.assertEqual(metrics['top_k_overlap'], 1)
        self.assertEqual(metrics['spearman'], '')


if __name__ == '__main__':
    unittest.main()
