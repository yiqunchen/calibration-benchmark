"""Deterministic checks of the new formulas, boundaries, and repository reuse."""
import unittest
import numpy as np
from numpy.testing import assert_allclose
from run_experiment import (mle_estimate, ppi_estimate, wald_result,
                            configure_original, original)


class EstimatorChecks(unittest.TestCase):
    def setUp(self):
        self.C = np.array([[31, 4, 8], [5, 24, 3], [1, 7, 17]])
        self.V = np.array([220, 310, 170])

    def test_mle_is_global_likelihood_maximum(self):
        C, V = self.C, self.V
        col, m, N = C.sum(0), C.sum(), V.sum()
        B, pooled = C / col, (V + col) / (N + m)
        J = B * pooled
        # Log likelihood is concave in the joint probabilities J. A constant
        # gradient on the simplex establishes global optimality for this case.
        assert_allclose(C/J + V/J.sum(0), N+m)
        p, cov, status = mle_estimate(V, C)
        assert_allclose(p, J.sum(1))
        assert_allclose(p, N/(N+m)*(B@(V/N)) + m/(N+m)*C.sum(1)/m)
        self.assertEqual(status, "ok")
        assert_allclose(cov.sum(0), 0, atol=1e-15)

    def test_covariances_against_independent_delta_method(self):
        J = np.array([[.28, .07, .05], [.04, .24, .02], [.02, .06, .22]])
        q = J.sum(0)
        N, m, k = 700, 230, 3
        obs_cov = np.zeros((12, 12))
        obs_cov[:k, :k] = (np.diag(q)-np.outer(q, q))/N
        obs_cov[k:, k:] = (np.diag(J.ravel())-np.outer(J.ravel(), J.ravel()))/m
        x = np.r_[q, J.ravel()]
        # Directions preserve each probability total, avoiding off-simplex derivatives.
        directions = []
        for a, size in [(0, 3), (3, 9)]:
            for b in range(size-1):
                d = np.zeros(12); d[a+b] = 1; d[a+size-1] = -1
                directions.append(d)
        D = np.array(directions).T
        reduced_cov = obs_cov[np.ix_([0, 1]+list(range(3, 11)), [0, 1]+list(range(3, 11)))]
        for method in [mle_estimate, ppi_estimate]:
            def evaluate(z):
                return method(z[:k]*N, z[k:].reshape(k, k)*m)[0]
            h = 1e-6
            jac = np.column_stack([(evaluate(x+h*d)-evaluate(x-h*d))/(2*h) for d in D.T])
            expected = jac @ reduced_cov @ jac.T
            _, actual, _ = method(q*N, J*m)
            assert_allclose(actual, expected, atol=1e-12, rtol=1e-7)

    def test_raw_ppi_and_covariance_from_individual_residuals(self):
        C, V = self.C, self.V
        eye = np.eye(3)
        residuals = np.concatenate([np.tile(eye[i]-eye[j], (C[i,j], 1))
                                    for i in range(3) for j in range(3)])
        target = np.repeat(eye, V, axis=0)
        p, covariance, _ = ppi_estimate(V, C)
        assert_allclose(p, target.mean(0)+residuals.mean(0))
        expected = np.cov(target, rowvar=False, ddof=0)/len(target)
        expected += np.cov(residuals, rowvar=False, ddof=0)/len(residuals)
        assert_allclose(covariance, expected)
        out = wald_result(ppi_estimate(np.array([10, 0]), np.array([[0, 0], [5, 0]])))
        # Force a different target prediction distribution for an out-of-range estimate.
        raw = wald_result(ppi_estimate(np.array([0, 10]), np.array([[0, 0], [5, 0]])))
        assert_allclose(raw['estimate'], [-1, 2])
        self.assertLess(raw['ci_low'][0], 0)

    def test_empty_columns_and_empty_true_class(self):
        C = np.array([[3, 0], [2, 0]])
        p, cov, status = mle_estimate([4, 1], C)
        self.assertEqual(status, "nonunique_empty_column")
        self.assertTrue(np.isnan(p).all() and np.isnan(cov).all())
        p, _, status = mle_estimate([5, 0], C)
        assert_allclose(p, [.6, .4]); self.assertEqual(status, "ok")
        p, cov, _ = mle_estimate([4, 1], [[3, 2], [0, 0]])
        assert_allclose(p, [1, 0]); assert_allclose(cov, 0, atol=1e-15)

    def test_generator_and_bootstrap_policy(self):
        configure_original("skewed_good")
        rng1, rng2 = np.random.default_rng(123), np.random.default_rng(123)
        V, C = original.generate_counts(1500, 750, rng1)
        assert_allclose(V, rng2.multinomial(1500, original.M_TRUE.T@original.P_TRUE))
        assert_allclose(C, rng2.multinomial(750, (original.P_TRUE[:,None]*original.M_TRUE).ravel()).reshape(5, 5))
        self.assertFalse(np.all(C.sum(1) == 150))
        lo, hi, usable = original.draw_interval(np.array([[.2]*5, [np.nan]*5]))
        self.assertEqual(usable, 1)
        self.assertTrue(np.isnan(lo).all() and np.isnan(hi).all())


if __name__ == "__main__":
    unittest.main()
