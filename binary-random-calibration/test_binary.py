"""Deterministic checks of the K=2 adaptation and its algebraic fast path."""
import unittest
import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import binom, multinomial
import binary_core as core


class BinaryChecks(unittest.TestCase):
    def setUp(self): core.configure('R2')

    def test_scenarios_and_budgets(self):
        for s, expected in [('R1', .5), ('R2', .29), ('R3', .22), ('R4', .41)]:
            core.configure(s)
            assert_allclose(core.original.Q_TRUE[1], expected)
            assert_allclose(core.original.M_TRUE.sum(1), 1)
        self.assertEqual([(N, m) for _, N, _, m in core.SETTINGS],
                         [(5000, 1000), (5000, 500), (500, 1000), (500, 500)])

    def test_fast_solver_and_boundaries(self):
        rng = np.random.default_rng(840)
        M = rng.dirichlet([1, 1], size=(400, 2))
        q = rng.dirichlet([1, 1], size=400)
        # Includes reversed classifiers, infeasible inverses and boundary optima.
        assert_allclose(core.binary_correction(q, M), core.GENERIC_CORRECTION(q, M), atol=1e-12, rtol=1e-12)
        for M in [np.array([[.5, .5], [.5, .5]]),
                  np.array([[.5, .5], [.5-1e-13, .5+1e-13]]),
                  np.array([[1., 0.], [0., 1.]]),
                  np.array([[np.nan, np.nan], [.3, .7]])]:
            for q in [[0, 1], [.5, .5], [1, 0]]:
                assert_allclose(core.binary_correction(q, M), core.GENERIC_CORRECTION(q, M),
                                atol=1e-12, rtol=1e-12, equal_nan=True)

    def test_entire_e0_e3_matches_reference(self):
        V = np.array([402, 98]); C = np.array([[375, 78], [9, 38]])
        seeds = core.original.replicate_seeds(500, 500, 17)
        core.configure('R3', fast=False)
        reference = core.non_bayesian(V, C, seeds)
        core.configure('R3', fast=True)
        fast = core.non_bayesian(V, C, seeds)
        for method in reference:
            for field in ['estimate', 'ci_low', 'ci_high']:
                assert_allclose(fast[method][field], reference[method][field], atol=1e-12, rtol=1e-12)
            self.assertEqual(fast[method]['status'], reference[method]['status'])

    def test_binary_mle_ppi(self):
        V = np.array([700, 300]); C = np.array([[360, 50], [25, 65]])
        N, m = V.sum(), C.sum(); col = C.sum(0)
        result = core.added.mle_estimate(V, C)
        expected = sum((V[j]+col[j])/(N+m)*C[1,j]/col[j] for j in range(2))
        assert_allclose(result[0], [1-expected, expected])
        p, cov, _ = core.added.ppi_estimate(V, C)
        mean_residual = (C[1,0]-C[0,1])/m
        ppi = V[1]/N+mean_residual
        variance = (V[1]/N)*(V[0]/N)/N + ((C[1,0]+C[0,1])/m-mean_residual**2)/m
        assert_allclose(p, [1-ppi, ppi]); assert_allclose(cov[1,1], variance)

    def test_random_calibration_likelihood(self):
        V = np.array([700, 300]); C = np.array([[360, 50], [25, 65]])
        differences = []
        for pi, f, t in [(.2, .1, .7), (.4, .2, .8), (.1, .3, .6)]:
            p = np.array([1-pi, pi]); M = np.array([[1-f, f], [1-t, t]])
            q = M.T@p
            joint = multinomial.logpmf(C.ravel(), C.sum(), (p[:,None]*M).ravel())
            joint += multinomial.logpmf(V, V.sum(), q)
            scalar = binom.logpmf(C.sum(1)[1], C.sum(), pi)
            scalar += binom.logpmf(C[0,1], C[0].sum(), f)+binom.logpmf(C[1,1], C[1].sum(), t)
            scalar += binom.logpmf(V[1], V.sum(), q[1])
            differences.append(joint-scalar)
        assert_allclose(differences, 0, atol=1e-10)

    def test_sparse_calibration_preserves_failure(self):
        V = np.array([450, 50]); C = np.array([[450, 50], [0, 0]])
        result = core.non_bayesian(V, C, core.original.replicate_seeds(500, 500, 0))
        self.assertEqual(result['E1']['status'], 'empty_calibration_class')
        self.assertTrue(np.isnan(result['E1']['ci_low']).all())
        for field in ['estimate', 'ci_low', 'ci_high']:
            self.assertEqual(result['MLE'][field][1], 0)
        raw = core.added.wald_result(core.added.ppi_estimate([0, 10], [[0, 0], [5, 0]]))
        assert_allclose(raw['estimate'], [-1, 2])


if __name__ == '__main__': unittest.main()
