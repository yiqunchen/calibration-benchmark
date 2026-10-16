"""Independent posterior and numerical checks for stratified Bayesian inference.

These checks use analytic limits and numerical quadrature and require no
research notebooks or saved experiment results.
"""
import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

from calibration_benchmark._cimh import (
    _collapsed_beta_interval_terms, _draw_cimh_conditional_pi, _full_bayes_cimh_binary,
    _sample_cimh, _single_chain_pi_diagnostics,
)



def test_cimh_target_matches_independent_stratified_posterior_quadrature():
    """Three-dimensional integration includes NO random-row prevalence factor."""
    V = np.array([7, 3])
    C = np.array([[8, 2], [1, 5]])  # Deliberately unequal class quotas.
    nodes, weights = leggauss(44)
    nodes, weights = (nodes + 1) / 2, weights / 2
    pi, f, t = np.meshgrid(nodes, nodes, nodes, indexing="ij")
    q = (1 - pi) * f + pi * t
    log_density = (V[1] * np.log(q) + V[0] * np.log1p(-q)
                   + C[0, 1] * np.log(f) + C[0, 0] * np.log1p(-f)
                   + C[1, 1] * np.log(t) + C[1, 0] * np.log1p(-t))
    joint_weights = weights[:, None, None] * weights[None, :, None] * weights[None, None, :]
    mass = np.exp(log_density - log_density.max()) * joint_weights
    expected = np.sum(pi * mass) / mass.sum()
    draws, diag = _sample_cimh(V, C, prior=(1.,) * 6, iterations=16000,
                              burn_in=1000, thin=1, rng=921)
    assert draws.mean() == pytest.approx(expected, abs=.012)
    assert np.isfinite(draws).all() and ((draws >= 0) & (draws <= 1)).all()
    assert diag["chains"] == 1 and diag["backend"] == "cimh"
    assert "not independent-chain" in diag["diagnostic_kind"]


def test_reversed_classifier_and_uninformative_likelihood():
    draws, diagnostics = _sample_cimh([5, 5], [[1, 9], [8, 2]], prior=(1.,) * 6,
                                     iterations=100, burn_in=20, thin=1, rng=22)
    assert np.isfinite(draws).all() and np.isfinite(diagnostics["acceptance_rate"])
    empty = _collapsed_beta_interval_terms(np.array([.5]), np.array([.5]),
                                           np.array([4.]), np.array([4.]))
    assert np.isfinite(empty[0]).all()
    no_rows = _single_chain_pi_diagnostics(np.full((1, 10), np.nan))
    assert all(np.isnan(x).all() for x in no_rows)


@pytest.mark.parametrize("kwargs", [
    {"prior": (2., 1., 1., 1., 1., 1.)}, {"prior": (1.,) * 5},
    {"prior": (np.nan,) * 6}, {"iterations": 2}, {"thin": 0},
])
def test_cimh_validation(kwargs):
    arguments = dict(prior=(1.,) * 6, iterations=20, burn_in=10, thin=1, rng=1)
    arguments.update(kwargs)
    with pytest.raises(ValueError):
        _sample_cimh([7, 3], [[4, 1], [1, 4]], **arguments)


def test_stuck_chain_and_invalid_diagnostic_input_are_explicit():
    metrics = _single_chain_pi_diagnostics(np.ones((2, 12)))
    assert all(np.isnan(metric).all() for metric in metrics)
    with pytest.raises(ValueError, match="shape"):
        _single_chain_pi_diagnostics(np.ones(10))
    with pytest.raises(ValueError, match="four"):
        _single_chain_pi_diagnostics(np.ones((1, 3)))


def test_conditional_draw_when_classifier_is_uninformative_is_uniform():
    f = t = np.full(64, .4)
    a = b = np.full(64, 4.)
    terms = _collapsed_beta_interval_terms(f, t, a, b)
    draws = _draw_cimh_conditional_pi(f, t, a, b, *terms[1:], np.random.default_rng(81))
    np.testing.assert_array_equal(draws, np.random.default_rng(81).random(64))


def test_underflowed_beta_tail_uses_correct_rejection_distribution():
    # Beta(1000,1) has CDF x**1000, below floating-point resolution throughout
    # [.1,.2]. Its exact truncated mean is effectively .2*1000/1001.
    f = np.r_[np.full(128, .1), np.full(128, .2)]
    t = np.r_[np.full(128, .2), np.full(128, .1)]
    a, b = np.full(256, 1000.), np.ones(256)
    terms = _collapsed_beta_interval_terms(f, t, a, b)
    assert np.all(terms[3] == terms[4]) and np.all(terms[5] == terms[6])
    draws = _draw_cimh_conditional_pi(f, t, a, b, *terms[1:], np.random.default_rng(572))
    q = f + (t - f) * draws
    assert np.isfinite(draws).all() and ((draws >= 0) & (draws <= 1)).all()
    assert q.mean() == pytest.approx(.2 * 1000 / 1001, abs=.0001)


def test_cimh_initialization_failure_has_a_finite_retry_budget(monkeypatch):
    import calibration_benchmark._cimh as core
    original = core._collapsed_beta_interval_terms
    calls = []
    def unresolved(f, t, a, b):
        calls.append(1)
        terms = original(f, t, a, b)
        terms[0][:] = -np.inf
        return terms
    monkeypatch.setattr(core, "_collapsed_beta_interval_terms", unresolved)
    with pytest.raises(FloatingPointError, match="initialize"):
        _full_bayes_cimh_binary(np.array([3]), 10, np.array([1]), np.array([4]), 5,
            np.random.default_rng(1), (1.,) * 6, iterations=10, burn_in=2)
    assert len(calls) == 1002


@pytest.mark.parametrize("arguments", [
    {"V1": np.array([1, 2])}, {"iterations": 1}, {"prior": (0., 1., 1., 1., 1., 1.)},
])
def test_batched_sampler_rejects_invalid_inputs(arguments):
    kwargs = dict(V1=np.array([3]), N=10, C0_1=np.array([1]), C1_1=np.array([4]),
                   ncal=5, rng=np.random.default_rng(1), prior=(1.,) * 6,
                   iterations=10, burn_in=2)
    kwargs.update(arguments)
    with pytest.raises(ValueError):
        _full_bayes_cimh_binary(**kwargs)
