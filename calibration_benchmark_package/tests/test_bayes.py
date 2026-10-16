"""Independent likelihood checks and adversarial Monte Carlo diagnostics tests."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import brentq
from scipy.special import betaln, betainc, gammaln, logsumexp

from calibration_benchmark._bayes import (
    _diagnose_parameter,
    _effective_sample_size,
    _sample_posterior,
    _split_chains,
)


WEAK_PRIOR = (1.0,) * 6
SHRINK_PRIOR = (1.0, 1.0, 1.0, 19.0, 19.0, 1.0)


def exact_prevalence_mixture(V, C, prior):
    """Integrate f and t analytically and enumerate latent target counts.

    For small target N, expanding q**V1 * (1-q)**V0 gives a finite mixture
    of Beta densities in pi. This deterministic oracle does not reuse Gibbs
    updates or production diagnostic code. Constants shared by all mixture
    components (including Beta prior normalizers) cancel on normalization.
    """
    a_pi, b_pi, a_f, b_f, a_t, b_t = prior
    v0, v1 = map(int, V)
    c00, c01, c10, c11 = np.asarray(C).ravel()
    components = []
    log_weights = []
    for x in range(v1 + 1):
        for y in range(v0 + 1):
            a = a_pi + c10 + c11 + x + y
            b = b_pi + c00 + c01 + v0 + v1 - x - y
            log_choose = (
                gammaln(v1 + 1) - gammaln(x + 1) - gammaln(v1 - x + 1)
                + gammaln(v0 + 1) - gammaln(y + 1) - gammaln(v0 - y + 1)
            )
            log_weights.append(
                log_choose + betaln(a, b)
                + betaln(a_f + c01 + v1 - x, b_f + c00 + v0 - y)
                + betaln(a_t + c11 + x, b_t + c10 + y)
            )
            components.append((a, b))
    components = np.asarray(components)
    weights = np.exp(np.asarray(log_weights) - logsumexp(log_weights))
    a, b = components.T
    mean = np.dot(weights, a / (a + b))
    second_moment = np.dot(weights, a * (a + 1) / ((a + b) * (a + b + 1)))

    def cdf(value):
        return np.dot(weights, betainc(a, b, value))

    interval = np.array([brentq(lambda z: cdf(z) - p, 0, 1) for p in (0.025, 0.975)])
    return mean, second_moment - mean**2, interval


@pytest.mark.parametrize(
    "prior, expected_mean, expected_variance, expected_interval",
    [
        (WEAK_PRIOR, 0.3341675200134809, 0.0111514481992539,
         [0.14687119347697614, 0.555650718005813]),
        (SHRINK_PRIOR, 0.3240870850821976, 0.009039357835748343,
         [0.15291021421285117, 0.5217368171757861]),
    ],
)
def test_independent_exact_oracle_matches_reference_values(
    prior, expected_mean, expected_variance, expected_interval
):
    mean, variance, interval = exact_prevalence_mixture([7, 3], [[8, 2], [1, 4]], prior)
    assert_allclose(mean, expected_mean, atol=1e-13)
    assert_allclose(variance, expected_variance, atol=1e-13)
    assert_allclose(interval, expected_interval, atol=1e-11)


@pytest.mark.parametrize(
    "V, C, prior",
    [
        ([7, 3], [[8, 2], [1, 4]], WEAK_PRIOR),
        ([7, 3], [[8, 2], [1, 4]], SHRINK_PRIOR),
        ([7, 3], [[0, 0], [1, 4]], WEAK_PRIOR),
        ([7, 3], [[8, 2], [0, 0]], WEAK_PRIOR),
        ([3, 7], [[1, 4], [5, 0]], WEAK_PRIOR),
        ([10, 0], [[8, 2], [1, 4]], WEAK_PRIOR),
        ([0, 10], [[8, 2], [1, 4]], WEAK_PRIOR),
    ],
)
def test_gibbs_posterior_matches_exact_mixture(V, C, prior):
    expected_mean, expected_variance, expected_interval = exact_prevalence_mixture(V, C, prior)
    draws, diagnostics = _sample_posterior(
        np.array(V), np.array(C), prior=prior,
        iterations=12000, burn_in=2000, thin=1, chains=4,
        rng=np.random.default_rng(10732),
    )
    assert draws.shape == (4, 10000)
    assert np.isfinite(draws).all()
    assert ((draws > 0) & (draws < 1)).all()
    # Fixed seeds and generous Monte Carlo tolerances make this a test of the
    # likelihood, not a fragile demand for identical stochastic summaries.
    assert abs(draws.mean() - expected_mean) < 0.006
    assert abs(draws.var() - expected_variance) < 0.0015
    assert_allclose(np.quantile(draws, [0.025, 0.975]), expected_interval, atol=0.015)
    assert set(diagnostics["parameters"]) == {"pi", "f", "t", "q"}
    assert diagnostics["numerical_boundary_clips"] == 0


def test_calibration_row_totals_inform_prevalence_and_prior_uses_success_order():
    # With no target items, all conditionals reduce to independent known Beta
    # distributions. Asymmetric prevalence prior catches an a/b reversal;
    # asymmetric row totals catch omission of the random-calibration pi term.
    draws, diagnostics = _sample_posterior(
        np.array([0, 0]), np.array([[8, 1], [2, 4]]),
        prior=(7.0, 2.0, 2.0, 5.0, 6.0, 1.0),
        iterations=6000, burn_in=500, thin=1, chains=4,
        rng=np.random.default_rng(543),
    )
    assert draws.mean() == pytest.approx((7 + 6) / (7 + 2 + 15), abs=0.004)
    assert diagnostics["diagnostics_ok"]
    assert diagnostics["diagnostic_status"] == "ok"


def test_shrinkage_orientation_matches_false_positive_and_sensitivity_successes():
    # Sparse calibration lets the asymmetric classifier priors affect pi
    # substantially; reversing either Beta parameter would violate the oracle.
    V, C = np.array([5, 15]), np.array([[1, 0], [0, 1]])
    prior = (2.0, 3.0, 2.0, 28.0, 27.0, 3.0)
    expected_mean, _, expected_interval = exact_prevalence_mixture(V, C, prior)
    draws, _ = _sample_posterior(
        V, C, prior=prior, iterations=10000, burn_in=1000, thin=1, chains=4,
        rng=np.random.default_rng(312),
    )
    assert draws.mean() == pytest.approx(expected_mean, abs=0.006)
    assert_allclose(np.quantile(draws, [0.025, 0.975]), expected_interval, atol=0.015)


def test_rng_reproducibility_independent_chains_and_global_rng_isolation():
    arguments = dict(
        V=np.array([12, 7]), C=np.array([[9, 2], [1, 6]]), prior=WEAK_PRIOR,
        iterations=83, burn_in=13, thin=4, chains=3,
    )
    np.random.seed(924)
    global_state = np.random.get_state()
    first, first_diagnostics = _sample_posterior(**arguments, rng=np.random.default_rng(8))
    after_state = np.random.get_state()
    second, second_diagnostics = _sample_posterior(**arguments, rng=np.random.default_rng(8))
    different, _ = _sample_posterior(**arguments, rng=np.random.default_rng(9))
    assert_array_equal(first, second)
    assert not np.array_equal(first, different)
    assert not np.array_equal(first[0], first[1])
    assert first.shape == (3, len(range(13, 83, 4)))
    assert first_diagnostics == second_diagnostics
    assert global_state[0] == after_state[0]
    assert_array_equal(global_state[1], after_state[1])
    assert global_state[2:] == after_state[2:]


def test_thinning_selects_exact_indices_without_changing_chain():
    arguments = dict(
        V=np.array([5, 3]), C=np.array([[7, 2], [1, 4]]), prior=WEAK_PRIOR,
        iterations=103, burn_in=12, chains=2,
    )
    unthinned, _ = _sample_posterior(**arguments, thin=1, rng=np.random.default_rng(8))
    thinned, diagnostics = _sample_posterior(**arguments, thin=7, rng=np.random.default_rng(8))
    assert_array_equal(thinned, unthinned[:, ::7])
    assert diagnostics["draws_per_chain"] == len(range(12, 103, 7))


@pytest.mark.parametrize("chains, iterations", [(1, 200), (4, 7), (2, 1)])
def test_insufficient_samples_do_not_claim_diagnostic_success(chains, iterations):
    draws, diagnostics = _sample_posterior(
        np.array([3, 2]), np.array([[2, 1], [1, 2]]), prior=WEAK_PRIOR,
        iterations=iterations, burn_in=0, thin=1, chains=chains,
        rng=np.random.default_rng(1),
    )
    assert draws.shape == (chains, iterations)
    assert not diagnostics["diagnostics_ok"]
    assert diagnostics["diagnostic_status"] == "unavailable"
    assert diagnostics["warnings"]


def test_iid_chains_pass_and_mcse_uses_mean_ess():
    draws = np.random.default_rng(39).normal(size=(4, 4000))
    diagnostics = _diagnose_parameter(draws)
    assert diagnostics["available"]
    assert diagnostics["diagnostic_ok"]
    assert 0.99 < diagnostics["rhat"] < 1.01
    assert diagnostics["ess_bulk"] > 8000
    assert diagnostics["ess_tail"] > 8000
    assert diagnostics["mcse_mean"] == pytest.approx(
        np.std(draws, ddof=1) / np.sqrt(diagnostics["ess_mean"])
    )


@pytest.mark.parametrize("corruption", ["location", "scale", "drift", "autocorrelation"])
def test_diagnostics_detect_poor_chains(corruption):
    rng = np.random.default_rng(52)
    draws = rng.normal(size=(4, 3000))
    if corruption == "location":
        draws += np.array([-3.0, -1.0, 1.0, 3.0])[:, None]
    elif corruption == "scale":
        draws *= np.array([0.01, 0.1, 10.0, 100.0])[:, None]
    elif corruption == "drift":
        draws += np.linspace(-5, 5, draws.shape[1])
    else:
        # Long repeated blocks imitate chains with very slow exploration.
        draws = np.repeat(rng.normal(size=(4, 30)), 100, axis=1)
    diagnostics = _diagnose_parameter(draws)
    assert diagnostics["available"]
    assert not diagnostics["diagnostic_ok"]
    if corruption != "autocorrelation":
        assert diagnostics["rhat"] > 1.01
    else:
        assert diagnostics["ess_mean"] < 400


@pytest.mark.parametrize("value", [0.0, 0.3, 1.0, np.nan, np.inf])
def test_constant_or_nonfinite_chains_cannot_pass(value):
    diagnostics = _diagnose_parameter(np.full((4, 1000), value))
    assert not diagnostics["diagnostic_ok"]
    assert not np.isfinite(diagnostics["rhat"]) or diagnostics["ess_bulk"] < 400


def test_chains_stuck_at_distinct_values_fail():
    draws = np.broadcast_to(np.arange(4.0)[:, None], (4, 1000))
    diagnostics = _diagnose_parameter(draws)
    assert not diagnostics["diagnostic_ok"]
    assert diagnostics["rhat"] > 1.01
    assert diagnostics["ess_mean"] < 20


def test_split_chains_excludes_central_draw_for_odd_length():
    draws = np.arange(14).reshape(2, 7)
    assert_array_equal(_split_chains(draws), [[0, 1, 2], [7, 8, 9], [4, 5, 6], [11, 12, 13]])


def test_effective_sample_size_is_conservatively_bounded():
    rng = np.random.default_rng(121)
    draws = rng.normal(size=(4, 800))
    draws[:, 1::2] = -draws[:, ::2]
    assert 0 < _effective_sample_size(draws) <= draws.size


def test_numerical_boundary_clipping_is_disclosed():
    # Extremely small shapes deliberately exercise finite precision, a case in
    # which silently claiming an exact unmodified simulation would be misleading.
    draws, diagnostics = _sample_posterior(
        np.array([0, 0]), np.zeros((2, 2), dtype=int), prior=(0.01,) * 6,
        iterations=40, burn_in=0, thin=1, chains=2, rng=np.random.default_rng(612),
    )
    assert np.isfinite(draws).all()
    assert ((draws > 0) & (draws < 1)).all()
    assert diagnostics["numerical_boundary_clips"] > 0
    assert not diagnostics["diagnostics_ok"]
    assert any("floating-point boundaries" in warning for warning in diagnostics["warnings"])
