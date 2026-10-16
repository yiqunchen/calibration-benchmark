"""Conditional binary inference and fixed-quota resampling contracts."""
import numpy as np
import pytest
from scipy.special import betaln, gammaln, logsumexp
from scipy.stats import norm

from calibration_benchmark import METHODS, estimate_prevalence
from calibration_benchmark.binary import _binary_bootstrap_counts
from calibration_benchmark._cimh import _sample_cimh


V = np.array([700, 300])
C = np.array([[360, 50], [25, 65]])
STRATIFIED_METHODS = tuple(m for m in METHODS if m not in ("labels", "mle", "ppi"))


@pytest.mark.parametrize("method", STRATIFIED_METHODS)
def test_stratified_dispatch_metadata_and_finite_estimate(method):
    result = estimate_prevalence(V, C, method=method, calibration_design="stratified",
                                 n_bootstrap=80, n_draws=100, iterations=120, burn_in=20,
                                 rng=42)
    assert np.isfinite(result.estimate)
    assert result.settings["calibration_design"] == "stratified"
    assert result.settings["population_model"] == "conditional_fixed_rows"
    assert result.settings["calibration_row_totals"] == (410, 90)
    assert result.source_label.startswith("stratified notebook")
    assert result.estimand == ("predicted_prevalence" if method == "classify_count" else "prevalence")
    assert result.ci_lower <= result.ci_upper


@pytest.mark.parametrize("method", ["labels", "mle", "ppi"])
def test_random_prevalence_methods_reject_fixed_quotas(method):
    with pytest.raises(ValueError, match="requires random calibration"):
        estimate_prevalence(V, C, method=method, calibration_design="stratified")


@pytest.mark.parametrize("method", STRATIFIED_METHODS[1:])
@pytest.mark.parametrize("calibration", [[[0, 0], [3, 7]], [[8, 2], [0, 0]]])
def test_stratified_requires_observed_positive_quotas(method, calibration):
    with pytest.raises(ValueError, match="positive fixed quota"):
        estimate_prevalence(V, calibration, method=method, calibration_design="stratified")


def test_classify_count_requires_no_calibration_even_for_stratified():
    result = estimate_prevalence([7, 3], method="classify_count", calibration_design="stratified")
    assert result.estimate == .3 and result.settings["n_calibration"] is None


def test_fixed_row_bootstrap_matches_three_independent_binomial_draws():
    rng = np.random.default_rng(79)
    target_positive = rng.binomial(1000, .3, size=101)
    false_positive = rng.binomial(410, 50/410, size=101)
    true_positive = rng.binomial(90, 65/90, size=101)
    target, calibration = _binary_bootstrap_counts(
        V, C, n_bootstrap=101, rng=np.random.default_rng(79), calibration_design="stratified")
    assert target.shape == (101, 2) and calibration.shape == (101, 2, 2)
    assert np.array_equal(target[:, 1], target_positive)
    assert np.array_equal(calibration[:, 0, 1], false_positive)
    assert np.array_equal(calibration[:, 1, 1], true_positive)
    assert np.all(target.sum(axis=1) == 1000)
    assert np.all(calibration.sum(axis=2) == [410, 90])


@pytest.mark.parametrize("method,strength", [("constrained_bootstrap", 0.),
                                             ("shrinkage_bootstrap", 20.)])
def test_stratified_bootstrap_point_and_percentiles_from_independent_counts(method, strength):
    rng = np.random.default_rng(107)
    q = rng.binomial(1000, .3, size=200) / 1000
    f = (rng.binomial(410, 50/410, size=200) + strength*.05) / (410+strength)
    t = (rng.binomial(90, 65/90, size=200) + strength*.95) / (90+strength)
    draws = np.clip((q-f)/(t-f), 0, 1)
    result = estimate_prevalence(V, C, method=method, calibration_design="stratified",
                                 n_bootstrap=200, rng=107)
    fhat, that = (50+strength*.05)/(410+strength), (65+strength*.95)/(90+strength)
    assert result.estimate == pytest.approx(np.clip((.3-fhat)/(that-fhat), 0, 1))
    assert [result.ci_lower, result.ci_upper] == pytest.approx(np.quantile(draws, [.025, .975]))
    assert result.diagnostics["empty_row_draws"] == 0
    assert result.status == "ok"


def test_main_stratified_api_retains_strict_singular_bootstrap_policy():
    result = estimate_prevalence([6, 4], [[1, 1], [1, 3]], calibration_design="stratified",
                                 n_bootstrap=200, rng=107)
    assert np.isfinite(result.estimate)
    assert result.status == "bootstrap_incomplete"
    assert np.isnan(result.ci_lower) and np.isnan(result.ci_upper)
    assert 0 < result.diagnostics["draws_usable"] < 200
    assert result.diagnostics["nonidentifiable_draws"] > 0
    assert result.diagnostics["empty_row_draws"] == 0


@pytest.mark.parametrize("interval", ["wald", "asymptotic"])
def test_conditional_wald_variance_uses_both_unequal_row_quotas(interval):
    method = "corrected_count" if interval == "wald" else "constrained_bootstrap"
    q, f, t = .3, 50/410, 65/90
    raw = (q-f)/(t-f)
    variance = (q*(1-q)/1000 + (1-raw)**2*f*(1-f)/410 + raw**2*t*(1-t)/90)/(t-f)**2
    bounds = raw + np.array([-1, 1])*norm.ppf(.975)*np.sqrt(variance)
    if interval == "asymptotic":
        bounds = np.clip(bounds, 0, 1)
    result = estimate_prevalence(V, C, method=method, interval=interval,
                                 calibration_design="stratified")
    assert result.diagnostics["variance"] == pytest.approx(variance)
    assert [result.ci_lower, result.ci_upper] == pytest.approx(bounds)


@pytest.mark.parametrize("prior", [(1., 1.), (.3, .7)])
def test_stratified_component_draws_preserve_original_beta_orientation_and_order(prior):
    a, b = prior
    rng = np.random.default_rng(29)
    q = rng.beta(300+a, 700+b, size=120)
    f = rng.beta(50+a, 360+b, size=120)
    t = rng.beta(65+a, 25+b, size=120)
    draws = np.clip((q-f)/(t-f), 0, 1)
    result = estimate_prevalence(V, C, method="moment_propagation", calibration_design="stratified",
                                 component_prior=prior, n_draws=120, rng=29)
    assert result.estimate == pytest.approx(draws.mean(), abs=1e-14)
    assert [result.ci_lower, result.ci_upper] == pytest.approx(np.quantile(draws, [.025, .975]))


@pytest.mark.parametrize("method", ["bayes_weak", "bayes_shrinkage"])
@pytest.mark.parametrize("backend", ["auto", "cimh"])
def test_cimh_public_dispatch_preserves_source_sampler_draws(method, backend):
    prior = (1.,)*6 if method == "bayes_weak" else (1., 1., 1., 19., 19., 1.)
    target, counts = np.array([7, 3]), np.array([[8, 2], [1, 4]])
    draws, diagnostics = _sample_cimh(target, counts, prior=prior, iterations=180,
                                      burn_in=30, thin=3, rng=np.random.default_rng(451),
                                      probs=(.1, .9))
    result = estimate_prevalence(target, counts, method=method, calibration_design="stratified",
                                 bayes_backend=backend, iterations=180, burn_in=30, thin=3,
                                 confidence_level=.8, rng=451)
    assert result.estimate == pytest.approx(draws.mean(), abs=1e-15)
    assert [result.ci_lower, result.ci_upper] == pytest.approx(np.quantile(draws, [.1, .9]))
    assert result.settings["bayes_backend"] == "cimh"
    assert result.settings["chains"] == 1
    assert result.settings["prior"] == prior
    assert result.diagnostics["draws_usable"] == 50
    assert result.diagnostics["acceptance_rate"] == diagnostics["acceptance_rate"]
    assert result.status == ("ok" if diagnostics["diagnostics_ok"] else "sampler_diagnostic_flag")


def _exact_conditional_posterior_mean(V, C):
    """Finite latent allocation sum; fixed calibration quotas never update pi."""
    v0, v1 = V
    af, bf, at, bt = C[0, 1]+1, C[0, 0]+1, C[1, 1]+1, C[1, 0]+1
    logweights, means = [], []
    for z0 in range(v0+1):
        for z1 in range(v1+1):
            choose = (gammaln(v0+1)-gammaln(z0+1)-gammaln(v0-z0+1)
                      + gammaln(v1+1)-gammaln(z1+1)-gammaln(v1-z1+1))
            logweights.append(choose + betaln(1+z0+z1, 1+v0+v1-z0-z1)
                              + betaln(af+v1-z1, bf+v0-z0)-betaln(af, bf)
                              + betaln(at+z1, bt+z0)-betaln(at, bt))
            means.append((1+z0+z1)/(2+v0+v1))
    weights = np.exp(np.array(logweights)-logsumexp(logweights))
    return float(weights @ means)


def test_cimh_prevalence_mean_matches_exact_conditional_likelihood():
    target, counts = np.array([7, 3]), np.array([[8, 2], [1, 4]])
    exact = _exact_conditional_posterior_mean(target, counts)
    fit = estimate_prevalence(target, counts, method="bayes_weak", calibration_design="stratified",
                              iterations=10000, burn_in=1000, rng=14)
    assert fit.estimate == pytest.approx(exact, abs=.012)
    assert fit.settings["prior"][:2] == (1., 1.)


@pytest.mark.parametrize("design,backend", [("random", "cimh"),
                                           ("stratified", "gibbs"), ("stratified", "stan")])
def test_bayesian_backend_requires_matching_likelihood(design, backend):
    with pytest.raises(ValueError, match="requires stratified.*require random"):
        estimate_prevalence(V, C, method="bayes_weak", calibration_design=design,
                            bayes_backend=backend, stan_directory="unused" if backend == "stan" else None)


@pytest.mark.parametrize("chains", [0, 2, 4, -1, True, 1.5, "1"])
def test_cimh_rejects_unsupported_chain_counts(chains):
    with pytest.raises((TypeError, ValueError), match="chains|one chain"):
        estimate_prevalence(V, C, method="bayes_weak", calibration_design="stratified", chains=chains)


def test_auto_random_backend_preserves_explicit_gibbs_defaults():
    options = dict(method="bayes_weak", iterations=40, burn_in=8, rng=7)
    auto = estimate_prevalence(V, C, **options)
    explicit = estimate_prevalence(V, C, bayes_backend="gibbs", chains=4, **options)
    assert auto.to_dict() == explicit.to_dict()
    assert auto.settings["bayes_backend"] == "gibbs"


def test_nonbayesian_method_rejects_explicit_cimh():
    with pytest.raises(ValueError, match="only valid"):
        estimate_prevalence(V, C, calibration_design="stratified", bayes_backend="cimh")


def test_cimh_interval_can_be_omitted_without_disabling_diagnostics():
    result = estimate_prevalence([7, 3], [[8, 2], [1, 4]], method="bayes_weak",
                                 calibration_design="stratified", interval=None,
                                 iterations=40, burn_in=8, rng=7)
    assert result.ci_lower is result.ci_upper is None
    assert result.diagnostics["sampler"] == "collapsed independence MH"
