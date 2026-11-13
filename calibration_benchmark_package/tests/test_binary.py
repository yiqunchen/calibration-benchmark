"""Public binary API checks using independent statistical calculations.

These tests deliberately exercise the public dispatcher. The Bayesian posterior
and sampler have a separate test module with an exact small-sample oracle.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy.stats import beta, norm

from calibration_benchmark.binary import estimate_prevalence


V = np.array([700, 300])
C = np.array([[360, 50], [25, 65]])
NON_BAYES = (
    "classify_count", "corrected_count", "constrained_bootstrap",
    "shrinkage_bootstrap", "moment_propagation", "mle", "ppi", "labels",
)


def _assert_interval(result, expected, *, atol=1e-12):
    assert result.ci_lower == pytest.approx(expected[0], abs=atol)
    assert result.ci_upper == pytest.approx(expected[1], abs=atol)


def _cp(x, n, confidence):
    alpha = 1.0 - confidence
    low = 0.0 if x == 0 else beta.ppf(alpha / 2, x, n - x + 1)
    high = 1.0 if x == n else beta.ppf(1 - alpha / 2, x + 1, n - x)
    return low, high


@pytest.mark.parametrize("method", NON_BAYES)
def test_dispatch_returns_documented_result(method):
    result = estimate_prevalence(V, C, method=method, n_bootstrap=100, n_draws=200, rng=42)
    assert result.method == method
    assert np.isfinite(result.estimate)
    assert result.classes == (1,)
    assert result.confidence_level == 0.95
    assert isinstance(result.settings, dict)
    assert isinstance(result.diagnostics, dict)
    assert isinstance(result.source_label, str)
    assert isinstance(result.interval_kind, str)
    assert result.estimand == (
        "predicted_prevalence" if method == "classify_count" else "prevalence"
    )
    record = result.to_dict()
    assert record["estimate"] == result.estimate
    assert record["method"] == method
    assert record["status"] == result.status


@pytest.mark.parametrize("method", NON_BAYES)
def test_interval_none_is_explicitly_absent(method):
    result = estimate_prevalence(V, C, method=method, interval=None, n_draws=200, rng=8)
    assert np.isfinite(result.estimate)
    assert result.ci_lower is None
    assert result.ci_upper is None


@pytest.mark.parametrize("x,n", [(0, 10), (10, 10), (3, 10), (1, 1)])
@pytest.mark.parametrize("confidence", [0.80, 0.95, 0.99])
def test_classify_count_clopper_pearson_including_boundaries(x, n, confidence):
    result = estimate_prevalence([n - x, x], method="classify_count", confidence_level=confidence)
    assert result.estimate == x / n
    _assert_interval(result, _cp(x, n, confidence))


@pytest.mark.parametrize("calibration", [C, [[8, 2], [0, 0]], [[0, 0], [2, 8]]])
def test_labels_uses_true_class_rows(calibration):
    counts = np.asarray(calibration)
    n1, m = counts[1].sum(), counts.sum()
    result = estimate_prevalence(V, counts, method="labels")
    assert result.estimate == n1 / m
    _assert_interval(result, _cp(n1, m, 0.95))


def test_raw_delta_variance_against_full_multinomial_numerical_derivative():
    """Differentiate the estimator on joint cell probabilities, not its formula."""
    q = V[1] / V.sum()
    joint = C / C.sum()
    x = np.r_[q, joint.ravel()]

    def corrected(z):
        cells = z[1:].reshape(2, 2)
        rates = cells[:, 1] / cells.sum(axis=1)
        return (z[0] - rates[0]) / (rates[1] - rates[0])

    h = 1e-6
    gradient = np.array([
        (corrected(x + h * d) - corrected(x - h * d)) / (2 * h)
        for d in np.eye(5)
    ])
    covariance = np.zeros((5, 5))
    covariance[0, 0] = q * (1 - q) / V.sum()
    covariance[1:, 1:] = (
        np.diag(joint.ravel()) - np.outer(joint.ravel(), joint.ravel())
    ) / C.sum()
    variance = gradient @ covariance @ gradient
    result = estimate_prevalence(V, C, method="corrected_count")
    assert result.estimate == pytest.approx(corrected(x))
    se = (result.ci_upper - result.ci_lower) / (2 * norm.ppf(0.975))
    assert se**2 == pytest.approx(variance, rel=2e-8)


@pytest.mark.parametrize("target,expected", [([95, 5], -1 / 12), ([10, 90], 4 / 3)])
def test_raw_estimate_and_wald_are_not_truncated(target, expected):
    result = estimate_prevalence(target, [[90, 10], [30, 70]], method="corrected_count")
    assert result.estimate == pytest.approx(expected)
    assert result.ci_lower < result.estimate < result.ci_upper
    assert result.ci_lower < 0 if expected < 0 else result.ci_upper > 1


@pytest.mark.parametrize("target,expected", [([95, 5], 0.0), ([10, 90], 1.0)])
def test_constrained_projection_at_both_boundaries(target, expected):
    result = estimate_prevalence(target, [[90, 10], [30, 70]], interval=None)
    assert result.estimate == expected


def test_reversed_classifier_is_valid_and_corrects_orientation():
    result = estimate_prevalence([660, 340], [[20, 80], [60, 40]], interval=None)
    # Raw correction is 1.15: the optimum is the upper boundary even when t<f.
    assert result.estimate == 1.0
    interior = estimate_prevalence([360, 640], [[20, 80], [60, 40]], interval=None)
    assert interior.estimate == pytest.approx(0.4)


@pytest.mark.parametrize("method", ["corrected_count", "constrained_bootstrap"])
@pytest.mark.parametrize("calibration", [[[50, 50], [50, 50]], [[51, 49], [49, 51]]])
def test_unidentifiable_correction_is_reported(method, calibration):
    tolerance = 1e-12 if calibration[0][0] == 50 else 0.05
    result = estimate_prevalence(V, calibration, method=method, tol=tolerance, n_bootstrap=50, rng=4)
    assert result.status == "nonidentifiable"
    assert np.isnan(result.estimate)
    assert np.isnan(result.ci_lower)
    assert np.isnan(result.ci_upper)


@pytest.mark.parametrize("method", ["corrected_count", "constrained_bootstrap"])
@pytest.mark.parametrize("calibration", [[[40, 10], [0, 0]], [[0, 0], [10, 40]]])
def test_empty_true_class_is_distinct_from_invalid_input(method, calibration):
    result = estimate_prevalence(V, calibration, method=method, n_bootstrap=30, rng=3)
    assert result.status == "empty_calibration_class"
    assert np.isnan(result.estimate)
    assert np.isnan(result.ci_lower)
    assert np.isnan(result.ci_upper)


def test_shrinkage_stabilizes_an_absent_true_class():
    result = estimate_prevalence([80, 20], [[1, 0], [0, 0]], method="shrinkage_bootstrap",
                      n_bootstrap=200, rng=18)
    expected = (0.2 - 1 / 21) / (19 / 20 - 1 / 21)
    assert result.estimate == pytest.approx(expected)
    assert np.isfinite(result.ci_lower) and np.isfinite(result.ci_upper)
    assert result.diagnostics["draws_requested"] == 200
    assert result.diagnostics["draws_usable"] == 200


def test_too_few_usable_random_bootstrap_rows_withhold_bounds():
    """A rare class disappears frequently under random-pair resampling."""
    result = estimate_prevalence([70, 30], [[39, 10], [0, 1]], n_bootstrap=300, rng=72)
    assert np.isfinite(result.estimate)
    assert result.status == "bootstrap_incomplete"
    assert np.isnan(result.ci_lower) and np.isnan(result.ci_upper)
    assert result.diagnostics["draws_requested"] == 300
    assert 0 < result.diagnostics["draws_usable"] < result.diagnostics["minimum_usable"] == 240


@pytest.mark.parametrize("method", ["constrained_bootstrap", "shrinkage_bootstrap"])
@pytest.mark.parametrize("attempts,usable,policy,minimum,available", [
    (5, 4, None, 4, True), (5, 3, None, 4, False),
    (6, 4, None, 5, False), (6, 5, None, 5, True),
    (5, 4, "fail", 5, False), (5, 1, "omit", 1, True), (5, 0, "omit", 1, False),
    (5, 5, "min_80pct", 4, True),
])
def test_bootstrap_policy_thresholds(monkeypatch, method, attempts, usable, policy,
                                    minimum, available):
    # Good resamples classify perfectly. Failed ones always predict negative.
    predicted = np.arange(attempts)
    targets = np.column_stack((10 - predicted, predicted))
    tables = np.tile([[5, 0], [0, 5]], (attempts, 1, 1))
    tables[usable:, 1] = [5, 0]
    monkeypatch.setattr("calibration_benchmark.binary._binary_bootstrap_counts",
                        lambda *args, **kwargs: (targets, tables))
    options = {} if policy is None else {"bootstrap_invalid": policy}
    fit = estimate_prevalence([6, 4], [[4, 1], [1, 4]], method=method, strength=0.,
                              n_bootstrap=attempts, rng=9, **options)
    assert fit.estimate == pytest.approx(1 / 3)
    assert fit.diagnostics["draws_usable"] == usable
    assert fit.diagnostics["minimum_usable"] == minimum
    assert fit.diagnostics["draws_invalid"] == attempts - usable
    assert fit.settings["bootstrap_invalid"] == (policy or "min_80pct")
    if available:
        _assert_interval(fit, np.quantile(predicted[:usable] / 10, [.025, .975]))
        assert fit.status == ("ok" if attempts == usable else "bootstrap_partial")
    else:
        assert fit.status == "bootstrap_incomplete"
        assert np.isnan([fit.ci_lower, fit.ci_upper]).all()


@pytest.mark.parametrize("design", ["random", "stratified"])
@pytest.mark.parametrize("method", ["constrained_bootstrap", "shrinkage_bootstrap"])
def test_default_partial_interval_matches_finite_draw_quantiles(design, method):
    # A small gap tolerance makes some resamples unusable even after shrinkage.
    options = dict(n_bootstrap=200, rng=107, calibration_design=design,
                   method=method, strength=1., tol=.05)
    counts = ([6, 4], [[5, 5], [3, 7]])
    fit = estimate_prevalence(*counts, **options)
    legacy = estimate_prevalence(*counts, **options, bootstrap_invalid="omit")
    strict = estimate_prevalence(*counts, **options, bootstrap_invalid="fail")
    assert fit.settings["bootstrap_invalid"] == "min_80pct"
    assert fit.diagnostics["minimum_usable"] == 160
    assert fit.status == legacy.status == "bootstrap_partial"
    assert (fit.ci_lower, fit.ci_upper) == (legacy.ci_lower, legacy.ci_upper)
    assert fit.estimate == strict.estimate
    assert strict.status == "bootstrap_incomplete"


def test_invalid_bootstrap_policy_and_interval_combination():
    with pytest.raises(ValueError, match="bootstrap_invalid"):
        estimate_prevalence(V, C, bootstrap_invalid="unknown")
    with pytest.raises(ValueError, match="requires a percentile"):
        estimate_prevalence(V, C, interval="asymptotic", bootstrap_invalid="min_80pct")


@pytest.mark.parametrize("target", [[95, 5], [10, 90], [78, 22]])
def test_asymptotic_interval_projects_raw_wald_endpoints(target):
    calibration = [[90, 10], [30, 70]]
    raw = estimate_prevalence(target, calibration, method="corrected_count")
    projected = estimate_prevalence(target, calibration, interval="asymptotic")
    assert projected.estimate == pytest.approx(np.clip(raw.estimate, 0, 1))
    _assert_interval(projected, np.clip([raw.ci_lower, raw.ci_upper], 0, 1))


def test_mle_is_saturated_joint_likelihood_maximum():
    columns = C.sum(axis=0)
    joint_mle = (C / columns) * ((V + columns) / (V.sum() + C.sum()))
    # The likelihood is concave in the joint cell probabilities. Equal
    # derivatives on the simplex certify this positive interior maximum.
    gradient = C / joint_mle + V / joint_mle.sum(axis=0)
    np.testing.assert_allclose(gradient, V.sum() + C.sum())
    result = estimate_prevalence(V, C, method="mle")
    assert result.estimate == pytest.approx(joint_mle[1].sum())


def test_mle_variance_matches_influence_function_calculation():
    columns = C.sum(axis=0)
    b = C[1] / columns
    q = (V + columns) / (V.sum() + C.sum())
    joint_mle = (C / columns) * q
    p = b @ q
    target_contribution = np.sum(q * (b - p) ** 2) / (V.sum() + C.sum())
    residual_variance = sum(
        joint_mle[i, j] * (i - b[j]) ** 2 for i in range(2) for j in range(2)
    ) / C.sum()
    se = np.sqrt(target_contribution + residual_variance)
    result = estimate_prevalence(V, C, method="mle")
    _assert_interval(result, (p - norm.ppf(0.975) * se, p + norm.ppf(0.975) * se))


def test_mle_empty_predicted_column_reports_nonunique():
    result = estimate_prevalence([4, 1], [[3, 0], [2, 0]], method="mle")
    assert result.status != "ok"
    assert np.isnan(result.estimate)
    assert np.isnan(result.ci_lower) and np.isnan(result.ci_upper)


def test_mle_column_absent_in_both_samples_can_be_ignored():
    result = estimate_prevalence([5, 0], [[3, 0], [2, 0]], method="mle")
    assert result.estimate == pytest.approx(0.4)
    assert np.isfinite(result.ci_lower) and np.isfinite(result.ci_upper)


def test_mle_missing_true_class_retains_boundary_plugin_behavior():
    result = estimate_prevalence([4, 1], [[3, 2], [0, 0]], method="mle")
    assert result.estimate == 0.0
    assert result.ci_lower == result.ci_upper == 0.0


def test_ppi_matches_observation_level_residuals():
    residuals = np.concatenate([
        np.repeat(i - j, C[i, j]) for i in range(2) for j in range(2)
    ])
    target = np.repeat([0, 1], V)
    point = target.mean() + residuals.mean()
    se = np.sqrt(target.var(ddof=0) / len(target) + residuals.var(ddof=0) / len(residuals))
    result = estimate_prevalence(V, C, method="ppi")
    assert result.estimate == pytest.approx(point)
    _assert_interval(result, (point - norm.ppf(0.975) * se, point + norm.ppf(0.975) * se))


def test_ppi_can_exceed_unit_interval():
    result = estimate_prevalence([0, 10], [[0, 0], [5, 0]], method="ppi")
    assert result.estimate == 2.0
    assert result.ci_lower == result.ci_upper == 2.0


def test_moment_propagation_concentrates_at_large_sample_correction():
    result = estimate_prevalence([780_000, 220_000], [[900_000, 100_000], [300_000, 700_000]],
                      method="moment_propagation", n_draws=2000, rng=921)
    assert result.estimate == pytest.approx(0.2, abs=0.002)
    assert 0 <= result.ci_lower < result.ci_upper <= 1
    assert result.ci_upper - result.ci_lower < 0.01


@pytest.mark.parametrize("method", ["classify_count", "corrected_count", "mle", "ppi", "labels"])
def test_higher_confidence_widens_intervals(method):
    low = estimate_prevalence(V, C, method=method, confidence_level=0.80)
    high = estimate_prevalence(V, C, method=method, confidence_level=0.99)
    assert low.estimate == high.estimate
    assert high.ci_lower < low.ci_lower < low.ci_upper < high.ci_upper


@pytest.mark.parametrize("method", ["constrained_bootstrap", "shrinkage_bootstrap", "moment_propagation"])
def test_random_methods_are_reproducible_for_seed_and_generator(method):
    options = dict(method=method, n_bootstrap=200, n_draws=300)
    a = estimate_prevalence(V, C, rng=2026, **options)
    b = estimate_prevalence(V, C, rng=2026, **options)
    g = estimate_prevalence(V, C, rng=np.random.default_rng(2026), **options)
    for result in [b, g]:
        assert result.estimate == a.estimate
        assert result.ci_lower == a.ci_lower
        assert result.ci_upper == a.ci_upper


def test_estimation_does_not_mutate_inputs_or_global_random_state():
    target, calibration = V.copy(), C.copy()
    target.flags.writeable = calibration.flags.writeable = False
    state = np.random.get_state()
    estimate_prevalence(target, calibration, method="shrinkage_bootstrap", n_bootstrap=100, rng=29)
    after = np.random.get_state()
    assert_array_equal(target, V)
    assert_array_equal(calibration, C)
    assert state[0] == after[0]
    assert_array_equal(state[1], after[1])
    assert state[2:] == after[2:]


def test_integral_float_counts_equal_integer_counts():
    integer = estimate_prevalence(V, C, method="mle")
    floating = estimate_prevalence(V.astype(float), C.astype(float), method="mle")
    assert floating.estimate == integer.estimate
    _assert_interval(floating, (integer.ci_lower, integer.ci_upper))


BAD_TARGETS = [
    [], [1], [1, 2, 3], [[1, 2]], [[1], [2]], 1, [0, 0], [-1, 3],
    [0.5, 1.5], [np.nan, 1], [np.inf, 1], [True, False], [1 + 0j, 2],
    ["1", "2"], [1, True], [2**53, 1], [2**53 - 1, 1],
]


@pytest.mark.parametrize("target", BAD_TARGETS)
def test_invalid_target_counts_rejected(target):
    with pytest.raises((TypeError, ValueError)):
        estimate_prevalence(target, method="classify_count")


BAD_CALIBRATION = [
    None, [], [[1, 2]], [[1], [2]], [1, 2], [[[1, 2], [3, 4]]],
    [[0, 0], [0, 0]], [[1, -1], [2, 3]], [[1.5, 2], [3, 4]],
    [[np.nan, 2], [3, 4]], [[np.inf, 2], [3, 4]],
    [[True, False], [False, True]], [[1 + 0j, 2], [3, 4]],
    [["1", "2"], ["3", "4"]], [[1, True], [3, 4]], [[2**53, 1], [1, 1]],
    [[2**53 - 1, 1], [0, 0]],
]


@pytest.mark.parametrize("calibration", BAD_CALIBRATION)
def test_invalid_calibration_counts_rejected(calibration):
    with pytest.raises((TypeError, ValueError)):
        estimate_prevalence(V, calibration)


@pytest.mark.parametrize("method", ["E0", "E1", "unknown", "", None, 3])
def test_ambiguous_or_unknown_method_names_rejected(method):
    with pytest.raises((TypeError, ValueError)):
        estimate_prevalence(V, C, method=method)


@pytest.mark.parametrize("design", ["fixed", "", None, [], True])
def test_unknown_calibration_design_is_rejected(design):
    with pytest.raises((TypeError, ValueError, NotImplementedError)):
        estimate_prevalence(V, C, calibration_design=design)


@pytest.mark.parametrize("confidence", [0, 1, -0.1, 1.1, np.nan, np.inf, True, "0.95"])
def test_invalid_confidence_rejected(confidence):
    with pytest.raises((TypeError, ValueError)):
        estimate_prevalence(V, C, method="mle", confidence_level=confidence)


@pytest.mark.parametrize("method,option", [
    ("constrained_bootstrap", "n_bootstrap"), ("moment_propagation", "n_draws"),
])
@pytest.mark.parametrize("value", [0, 1, -1, 2.5, True, np.nan, "10"])
def test_invalid_monte_carlo_budgets_rejected(method, option, value):
    with pytest.raises((TypeError, ValueError)):
        estimate_prevalence(V, C, method=method, **{option: value})


@pytest.mark.parametrize("option,value", [
    ("strength", -1), ("strength", np.nan), ("strength", np.inf),
    ("anchor_epsilon", -0.1), ("anchor_epsilon", 0), ("anchor_epsilon", 0.5),
    ("anchor_epsilon", 1),
    ("anchor_epsilon", np.nan),
])
def test_invalid_shrinkage_options_rejected(option, value):
    with pytest.raises((TypeError, ValueError)):
        estimate_prevalence(V, C, method="shrinkage_bootstrap", **{option: value})


@pytest.mark.parametrize("prior", [(0, 1), (-1, 1), (np.nan, 1), (np.inf, 1), (1,), (1, 2, 3)])
def test_invalid_component_priors_rejected(prior):
    with pytest.raises((TypeError, ValueError)):
        estimate_prevalence(V, C, method="moment_propagation", component_prior=prior)


@pytest.mark.parametrize("tol", [-1, np.nan, np.inf])
def test_invalid_identifiability_tolerance_rejected(tol):
    with pytest.raises((TypeError, ValueError)):
        estimate_prevalence(V, C, tol=tol)


@pytest.mark.parametrize("interval", ["unknown", "wald", True])
def test_incompatible_interval_rejected(interval):
    with pytest.raises((TypeError, ValueError)):
        estimate_prevalence(V, C, method="moment_propagation", interval=interval)


def test_zero_shrinkage_matches_unsmoothed_bootstrap():
    options = dict(n_bootstrap=200, rng=30)
    unsmoothed = estimate_prevalence(V, C, method="constrained_bootstrap", **options)
    zero_strength = estimate_prevalence(V, C, method="shrinkage_bootstrap", strength=0, **options)
    assert zero_strength.estimate == unsmoothed.estimate
    _assert_interval(zero_strength, (unsmoothed.ci_lower, unsmoothed.ci_upper))


@pytest.mark.parametrize("method,interval", [
    ("classify_count", "clopper_pearson"), ("labels", "clopper_pearson"),
    ("corrected_count", "wald"), ("mle", "wald"), ("ppi", "wald"),
    ("constrained_bootstrap", "percentile"), ("shrinkage_bootstrap", "percentile"),
    ("moment_propagation", "component"),
])
def test_explicit_default_interval_equals_auto(method, interval):
    options = dict(method=method, n_bootstrap=100, n_draws=200, rng=45)
    automatic = estimate_prevalence(V, C, **options)
    explicit = estimate_prevalence(V, C, interval=interval, **options)
    assert explicit.estimate == automatic.estimate
    _assert_interval(explicit, (automatic.ci_lower, automatic.ci_upper))


@pytest.mark.parametrize("seed", [-1, True, 1.5, "12", np.random.RandomState(1)])
def test_unsupported_random_state_rejected(seed):
    with pytest.raises((TypeError, ValueError)):
        estimate_prevalence(V, C, rng=seed)


def test_generator_is_consumed_in_place():
    rng = np.random.default_rng(200)
    initial = rng.bit_generator.state
    estimate_prevalence(V, C, rng=rng, n_bootstrap=30)
    assert rng.bit_generator.state != initial


def test_component_failures_are_not_silently_discarded():
    result = estimate_prevalence(V, C, method="moment_propagation", n_draws=100, tol=0.99, rng=32)
    assert result.status != "ok"
    assert np.isnan(result.estimate)
    assert np.isnan(result.ci_lower) and np.isnan(result.ci_upper)
    assert result.diagnostics["draws_requested"] == 100
    assert result.diagnostics["draws_usable"] == 0


def test_interval_none_does_not_hide_statistical_failure():
    result = estimate_prevalence(V, [[5, 5], [5, 5]], interval=None)
    assert result.status == "nonidentifiable"
    assert np.isnan(result.estimate)
    assert result.ci_lower is None and result.ci_upper is None
