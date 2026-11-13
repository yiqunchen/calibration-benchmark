"""Research-source regression values and contracts for the separate K-class API."""
from pathlib import Path
import json
import numpy as np
import pytest
from calibration_benchmark.multiclass import estimate_prevalence
from calibration_benchmark import multiclass
from calibration_benchmark.multiclass_simulation import (
    simulate_multiclass, run_multiclass_benchmark, summarize_multiclass,
)


def research_counts(k):
    target = np.arange(30, 30 + k) * 3
    calibration = np.eye(k, dtype=int) * 120 + np.ones((k, k), int) * 2
    calibration[0, 1], calibration[-1, 0] = 10, 12
    return target, calibration


@pytest.mark.parametrize("population", ["matched", "label_shift"])
def test_paper_reference_points_and_bounds(population):
    # Compare both ends of the class vector against the frozen K=5 reference.
    k = 5
    path = Path(__file__).with_name("multiclass_reference.json")
    expected = json.loads(path.read_text())[f"{k}:{population}"]
    target, calibration = research_counts(k)
    for method, ends in expected.items():
        fit = estimate_prevalence(target, calibration, method=method, population=population,
                                  n_bootstrap=12, n_draws=16, rng=3245)
        assert fit.status == "ok" and fit.classes == tuple(range(k))
        np.testing.assert_allclose(np.array([fit.estimate, fit.ci_lower, fit.ci_upper])[:, [0,-1]],
                                   ends, atol=2e-9, rtol=0)


@pytest.mark.parametrize("method", multiclass.METHODS[:7])
def test_other_dimensions_and_interval_suppression(method):
    target, calibration = research_counts(3)
    result = estimate_prevalence(target, calibration, method=method, interval=None,
                                 n_draws=18, rng=32)
    assert result.status == "ok"
    assert sum(result.estimate) == pytest.approx(1.)
    assert result.ci_lower is result.ci_upper is None


def test_sparse_gac_and_shift_mle_fixed_fit_minimum_norm():
    v = [9, 3, 6]
    c = [[3, 0, 0], [3, 0, 0], [0, 0, 0]]
    # Uniform completion for GAC, but the transfer MLE leaves empty rows free.
    for method in ("CCC", "MLE"):
        fit = estimate_prevalence(v, c, method=method, population="label_shift", interval=None)
        assert fit.status == "ok" and fit.estimate[0] == pytest.approx(fit.estimate[1])
        assert sum(fit.estimate) == pytest.approx(1)
    result = estimate_prevalence([2,4,3], [[2,0,0],[1,0,0],[1,0,0]], method="MLE", interval=None)
    np.testing.assert_allclose(result.estimate, [(.5*6+7/3)/13, (.25*6+7/3)/13, (.25*6+7/3)/13])


def test_shift_mle_nonsaturated_multistart():
    from calibration_benchmark._multiclass_shift import mle_estimate, mle_log_likelihood
    v = np.array([2, 98])
    c = np.array([[15,5], [12,8]])
    point, matrix = mle_estimate(v, c, alternating=True)
    # Both empirical prediction rates lie below .98. The joint likelihood
    # moves the second calibration row to its pooled boundary optimum.
    np.testing.assert_allclose(point, [0,1], atol=1e-5)
    assert mle_log_likelihood(v, c, point, matrix) >= (
        mle_log_likelihood(v, c, np.array([0.,1.]), np.array([[.75,.25],[14/120,106/120]]))-1e-7)


@pytest.mark.parametrize("k", [3, 5, 20])
@pytest.mark.parametrize("population", ["matched", "label_shift"])
def test_projected_ppi_point_and_paired_bootstrap(k, population):
    target = np.zeros(k, int)
    target[:3] = [2, 3, 5]
    c = np.zeros((k, k), int)
    c[0, 0], c[0, 1], c[2, 2] = 1, 4, 5
    fit = estimate_prevalence(target, c, method="PPI", population=population,
                              rng=7, n_bootstrap=29, confidence_level=.8)
    assert fit.status == "ok" and fit.interval_kind == "percentile"
    assert fit.diagnostics["draws_usable"] == 29
    # The raw point is (.6, -.1, .5). Moving the negative mass back onto
    # the simplex subtracts .05 from each of the two positive components.
    np.testing.assert_allclose(fit.estimate, np.r_[.55, 0, .45, np.zeros(k - 3)], atol=1e-12)

    rng = np.random.default_rng(7)
    vdraws = rng.multinomial(10, target / 10, size=29)
    cdraws = rng.multinomial(10, c.ravel() / 10, size=29).reshape(-1, k, k)
    raw = (vdraws + cdraws.sum(axis=2) - cdraws.sum(axis=1)) / 10
    # Independent projection by bisection: sum(max(raw - threshold, 0)) = 1.
    projected = []
    for row in raw:
        lo, hi = row.min() - 1, row.max()
        for _ in range(55):
            threshold = (lo + hi) / 2
            if np.maximum(row - threshold, 0).sum() > 1:
                lo = threshold
            else:
                hi = threshold
        projected.append(np.maximum(row - hi, 0))
    np.testing.assert_allclose([fit.ci_lower, fit.ci_upper],
                               np.quantile(projected, [.1, .9], axis=0), atol=1e-12)


@pytest.mark.parametrize("usable", [8, 7])
def test_projected_ppi_percentiles_require_80_percent_of_paired_draws(usable):
    class PartiallyMissingBootstrap(np.random.Generator):
        def multinomial(self, n, pvals, size=None):
            observed = super().multinomial(n, pvals, size).astype(float)
            observed[usable:] = np.nan
            return observed

    target, calibration = research_counts(5)
    fit = estimate_prevalence(target, calibration, method="PPI", n_bootstrap=10,
                              rng=PartiallyMissingBootstrap(np.random.PCG64(7)))
    assert np.isfinite(fit.estimate).all()
    assert fit.diagnostics["draws_usable"] == usable and fit.diagnostics["minimum_usable"] == 8
    if usable == 8:
        assert fit.status == "ok" and np.isfinite(fit.ci_lower).all()
    else:
        assert fit.status == "bootstrap_incomplete"
        assert np.isnan(fit.ci_lower).all() and np.isnan(fit.ci_upper).all()


def test_large_singular_ccc_shares_mass_between_identical_classes():
    k = 12
    c = np.eye(k, dtype=int) * 30
    c[1] = c[0]
    v = np.zeros(k, dtype=int)
    v[0], v[1], v[-1] = 7, 2, 3
    # No row predicts class one. Its irreducible mass is distributed across
    # the other prediction coordinates at the least-squares minimum.
    expected = (v + 2 / (k - 1)) / v.sum()
    expected[0] /= 2
    expected[1] = expected[0]
    fit = estimate_prevalence(v, c, method="CCC", interval=None)
    assert fit.status == "ok"
    np.testing.assert_allclose(fit.estimate, expected, atol=1e-9)


def test_protocol_is_absent_from_fit_settings_and_call_signature():
    target, calibration = research_counts(5)
    fit = estimate_prevalence(target, calibration, method="ppi", interval=None)
    assert "protocol" not in fit.settings
    with pytest.raises(TypeError, match="unexpected keyword argument 'protocol'"):
        estimate_prevalence(target, calibration, method="ppi", protocol="auto")


def test_failed_multiclass_draws(monkeypatch):
    v, c = [20, 0, 0], [[1,9,0], [0,1,0], [0,0,1]]

    def failing(*args):
        raise ArithmeticError("forced numeric failure")
    monkeypatch.setattr(multiclass, "ccc_constrained_correction", failing)
    bmp = estimate_prevalence(v,c,method="BMP",n_draws=10,rng=7)
    assert bmp.status == "component_incomplete" and bmp.diagnostics["draws_usable"] == 0
    successful_fit = multiclass.estimate_ccc
    calls = 0
    def first_only(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls > 1:
            raise ArithmeticError("failed draw")
        return successful_fit(*args, **kwargs)
    monkeypatch.setattr(multiclass, "estimate_ccc", first_only)
    fit = estimate_prevalence(v,c,method="CCC",n_bootstrap=10)
    assert fit.status == "bootstrap_incomplete" and np.isfinite(fit.estimate).all()
    assert np.isnan(fit.ci_lower).all() and calls == 11


def test_shift_study_seeds_aggregation_and_estimands(tmp_path):
    from calibration_benchmark.simulation import save_benchmark
    options = dict(n_target=110,n_calibration=80,n_reps=3,seed=42,
                   calibration_prevalence=[.6,.2,.2],methods=["labels","ppi","classify_count"],
                   method_options={"ppi":{"n_bootstrap":10}})
    p = [.2,.4,.4]
    matrix = np.eye(3)*.7+.1
    study = run_multiclass_benchmark(p,matrix,**options)
    row = study.counts.iloc[1]
    v,c = simulate_multiclass(p,matrix,n_target=110,n_calibration=80,
                              calibration_prevalence=options["calibration_prevalence"],rng=row.data)
    np.testing.assert_array_equal(c, row.calibration_counts)
    replay = estimate_prevalence(v,c,method="ppi",n_bootstrap=10,rng=row.bootstrap)
    actual = study.replicates.query("method == 'ppi' and rep == 1")
    np.testing.assert_allclose(actual.ci_lower,replay.ci_lower)
    summary = summarize_multiclass(study,truth="estimand").set_index("method")
    assert summary.loc["labels","truth"] == "rho_true" and summary.loc["classify_count","truth"] == "q_true"
    assert (summary.valid_points == 3).all()
    assert save_benchmark(study,tmp_path)["diagnostics"].is_file()


@pytest.mark.parametrize("v,c,kwargs", [
    ([1], [[1]], {}), ([1,1,0], [[1]], {}), ([2,True,1], np.eye(3), {}),
    ([2,2], None, {}), ([1,2], np.eye(2), {"method":"bad"}),
    ([1,2], np.eye(2), {"population":"other"}),
    ([1,2], np.eye(2), {"interval":"wald"}), ([1,2], np.eye(2), {"n_bootstrap":1}),
    ([1,2], np.eye(2), {"method":"Shrinkage-CCC","strength":0}),
    ([1,2], np.eye(2), {"stan_adapt_delta":.9}), ([1,2], np.eye(2), {"mle_alternating":True}),
])
def test_invalid_inputs(v,c,kwargs):
    with pytest.raises((ValueError,TypeError)):
        estimate_prevalence(v,c,**kwargs)


@pytest.mark.slow
@pytest.mark.parametrize("population", ["matched", "label_shift"])
def test_real_k_class_stan(population, installed_cmdstan, tmp_path_factory):
    v,c = research_counts(3)
    fit = estimate_prevalence(v,c,method="bayes_shrinkage",population=population,
                              stan_directory=tmp_path_factory.getbasetemp()/"multi-stan",
                              burn_in=500,iterations=1500,rng=777)
    assert fit.status == "ok", fit.diagnostics
    assert len(fit.estimate) == 3 and sum(fit.estimate) == pytest.approx(1.)
    assert fit.diagnostics["draws_usable"] == 4000
    assert all(a<b for a,b in zip(fit.ci_lower,fit.ci_upper))
    assert Path(fit.diagnostics["output_dir"]).is_dir()


def test_nonsingular_mle_retains_true_classes_in_rows():
    c = np.array([[50,3,2],[4,32,5],[1,6,22]])
    p = np.array([.7,.2,.1])
    matrix = c / c.sum(1, keepdims=True)
    # Exact rational target predictions for the specified p and empirical M.
    n = 10 * np.lcm.reduce(c.sum(1))
    v = np.rint(n * (p @ matrix)).astype(int)
    fit = estimate_prevalence(v,c,method="MLE",population="label_shift",interval=None)
    np.testing.assert_allclose(fit.estimate,p,atol=1e-12)


def test_zero_calibration_column_shift_ppi_is_explicit_about_target():
    v, c = [2,8,0], [[3,0,0],[0,2,0],[1,1,0]]
    cc = estimate_prevalence(v, method="CC", confidence_level=.8)
    labels = estimate_prevalence(v,c,method="Labels",population="label_shift")
    assert labels.estimand == "calibration_prevalence" and cc.estimand == "predicted_prevalence"
    assert cc.ci_lower[-1] == cc.estimate[-1] == 0
    assert 0 < cc.ci_upper[-1] < 1
