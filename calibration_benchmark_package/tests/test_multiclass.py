"""Research-source regression values and contracts for the separate K-class API."""
from pathlib import Path
import json
import numpy as np
import pytest
from calibration_benchmark.multiclass import estimate_prevalence
from calibration_benchmark import multiclass


def research_counts(k):
    target = np.arange(30, 30 + k) * 3
    calibration = np.eye(k, dtype=int) * 120 + np.ones((k, k), int) * 2
    calibration[0, 1], calibration[-1, 0] = 10, 12
    return target, calibration


class RecordedBootstrap(np.random.Generator):
    """Replay the target and calibration multinomial calls from the K=20 reference."""

    def __init__(self, target, calibration, draws):
        super().__init__(np.random.PCG64(3245))
        self.requests = [
            (target, np.asarray(draws["target"])),
            (calibration.ravel(), np.asarray(draws["calibration"]).reshape(-1, calibration.size)),
        ]

    def multinomial(self, n, pvals, size=None):
        assert self.requests, "unexpected extra multinomial draw"
        observed, samples = self.requests.pop(0)
        assert n == observed.sum() and size == len(samples)
        np.testing.assert_array_equal(pvals, observed / n)
        return samples.copy()


@pytest.mark.parametrize("k", [5, 20])
@pytest.mark.parametrize("population", ["matched", "label_shift"])
def test_paper_reference_points_and_bounds(k, population):
    # Frozen directly from the pinned standalone implementations. Compare
    # both ends of the ordered vector to detect class orientation errors.
    path = Path(__file__).with_name("multiclass_reference.json")
    reference = json.loads(path.read_text())
    expected = reference[f"{k}:{population}"]
    target, calibration = research_counts(k)
    for method, ends in expected.items():
        # NumPy versions can generate different multinomial samples from the same seed.
        # These 12 paired draws were recorded from group revision 8eb3c4d with NumPy
        # 2.4.6 and seed 3245. Both K=20 group programs share them across these methods.
        rng = 3245
        if k == 20 and method in ("CCC", "Shrinkage-CCC", "MLE"):
            rng = RecordedBootstrap(target, calibration, reference["k20_bootstrap_draws"])
        fit = estimate_prevalence(target, calibration, method=method, population=population,
                                  n_bootstrap=12, n_draws=16, rng=rng)
        if isinstance(rng, RecordedBootstrap):
            assert not rng.requests, "estimator did not use both sets of reference draws"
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


def test_empty_rows_ppi_and_strict_draw_acceptance(monkeypatch):
    v, c = [20, 0, 0], [[1,9,0], [0,1,0], [0,0,1]]
    raw = estimate_prevalence(v,c,method="PPI",protocol="k20")
    projected = estimate_prevalence(v,c,method="PPI",protocol="paper",rng=7,n_bootstrap=10)
    assert min(raw.ci_lower) < 0 and min(projected.ci_lower) >= 0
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


@pytest.mark.parametrize("v,c,kwargs", [
    ([1], [[1]], {}), ([1,1,0], [[1]], {}), ([2,True,1], np.eye(3), {}),
    ([2,2], None, {}), ([1,2], np.eye(2), {"method":"bad"}),
    ([1,2], np.eye(2), {"population":"other"}), ([1,2], np.eye(2), {"protocol":"other"}),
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
