"""Public contracts, posterior dispatch, and side-effect-free package imports."""
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from calibration_benchmark import BinaryResult, MulticlassResult, estimate_prevalence
from calibration_benchmark._utils import _counts, _positive_int


def test_result_copy_and_frozen_fields():
    result = estimate_prevalence([70, 30], [[36, 5], [2, 7]], method="mle")
    assert isinstance(result, BinaryResult)
    record = result.to_dict()
    record["settings"]["n_target"] = 2
    assert result.settings["n_target"] == 100
    with pytest.raises(FrozenInstanceError):
        result.estimate = 0.1


def multiclass_record(**changes):
    fields = dict(estimate=(.2, .3, .5), ci_lower=None, ci_upper=None,
                  estimand="prevalence", method="future", source_label="future",
                  interval_kind="none", confidence_level=.95, classes=(0, 1, 2))
    fields.update(changes)
    return MulticlassResult(**fields)


def test_multiclass_has_separate_entry_point_and_result():
    from calibration_benchmark import multiclass

    result = multiclass_record(ci_lower=(.1, .2, .4), ci_upper=(.3, .4, .6))
    assert not isinstance(result, BinaryResult)
    assert result.to_dict()["estimate"] == (.2, .3, .5)
    assert multiclass.estimate_prevalence is not estimate_prevalence


@pytest.mark.parametrize("population", ["matched", "label_shift"])
def test_classwise_failure_reasons_preserve_valid_intervals_and_points(population):
    fit = multiclass_record(estimate=(np.nan, .2, .8), ci_lower=(-.1, .8, np.nan),
                            ci_upper=(1.1, .2, .9), settings={"population": population})
    assert fit.interval_available == (True, False, False)
    assert fit.failure_reason == ("nonfinite point estimate", "interval endpoints out of order",
                                  "nonfinite interval endpoint")
    assert fit.ci_lower[0] == -.1 and fit.ci_upper[0] == 1.1
    if population == "label_shift":
        assert np.isnan(fit.ci_lower[1:]).all() and np.isnan(fit.ci_upper[1:]).all()
    else:
        assert fit.ci_lower[1] == .8 and fit.ci_upper[1:] == (.2, .9)
    assert fit.to_dict()["failure_reason"] == fit.failure_reason


def test_point_only_fit_distinguishes_suppressed_intervals_from_failure():
    fit = multiclass_record()
    assert fit.interval_available == (False, False, False)
    assert fit.failure_reason == ("", "", "")
    failed = multiclass_record(estimate=(np.nan,) * 3, status="fit_failed",
                               diagnostics={"failure_reason": "Point fit failed"})
    assert failed.failure_reason == ("Point fit failed",) * 3


@pytest.mark.parametrize("changes", [
    {"classes": (0, 1)}, {"classes": (0, 0, 1)}, {"classes": (0,)},
    {"ci_lower": (.1, .2, .4)}, {"ci_upper": (.3, .4, .6)},
    {"ci_lower": (.1, .2), "ci_upper": (.3, .4)},
])
def test_multiclass_shape_contract(changes):
    with pytest.raises(ValueError):
        multiclass_record(**changes)


def test_import_does_not_create_files_or_mutate_environment(tmp_path):
    code = '''
import json, os, pathlib, sys
before = dict(os.environ)
import calibration_benchmark
assert dict(os.environ) == before
assert list(pathlib.Path.cwd().iterdir()) == []
assert 'matplotlib.pyplot' not in sys.modules
assert 'pandas' not in sys.modules
print(json.dumps(calibration_benchmark.__all__))
'''
    run = subprocess.run([sys.executable, "-c", code], cwd=tmp_path,
                         text=True, capture_output=True, check=True)
    assert "estimate_prevalence" in json.loads(run.stdout)
    assert run.stderr == ""


@pytest.mark.parametrize("method", ["bayes_weak", "bayes_shrinkage"])
def test_public_bayes_dispatch_small_data_exact_mean(method):
    result = estimate_prevalence([7, 3], [[8, 2], [1, 4]], method=method,
                      bayes_backend="gibbs", iterations=4000, burn_in=1000, chains=4, rng=612)
    expected = .3341675200134809 if method == "bayes_weak" else .3240870850821976
    assert result.estimate == pytest.approx(expected, abs=.006)
    assert 0 < result.ci_lower < result.estimate < result.ci_upper < 1
    assert result.diagnostics["draws_requested"] == 12000
    assert result.diagnostics["draws_usable"] == 12000
    assert result.status == "ok"
    assert result.settings["population_model"] == "matched_prevalence"
    assert result.interval_kind == "credible"


def test_short_public_bayes_flags_diagnostics_and_can_disable_bounds():
    result = estimate_prevalence([7, 3], [[8, 2], [1, 4]], method="bayes_weak",
                      bayes_backend="gibbs", iterations=8, burn_in=4, chains=2, interval=None, rng=5)
    assert result.ci_lower is result.ci_upper is None
    assert result.status == "sampler_diagnostic_flag"
    assert result.diagnostics["diagnostic_status"] == "unavailable"
    assert result.diagnostics["draws_requested"] == 8


@pytest.mark.parametrize("method", ["bayes_weak", "bayes_shrinkage"])
@pytest.mark.parametrize("options", [
    {"iterations": 0}, {"iterations": 3.5}, {"iterations": True},
    {"burn_in": -1}, {"burn_in": 4000}, {"thin": 0}, {"thin": 5000},
    {"chains": 1}, {"chains": 2.5}, {"iterations": 1001},
])
def test_public_sampler_settings_validation(method, options):
    with pytest.raises((TypeError, ValueError)):
        estimate_prevalence([7, 3], [[8, 2], [1, 4]], method=method, **options)


@pytest.mark.parametrize("options", [
    {"strength": 0}, {"strength": -2}, {"strength": np.inf},
    {"anchor_epsilon": 0}, {"anchor_epsilon": .5}, {"anchor_epsilon": np.nan},
])
def test_bayesian_shrinkage_requires_proper_prior(options):
    with pytest.raises((TypeError, ValueError)):
        estimate_prevalence([7, 3], [[8, 2], [1, 4]], method="bayes_shrinkage", **options)


def test_numerical_count_limit_uses_total_not_only_cells():
    with pytest.raises(ValueError, match="total"):
        _counts([2**52, 2**52], (2,), "counts")
    assert _counts([2**53-2, 1], (2,), "counts").sum() == 2**53-1
    with pytest.raises(TypeError):
        _positive_int(np.bool_(True), "size")


def test_binary_has_only_one_public_calculation_function():
    import calibration_benchmark
    import calibration_benchmark.binary as binary

    assert binary.__all__ == ["estimate_prevalence", "METHODS"]
    assert calibration_benchmark.estimate_prevalence is binary.estimate_prevalence
    assert not hasattr(calibration_benchmark, "estimate")
    assert not hasattr(binary, "estimate")
    for name in binary.METHODS:
        assert not hasattr(binary, name)
    assert Path(binary.__file__).name == "binary.py"


@pytest.mark.parametrize("target,calibration", [
    (np.ma.array([700, 300], mask=[False, True]), [[360, 50], [25, 65]]),
    ([700, 300], np.ma.array([[360, 50], [25, 65]], mask=[[False, True], [False, False]])),
])
def test_masked_counts_are_rejected(target, calibration):
    with pytest.raises(ValueError, match="masked"):
        estimate_prevalence(target, calibration, method="mle")


@pytest.mark.parametrize("method", ["mle", "ppi", "corrected_count", "classify_count", "labels"])
def test_extreme_valid_confidence_level_has_finite_bounds(method):
    result = estimate_prevalence([700, 300], [[360, 50], [25, 65]], method=method,
                      confidence_level=np.nextafter(1., 0.))
    assert np.isfinite([result.ci_lower, result.ci_upper]).all()
    assert result.ci_lower <= result.estimate <= result.ci_upper


def test_underflowing_prior_is_rejected_before_sampling():
    with pytest.raises(ValueError, match="Beta parameters"):
        estimate_prevalence([7, 3], [[8, 2], [1, 4]], method="bayes_shrinkage",
                 strength=np.nextafter(0., 1.), anchor_epsilon=.05)
