"""K=5 Stan fit isolation, sampler warnings, and per-class convergence checks."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import xarray as xr

from calibration_benchmark import _multiclass_stan, multiclass


@pytest.fixture
def backend(monkeypatch):
    draws = np.full((2, 4, 5), .2)
    posterior = xr.Dataset({"p": (("chain", "draw", "class"), draws)})
    fit = SimpleNamespace(draws_xr=Mock(return_value=posterior),
                          divergences=[0, 0], max_treedepths=[0, 0])
    model = SimpleNamespace(sample=Mock(return_value=fit))
    arviz = SimpleNamespace(
        rhat=Mock(return_value=xr.Dataset({"p": ("class", [1.] * 5)})),
        ess=Mock(return_value=xr.Dataset({"p": ("class", [400.] * 5)})),
    )
    monkeypatch.setattr(_multiclass_stan._stan, "_optional_dependencies", lambda: (None, arviz))
    monkeypatch.setattr(_multiclass_stan, "_model", lambda *args: model)
    return SimpleNamespace(fit=fit, model=model, arviz=arviz)


def estimate(**kwargs):
    options = dict(method="bayes_weak", chains=2, burn_in=2, iterations=6, rng=73)
    options.update(kwargs)
    return multiclass.estimate_prevalence([10] * 5, np.eye(5, dtype=int), **options)


@pytest.mark.parametrize("rhat,ess,expected_status", [
    (1.0, 400, "ok"),
    (1.01, 400, "sampler_diagnostic_flag"),
    (1.0, 399, "sampler_diagnostic_flag"),
])
def test_missing_sampler_counts_preserve_convergence_decision(backend, rhat, ess, expected_status):
    # The fit exposes divergences but has no tree-depth metadata.
    backend.fit.divergences = [1, 0]
    del backend.fit.max_treedepths
    backend.arviz.rhat.return_value["p"].values[-1] = rhat
    backend.arviz.ess.return_value["p"].values[-1] = ess
    result = estimate()
    assert result.status == expected_status
    assert result.diagnostics["divergences"] == 1
    assert "max_treedepth_hits" not in result.diagnostics
    assert "max_treedepths" in result.diagnostics["warnings"][0]
    if expected_status == "ok":
        np.testing.assert_allclose([result.estimate, result.ci_lower, result.ci_upper], .2)
        assert result.diagnostics["draws_usable"] == 8
    else:
        assert np.isnan([result.estimate, result.ci_lower, result.ci_upper]).all()
        assert result.diagnostics["draws_usable"] == 0
        assert result.diagnostics["failure_reason"] == (
            f"Stan Bayes: RuntimeError: stan_diagnostics_failed: max R_hat={rhat:.8g} "
            f"(required < 1.01); min bulk_ess={ess} (required >= 400)"
        )


@pytest.mark.parametrize("exception_at", ["sample", "draws_xr", "ess"])
def test_unexpected_fit_exception_returns_unavailable_vector(backend, exception_at):
    stage = {"sample": backend.model.sample, "draws_xr": backend.fit.draws_xr,
             "ess": backend.arviz.ess}[exception_at]
    stage.side_effect = KeyError("unavailable")
    result = estimate(method="bayes_shrinkage", population="label_shift")
    assert result.status == "sampler_failed"
    assert result.diagnostics["failure_reason"] == "Stan Shrinkage-Bayes: KeyError: 'unavailable'"
    assert np.isnan([result.estimate, result.ci_lower, result.ci_upper]).all()
    assert result.diagnostics["draws_usable"] == 0


@pytest.mark.parametrize("diagnostic,values", [
    ("rhat", [1.] * 4), ("ess", [500., 500., 500., 500., np.nan]),
])
def test_malformed_diagnostics_keep_sampler_warning(backend, diagnostic, values):
    backend.fit.divergences = [1, 2]
    backend.fit.max_treedepths = [3, 1]
    getattr(backend.arviz, diagnostic).return_value = xr.Dataset({"p": ("class", values)})
    result = estimate()
    assert result.status == "sampler_failed"
    assert result.diagnostics["failure_reason"].endswith(
        "Stan prevalence R_hat or bulk_ess is unavailable or nonfinite.")
    assert np.isnan([result.estimate, result.ci_lower, result.ci_upper]).all()
    assert result.diagnostics["warnings"] == ("divergences=3; max_treedepth_hits=4",)


@pytest.mark.parametrize("depth_hits,warnings", [
    ([0, 0], ()), ([0, 2], ("divergences=0; max_treedepth_hits=2",)),
])
def test_sampler_counts_leave_valid_draws_available(backend, depth_hits, warnings):
    backend.fit.max_treedepths = depth_hits
    result = estimate()
    assert result.status == "ok"
    assert result.diagnostics["draws_usable"] == 8
    assert result.diagnostics.get("warnings", ()) == warnings


def test_invalid_draws_keep_warning_from_the_same_fit(backend):
    backend.fit.divergences = [1, 1]
    backend.fit.draws_xr.return_value["p"].values[0, 0, 0] = np.nan
    result = estimate()
    assert result.status == "sampler_failed"
    assert result.diagnostics["failure_reason"].endswith("Stan returned invalid prevalence draws.")
    assert result.diagnostics["warnings"] == ("divergences=2; max_treedepth_hits=0",)
    assert result.diagnostics["draws_usable"] == 0


def test_interrupt_and_model_setup_errors_still_propagate(backend, monkeypatch):
    backend.model.sample.side_effect = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        estimate()
    monkeypatch.setattr(_multiclass_stan, "_model", Mock(side_effect=OSError("compilation failed")))
    with pytest.raises(OSError, match="compilation failed"):
        estimate()
