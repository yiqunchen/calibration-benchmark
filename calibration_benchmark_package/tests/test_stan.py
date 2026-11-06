"""Stan backend contracts, source comparisons, and real-sampler checks."""
import ast
import hashlib
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from calibration_benchmark import estimate_prevalence
from calibration_benchmark import _stan


V = np.array([70, 30])
C = np.array([[36, 5], [2, 7]])
PRIOR = (1.,) * 6


class FakeFit:
    column_names = ("p[1]", "p[2]", "M[1,2]", "M[2,2]", "q[2]")

    def __init__(self, retained=8, chains=2):
        pi = np.arange(retained * chains).reshape(retained, chains) / (retained*chains*5) + .1
        self.cube = np.stack((1-pi, pi, pi*.2, .9-pi*.1,
                              (1-pi)*pi*.2 + pi*(.9-pi*.1)), axis=-1)
        energy = np.tile(np.resize([0., 1.], retained)[:, None], (1, chains))
        self.methods = {"energy__": energy, "divergent__": np.zeros_like(energy),
                        "treedepth__": np.full_like(energy, 4)}

    def stan_variable(self, name):
        assert name == "p"
        return self.cube[:, :, :2].transpose(1, 0, 2).reshape(-1, 2)

    def draws(self):
        return self.cube

    def method_variables(self):
        return self.methods


@pytest.fixture
def fake_backend(monkeypatch, tmp_path):
    summary = pd.DataFrame({"r_hat": [1.] * 4, "ess_bulk": [500.] * 4,
                            "ess_tail": [450.] * 4, "mcse_mean": [.001] * 4},
                           index=["pi", "f", "t", "q"])
    calls = []
    builds = []
    recorded = []

    def summarize(posterior, **kwargs):
        recorded.append((posterior, kwargs))
        return summary.copy()

    class Model:
        def __init__(self, stan_file):
            builds.append(stan_file)

        def sample(self, **kwargs):
            calls.append(kwargs)
            retained = (kwargs["iter_sampling"] + kwargs["thin"] - 1) // kwargs["thin"]
            return FakeFit(retained, kwargs["chains"])

    cmdstanpy = SimpleNamespace(CmdStanModel=Model,
                               cmdstan_path=lambda: str(tmp_path / "toolchain"),
                               cmdstan_version=lambda: (2, 35))
    arviz = SimpleNamespace(summary=summarize)
    monkeypatch.setattr(_stan, "_optional_dependencies", lambda: (cmdstanpy, arviz))
    _stan._cached_model.cache_clear()
    yield SimpleNamespace(summary=summary, calls=calls, builds=builds, recorded=recorded,
                          cmdstanpy=cmdstanpy, arviz=arviz)
    _stan._cached_model.cache_clear()


def test_stan_source_is_literal_original_random_calibration_model(research_repository):
    archived_model = (research_repository / "binary-random-calibration" / "results"
                      / "full_20260922T011446_433534Z" / "random_calibration.stan")
    assert _stan._STAN_CODE == archived_model.read_text(encoding="utf-8")


def test_prior_and_count_data_orientation():
    assert _stan._stan_data(V, C, PRIOR) == {
        "K": 2, "V": [70, 30], "C": [[36, 5], [2, 7]],
        "alpha_p": [1., 1.], "eta_M": [[1., 1.], [1., 1.]],
    }
    assert _stan._stan_data(V, C, (2., 3., 4., 5., 6., 7.)) == {
        "K": 2, "V": [70, 30], "C": [[36, 5], [2, 7]],
        "alpha_p": [3., 2.], "eta_M": [[5., 4.], [7., 6.]],
    }


@pytest.mark.parametrize("target,calibration", [
    (np.array([2**31-1, 1]), C), (V, np.array([[2**31-1, 0], [0, 1]])),
])
def test_stan_rejects_int32_total_overflow(target, calibration):
    with pytest.raises(ValueError, match=r"2\*\*31"):
        _stan._stan_data(target, calibration, PRIOR)


def test_stan_dispatch_preserves_source_sampling_settings_and_seed(fake_backend, tmp_path):
    result = estimate_prevalence(V, C, method="bayes_shrinkage", bayes_backend="stan",
                                 stan_directory=tmp_path, iterations=19, burn_in=4,
                                 thin=2, chains=2, rng=321)
    call = fake_backend.calls[0]
    assert call["data"]["eta_M"] == [[19., 1.], [1., 19.]]
    assert {key: call[key] for key in (
        "chains", "parallel_chains", "threads_per_chain", "chain_ids", "seed",
        "iter_warmup", "iter_sampling", "thin", "adapt_delta", "max_treedepth",
        "metric", "inits", "save_warmup", "sig_figs", "refresh",
    )} == dict(chains=2, parallel_chains=2, threads_per_chain=1, chain_ids=[1, 2],
              seed=321, iter_warmup=4, iter_sampling=15, thin=2, adapt_delta=.9,
              max_treedepth=10, metric="diag_e", inits=2., save_warmup=False,
              sig_figs=18, refresh=100)
    expected = FakeFit().cube[:, :, 1]
    assert result.estimate == pytest.approx(expected.mean())
    assert [result.ci_lower, result.ci_upper] == pytest.approx(np.quantile(expected, [.025, .975]))
    assert result.settings["bayes_backend"] == "stan"
    assert result.settings["stan_seed"] == 321
    assert result.diagnostics["draws_requested"] == result.diagnostics["draws_usable"] == 16
    assert result.diagnostics["diagnostics_ok"]
    assert result.status == "ok"
    assert Path(result.diagnostics["output_dir"], "parameter_summary.csv").is_file()
    assert fake_backend.recorded[0][1] == {"kind": "diagnostics", "round_to": "none"}
    assert np.array_equal(fake_backend.recorded[0][0]["pi"], expected.T)


def test_generative_seed_is_local_and_repeatable(fake_backend, tmp_path):
    state = np.random.get_state()
    a = estimate_prevalence(V, C, method="bayes_weak", bayes_backend="stan",
                           stan_directory=tmp_path, rng=np.random.default_rng(431))
    b = estimate_prevalence(V, C, method="bayes_weak", bayes_backend="stan",
                           stan_directory=tmp_path, rng=np.random.default_rng(431), interval=None)
    assert a.settings["stan_seed"] == b.settings["stan_seed"]
    assert b.ci_lower is b.ci_upper is None
    after = np.random.get_state()
    assert np.array_equal(state[1], after[1]) and state[2:] == after[2:]


def test_model_cache_and_independent_run_directories(fake_backend, tmp_path):
    results = [estimate_prevalence(V, C, method="bayes_weak", bayes_backend="stan",
                                   stan_directory=tmp_path, rng=12) for _ in range(2)]
    assert len(fake_backend.builds) == 1
    source = Path(fake_backend.builds[0])
    digest = hashlib.sha256(_stan._STAN_CODE.encode()).hexdigest()
    assert digest in source.name and source.read_text() == _stan._STAN_CODE
    assert results[0].diagnostics["output_dir"] != results[1].diagnostics["output_dir"]


@pytest.mark.parametrize("options,match", [
    ({"stan_adapt_delta": 1}, "stan_adapt_delta"),
    ({"stan_max_treedepth": 0}, "stan_max_treedepth"),
    ({"stan_max_treedepth": 5, "bayes_backend": "gibbs"}, "require the Stan backend"),
    ({"bayes_backend": []}, "bayes_backend"),
    ({"bayes_backend": "other"}, "bayes_backend"),
    ({"bayes_backend": "gibbs", "stan_directory": "somewhere"}, "only valid"),
    ({"method": "ppi", "bayes_backend": "stan", "stan_directory": "somewhere"}, "only valid"),
    ({"method": "ppi", "stan_directory": "somewhere"}, "only valid"),
    ({"bayes_backend": "stan", "stan_directory": "somewhere", "rng": 2**32}, "Stan rng seed"),
])
def test_dispatch_rejects_invalid_backend_combinations_before_io(options, match):
    with pytest.raises(ValueError, match=match):
        estimate_prevalence(V, C, **({"method": "bayes_weak"} | options))


@pytest.mark.parametrize("directory", ["", 3, False])
def test_invalid_directory_type(fake_backend, directory):
    with pytest.raises(TypeError, match="nonempty directory"):
        _stan._prepare_model(directory, fake_backend.cmdstanpy)


def test_directory_file_is_not_overwritten(fake_backend, tmp_path):
    path = tmp_path / "file"
    path.write_text("keep")
    with pytest.raises(NotADirectoryError):
        _stan._prepare_model(path, fake_backend.cmdstanpy)
    assert path.read_text() == "keep"


def test_source_mismatch_and_symlink_are_refused(fake_backend, tmp_path):
    _stan._prepare_model(tmp_path, fake_backend.cmdstanpy)
    path = Path(fake_backend.builds[0])
    path.write_text("keep")
    with pytest.raises(FileExistsError, match="overwrite"):
        _stan._prepare_model(tmp_path, fake_backend.cmdstanpy)
    assert path.read_text() == "keep"
    path.unlink()
    destination = tmp_path / "other"
    destination.write_text(_stan._STAN_CODE)
    path.symlink_to(destination)
    with pytest.raises(FileExistsError, match="symlink"):
        _stan._prepare_model(tmp_path, fake_backend.cmdstanpy)


def test_cmdstan_not_configured_has_useful_error(fake_backend, tmp_path):
    def missing():
        raise ValueError("No CmdStan")
    fake_backend.cmdstanpy.cmdstan_path = missing
    with pytest.raises(RuntimeError, match="Configure CMDSTAN"):
        _stan._prepare_model(tmp_path / "unused", fake_backend.cmdstanpy)
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("missing", ["cmdstanpy", "arviz"])
def test_optional_dependency_error_is_actionable(monkeypatch, tmp_path, missing):
    def imported(name):
        if name == missing:
            raise ImportError("missing optional package")
        return SimpleNamespace()
    monkeypatch.setattr(_stan.importlib, "import_module", imported)
    with pytest.raises(ImportError, match=r"\[stan\].*CmdStan"):
        estimate_prevalence(V, C, method="bayes_weak", bayes_backend="stan",
                            stan_directory=tmp_path / "unused")
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("column,value,flag", [
    ("r_hat", 1.01, "rhat"), ("ess_bulk", 399., "bulk_ess"),
    ("ess_tail", 399., "tail_ess"), ("r_hat", np.nan, "nonfinite_diagnostics"),
    ("mcse_mean", np.nan, "nonfinite_diagnostics"),
])
def test_source_rank_diagnostic_thresholds(fake_backend, tmp_path, column, value, flag):
    fake_backend.summary.loc["f", column] = value
    result = estimate_prevalence(V, C, method="bayes_weak", bayes_backend="stan",
                                 stan_directory=tmp_path)
    assert result.status == "sampler_diagnostic_flag"
    assert flag in result.diagnostics["flags"]
    assert not result.diagnostics["parameters"]["f"]["diagnostic_ok"]


@pytest.mark.parametrize("problem,flag", [("divergence", "divergence"),
                                        ("treedepth", "treedepth"),
                                        ("low_energy", "bfmi"),
                                        ("constant_energy", "nonfinite_diagnostics")])
def test_sampler_specific_diagnostic_flags(fake_backend, tmp_path, problem, flag):
    fit = FakeFit(retained=30)
    if problem == "divergence":
        fit.methods["divergent__"][0, 0] = 1
    elif problem == "treedepth":
        fit.methods["treedepth__"][0, 0] = 10
    elif problem == "low_energy":
        fit.methods["energy__"][:, 0] = np.arange(30)
    else:
        fit.methods["energy__"][:, 0] = 1
    _, diagnostics = _stan._summarize_fit(fit, fake_backend.arviz, chains=2, retained=30,
                                          probs=(.025, .975), directory=tmp_path)
    assert flag in diagnostics["flags"] and not diagnostics["diagnostics_ok"]


@pytest.mark.parametrize("problem,match", [
    ("shape", "draw cube"), ("probability", "prevalence draws"),
    ("missing_column", "parameter columns"), ("nan_parameter", "parameter draws"),
    ("diagnostic_column", "diagnostic columns"), ("sampler_shape", "sampler diagnostics"),
])
def test_invalid_fit_output_fails_explicitly(fake_backend, tmp_path, problem, match):
    fit = FakeFit()
    if problem == "shape":
        fit.cube = np.concatenate([fit.cube, fit.cube[:, :, :1]], axis=2)
    elif problem == "probability":
        fit.cube[0, 0, 1] = -1
    elif problem == "missing_column":
        fit.column_names = (*fit.column_names[:-1], "wrong")
    elif problem == "nan_parameter":
        fit.cube[0, 0, 2] = np.nan
    elif problem == "diagnostic_column":
        fake_backend.summary.drop(columns="r_hat", inplace=True)
    else:
        fit.methods["energy__"] = np.ones(8)
    with pytest.raises(RuntimeError, match=match):
        _stan._summarize_fit(fit, fake_backend.arviz, chains=2, retained=8,
                             probs=(.025, .975), directory=tmp_path)


def test_diagnostics_and_results_match_original_binary_source(
    fake_backend, monkeypatch, tmp_path, research_repository,
):
    tree = ast.parse((research_repository / "binary-random-calibration/binary_core.py").read_text())
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "sample_bayes")
    namespace = {"np": np, "time": time,
                 "original": SimpleNamespace(ETA_SHRINK=np.array([[19., 1.], [1., 19.]]))}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "<original sample_bayes>",
                 "exec"), namespace)
    monkeypatch.setitem(sys.modules, "arviz", fake_backend.arviz)
    model = fake_backend.cmdstanpy.CmdStanModel(stan_file="fake")
    original, diagnostics = namespace["sample_bayes"](
        model, "E4", V, C, 37, tmp_path / "original",
        {"chains": 2, "warmup": 4, "draws": 8, "adapt_delta": .9})
    result = estimate_prevalence(V, C, method="bayes_weak", bayes_backend="stan",
                                 stan_directory=tmp_path / "package", iterations=12,
                                 burn_in=4, chains=2, rng=37)
    assert result.estimate == pytest.approx(original["estimate"][1])
    assert result.ci_lower == pytest.approx(original["ci_low"][1])
    assert result.ci_upper == pytest.approx(original["ci_high"][1])
    assert result.status == original["status"]
    for key, value in diagnostics.items():
        if key not in {"output_dir", "sampling_seconds", "total_seconds"}:
            actual = result.diagnostics[key]
            assert actual == pytest.approx(value) if isinstance(value, float) else actual == value
    assert fake_backend.calls[0]["data"] == fake_backend.calls[1]["data"]


def test_default_stan_caches_model_and_discards_temporary_csvs(fake_backend, tmp_path, monkeypatch):
    monkeypatch.setattr(_stan, "user_cache_path", lambda _: tmp_path)
    result = estimate_prevalence(V, C, method="bayes_weak", rng=12)
    assert result.settings["bayes_backend"] == "stan"
    assert result.diagnostics["output_dir"] is None
    assert result.diagnostics["diagnostics_ok"]
    assert Path(fake_backend.builds[0]).parent == tmp_path / "stan"
    assert not Path(fake_backend.calls[0]["output_dir"]).exists()


@pytest.mark.slow
@pytest.mark.parametrize("method,mean,interval", [
    ("bayes_weak", .3341675200134809, [.14687119347697614, .555650718005813]),
    ("bayes_shrinkage", .3240870850821976, [.15291021421285117, .5217368171757861]),
])
def test_real_default_stan_matches_exact_posterior(installed_cmdstan, tmp_path_factory,
                                                   method, mean, interval):
    # Independent analytic mixture values are derived in test_bayes.py.
    output = tmp_path_factory.getbasetemp() / "real-stan"
    fit = estimate_prevalence([7, 3], [[8, 2], [1, 4]], method=method,
                              stan_directory=output, rng=612)
    assert fit.settings["bayes_backend"] == "stan"
    assert fit.diagnostics["diagnostics_ok"], fit.diagnostics["flags"]
    assert fit.estimate == pytest.approx(mean, abs=.006)
    np.testing.assert_allclose([fit.ci_lower, fit.ci_upper], interval, rtol=0, atol=.015)
    assert Path(fit.diagnostics["output_dir"], "parameter_summary.csv").exists()


def test_custom_stan_controls_set_sampler_and_diagnostic_threshold(fake_backend, tmp_path):
    fit = estimate_prevalence(V, C, method="bayes_weak", stan_directory=tmp_path,
                              stan_adapt_delta=.95, stan_max_treedepth=4,
                              iterations=40, burn_in=10, chains=2)
    call, = fake_backend.calls
    assert fit.settings["adapt_delta"] == call["adapt_delta"] == .95
    assert fit.settings["max_treedepth"] == call["max_treedepth"] == 4
    assert fit.diagnostics["max_treedepth_hits"] == 60
    assert "treedepth" in fit.diagnostics["flags"]
