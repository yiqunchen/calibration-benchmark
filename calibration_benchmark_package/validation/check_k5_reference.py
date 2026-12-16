"""Check paired K=5 estimates, intervals and samples for every scenario and sample size.

Use --reference-dir with the two simulation scripts and --output with a JSON
destination. Add --full-resampling for both designs at the default draw budgets.
Add --stan-directory to sample both priors for one cell per design.
Use --all-counts to compare counts and seeds across every replication.
The optional Stan check uses the same compiled model and seeds in both calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import scipy

from calibration_benchmark import _multiclass_stan, _stan, multiclass
from calibration_benchmark.multiclass_simulation import (
    K5_SAMPLE_SIZE_SETTINGS, k5_reference_scenarios, run_multiclass_benchmark,
)

SCRIPTS = {
    "matched": ("multi_matched.py", "b19c9b2d1c27ee6b03e71b4d36b8893d19ceddecdcb542ac8706930e74a7ffba"),
    "label_shift": ("multi_class_transfer.py", "afb8369e13dc3addeb7d4a7646c8da55645b1d4ab762beac846130d5bfbe7cb4"),
}
ATOL = 2e-10


def reference(directory, population):
    name, digest = SCRIPTS[population]
    path = directory / name
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Reference checksum mismatch for {name}")
    module = ModuleType(f"reference_{population}")
    module.__file__ = str(path)
    with patch.dict(os.environ):
        exec(compile(data, name, "exec", dont_inherit=True), module.__dict__)
    module.validate_settings()
    return module


def verify_settings(ref, population):
    code = _stan._STAN_CODE if population == "matched" else _multiclass_stan.SHIFT_CODE
    np.testing.assert_equal(code.split(), ref.STAN_CODE.split())
    np.testing.assert_equal(sorted(ref.METHODS), sorted(multiclass._SOURCE.values()))
    np.testing.assert_equal(ref.SAMPLE_SIZE_SETTINGS, K5_SAMPLE_SIZE_SETTINGS)
    np.testing.assert_equal((ref.K, ref.SEED, ref.N_REPS, ref.CONFIDENCE_LEVEL), (5, 2026, 1000, .95))
    np.testing.assert_equal((ref.BOOTSTRAP_DRAWS, ref.BOOTSTRAP_MIN_USABLE,
                             ref.BMP_COMPONENT_DRAWS, ref.BMP_SUCCESS_THRESHOLD),
                            (1500, 1200, 4000, 3000))
    np.testing.assert_equal((ref.STAN_CHAINS, ref.STAN_WARMUP, ref.STAN_SAMPLING,
                             ref.STAN_MAX_TREEDEPTH, ref.STAN_RHAT_MAX, ref.STAN_BULK_ESS_MIN),
                            (4, 2000, 4000, 10, 1.01, 400))
    np.testing.assert_equal(ref.STAN_ADAPT_DELTA, {"Bayes": .9, "Shrinkage-Bayes": .99})
    np.testing.assert_array_equal(ref.ALPHA_P, np.ones(5))
    np.testing.assert_array_equal(ref.ALPHA_COMPONENT, np.ones(5))
    np.testing.assert_array_equal(ref.ETA_WEAK, np.ones((5, 5)))
    np.testing.assert_allclose(ref.ETA_SHRINK, multiclass._shrinkage(5, 20., .05), atol=1e-15, rtol=0)


def compare(expected, actual, available):
    np.testing.assert_array_equal(expected["interval_available"], available)
    values = np.array([expected[key] for key in ("estimate", "ci_low", "ci_high")])
    if not np.isfinite(values).all() or not np.all(available):
        raise ValueError(f"Expected an available comparison: {expected['failure_reason']}")
    np.testing.assert_allclose(actual, values, atol=ATOL, rtol=0)
    return float(np.max(np.abs(values - actual)))


def compare_stan(ref, population, counts, directory):
    """Compare the two sampling interfaces with full chain budgets on the same data."""
    import cmdstanpy

    model = _multiclass_stan._model(directory, population, cmdstanpy)
    v, c = np.asarray(counts.target_counts), np.asarray(counts.calibration_counts)
    result = {}
    for name in ref.STAN_METHODS:
        seed = int(counts[name])
        expected, warning = ref.fit_stan_method(model, name, v, c, seed, directory)
        fit = multiclass.estimate_prevalence(v, c, method=name, population=population,
                                             rng=seed, stan_directory=directory)
        actual = np.array([fit.estimate, fit.ci_lower, fit.ci_upper])
        gap = compare(expected, actual, fit.interval_available)
        result[name] = dict(seed=seed, max_abs_difference=gap, reference_warning=warning,
                            max_rhat=max(fit.diagnostics["rhat"]),
                            min_bulk_ess=min(fit.diagnostics["ess_bulk"]),
                            divergences=fit.diagnostics["divergences"],
                            treedepth_hits=fit.diagnostics["max_treedepth_hits"])
    return result


def compare_cell(ref, name, scenario, n, m, options):
    p_name, matrix_name = ref.SCENARIOS[name]
    p, matrix = ref.P_SCENARIOS[p_name], ref.M_SCENARIOS[matrix_name]
    np.testing.assert_array_equal(scenario["prevalence"], p)
    np.testing.assert_array_equal(scenario["confusion"], matrix)
    args = (n, m, p)
    if hasattr(ref, "RHO"):
        np.testing.assert_array_equal(scenario["calibration_prevalence"], ref.RHO)
        args += (ref.RHO,)
    study = run_multiclass_benchmark(**scenario, n_target=n, n_calibration=m, n_reps=1,
                                     methods=list(options), method_options=options)
    counts = study.counts.iloc[0]
    streams = np.random.SeedSequence([ref.SEED, n, m, 0]).spawn(len(ref.SEED_NAMES))
    seeds = {key: int(stream.generate_state(1)[0]) or 1
             for key, stream in zip(ref.SEED_NAMES, streams)}
    np.testing.assert_equal({key: int(counts[key]) for key in seeds}, seeds)
    v, c = ref.generate_counts(*args, matrix, np.random.default_rng(seeds["data"]))
    np.testing.assert_array_equal(counts.target_counts, v)
    np.testing.assert_array_equal(counts.calibration_counts, c)
    expected = ref.estimate_nonstan_methods(v, c, np.random.default_rng(seeds["bootstrap"]),
                                            np.random.default_rng(seeds["BMP"]))
    gaps = {}
    for label, rows in study.replicates.groupby("source_label"):
        rows = rows.sort_values("class_id")
        np.testing.assert_array_equal(rows.class_id, np.arange(5))
        np.testing.assert_array_equal(rows.p_true, p)
        actual = rows[["estimate", "ci_lower", "ci_upper"]].to_numpy().T
        gaps[label] = compare(expected[label], actual, rows.interval_available.to_numpy())
    np.testing.assert_equal(sorted(gaps), sorted(expected))
    return counts, gaps, study.diagnostics


def full_resampling(ref, population, scenarios, methods):
    """Exercise the package defaults without overriding any draw budget."""
    name = "sparse_good" if population == "matched" else "sparse_and_skewed_good"
    _, gaps, diagnostics = compare_cell(ref, name, scenarios[name], 5000, 1000,
                                        {key: {} for key in methods})
    budgets = {}
    for row in diagnostics.itertuples():
        if not row.draws_requested:
            continue
        expected = (4000, 3001) if row.method == "moment_propagation" else (1500, 1200)
        np.testing.assert_equal((row.draws_requested, row.minimum_usable), expected)
        budgets[multiclass._SOURCE[row.method]] = dict(
            requested=int(row.draws_requested), usable=int(row.draws_usable),
            minimum=int(row.minimum_usable))
    return dict(scenario=name, n_target=5000, n_calibration=1000,
                max_absolute_difference_by_method=gaps, draws=budgets)


def compare_all_counts(ref, scenarios):
    """Exercise the reference replication driver with estimators replaced by recorders."""
    # Isolate the generator recorder in this module. The package uses unmodified NumPy.
    streams = []
    targets, calibrations = [], []

    def generator(seed):
        streams.append(seed)
        return np.random.default_rng(seed)

    def capture(target, calibration, bootstrap_rng, component_rng):
        targets.append(target)
        calibrations.append(calibration)
        return {}

    def stan_seed(model, method, target, calibration, seed, work_dir):
        streams.append(seed)
        return None, ""

    proxy = SimpleNamespace(SeedSequence=np.random.SeedSequence, default_rng=generator)
    namespace = SimpleNamespace(uint32=np.uint32, random=proxy)
    substitutions = dict(np=namespace, estimate_nonstan_methods=capture,
                         fit_stan_method=stan_seed, _STAN_WORKER=SimpleNamespace(model=None),
                         result_records=lambda *args: None)
    total = 0
    with patch.multiple(ref, **substitutions):
        for name in ref.SCENARIOS:
            for n, m in ref.SAMPLE_SIZE_SETTINGS:
                targets.clear()
                calibrations.clear()
                streams.clear()
                for rep in range(ref.N_REPS):
                    ref.run_replicate((name, n, m, rep), None)
                study = run_multiclass_benchmark(
                    **scenarios[name], n_target=n, n_calibration=m, n_reps=ref.N_REPS,
                    methods=["labels"], method_options={"labels": {"interval": None}})
                rows = study.counts.sort_values("rep")
                np.testing.assert_array_equal(rows.rep, np.arange(ref.N_REPS))
                np.testing.assert_array_equal(rows.target_counts.tolist(), targets)
                np.testing.assert_array_equal(rows.calibration_counts.tolist(), calibrations)
                np.testing.assert_array_equal(rows[list(ref.SEED_NAMES)].to_numpy(),
                                              np.reshape(streams, (ref.N_REPS, 5)))
                total += len(rows)
    return dict(datasets=total, target_vectors_identical=total, calibration_tables_identical=total,
                seed_values_identical=total * len(ref.SEED_NAMES), streams=ref.SEED_NAMES)


def check(directory, bootstrap, component, stan_directory=None, full=False, all_counts=False):
    scenarios = k5_reference_scenarios()
    options = {method: {} for method in ("classify_count", "labels")}
    for method in ("ppi", "constrained_bootstrap", "shrinkage_bootstrap", "mle"):
        options[method] = {"n_bootstrap": bootstrap}
    options["moment_propagation"] = {"n_draws": component}
    report = {
        "scope": "Method fits use replication zero in every K=5 cell. Each non-Stan comparison covers the "
                 "point, both bounds and availability for all five classes. No coverage study.",
        "reference_sha256": dict(SCRIPTS.values()),
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__},
        "bootstrap_draws": bootstrap, "component_draws": component,
        "sample_size_settings": K5_SAMPLE_SIZE_SETTINGS, "absolute_tolerance": ATOL,
        "designs": {}, "stan": {},
    }
    for population in SCRIPTS:
        ref = reference(directory, population)
        verify_settings(ref, population)
        keys = sorted(key for key, spec in scenarios.items()
                      if ("calibration_prevalence" in spec) == (population == "label_shift"))
        np.testing.assert_equal(sorted(ref.SCENARIOS), keys)
        if all_counts:
            report.setdefault("all_counts", {})[population] = compare_all_counts(ref, scenarios)
        if full:
            report.setdefault("full_resampling", {})[population] = full_resampling(
                ref, population, scenarios, options)
        ref.BOOTSTRAP_DRAWS, ref.BOOTSTRAP_MIN_USABLE = bootstrap, (4 * bootstrap + 4) // 5
        ref.BMP_COMPONENT_DRAWS, ref.BMP_SUCCESS_THRESHOLD = component, 3 * component // 4
        gaps, cells = {}, 0
        for name in keys:
            for n, m in K5_SAMPLE_SIZE_SETTINGS:
                counts, current, _ = compare_cell(ref, name, scenarios[name], n, m, options)
                if stan_directory and not cells:
                    import cmdstanpy

                    report["software"].update(cmdstanpy=cmdstanpy.__version__,
                                              cmdstan=list(cmdstanpy.cmdstan_version()))
                    report["stan"][population] = {
                        "scenario": name, "n_target": n, "n_calibration": m,
                        "chains": ref.STAN_CHAINS, "warmup_per_chain": ref.STAN_WARMUP,
                        "retained_per_chain": ref.STAN_SAMPLING,
                        "methods": compare_stan(ref, population, counts, stan_directory),
                    }
                for label, value in current.items():
                    gaps[label] = max(value, gaps.get(label, 0.))
                cells += 1
            print(f"{name} passed all sample sizes", flush=True)
        report["designs"][population] = {
            "scenarios": keys, "cells_with_identical_counts_and_seeds": cells,
            "stan_model_and_priors_equal": True, "nonstan_comparisons": cells * len(gaps),
            "max_absolute_difference_by_method": gaps,
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=8)
    parser.add_argument("--component", type=int, default=12)
    parser.add_argument("--stan-directory", type=Path)
    parser.add_argument("--full-resampling", action="store_true")
    parser.add_argument("--all-counts", action="store_true")
    args = parser.parse_args()
    if min(args.bootstrap, args.component) < 4:
        parser.error("Use at least four draws per method")
    report = check(args.reference_dir.resolve(), args.bootstrap, args.component,
                   args.stan_directory, args.full_resampling, args.all_counts)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
