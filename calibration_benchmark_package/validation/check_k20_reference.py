"""Compare package fits with checksum-verified local K=20 reference calculations.

This is a focused implementation check, not a coverage study or a full replay.
Run from the package root with --reference-dir pointing to the three original
K=20 files. Optional --stan runs four representative package posterior fits;
the matched/shift likelihood text and prior definitions are checked separately.
"""
import os

import argparse
import hashlib
import importlib.util
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time

# Fix BLAS threads before importing NumPy or the package.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np  # noqa: E402
import scipy  # noqa: E402

from calibration_benchmark import _multiclass_stan, _stan, _multiclass_numerics, multiclass  # noqa: E402
from calibration_benchmark.multiclass import estimate_prevalence  # noqa: E402
from calibration_benchmark.multiclass_simulation import k20_reference_scenarios, run_multiclass_benchmark  # noqa: E402


HASHES = {
    "k20_matched.py": "a8d7a70256f6f0875ccd21f5a246315be3445b3309964fde00f690165e18f55a",
    "k20_transfer.py": "c6c76cb4decf563ce047c9d628482a62cb7419446dc27620b9ec4db2f23619ad",
    "va_k20_ml.csv": "0e64a2cd25791f1df5c07ad2e0d93e6bbab98e9dbefb6a15d02f26ba56f9c9c9",
}


def reference_module(directory, name):
    path = directory / name
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare_result(population, method, reference, package, seconds):
    left = np.asarray([reference[k] for k in ("estimate", "ci_low", "ci_high")])
    right = np.asarray([package.estimate, package.ci_lower, package.ci_upper])
    finite = np.isfinite(left) & np.isfinite(right)
    available_equal = np.array_equal(reference["interval_available"], package.interval_available)
    finite_equal = np.array_equal(np.isfinite(left), np.isfinite(right))
    maximum = float(np.max(np.abs(left[finite] - right[finite]))) if finite.any() else None
    return dict(population=population, method=method, package_status=package.status,
                availability_equal=available_equal, finite_pattern_equal=finite_equal,
                max_absolute_difference=maximum, package_seconds=seconds,
                agrees=bool(available_equal and finite_equal and maximum is not None and maximum < 2e-7))


def check(directory, bootstrap, component, stan, output, stan_directory, stan_methods, stan_populations):
    for name, expected in HASHES.items():
        digest = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"Source checksum mismatch: {name}")
    scenarios = k20_reference_scenarios()
    report = dict(reference_file_sha256=HASHES,
                  versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
                  bootstrap_draws=bootstrap, component_draws=component,
                  scope="Two source-seeded datasets; paired non-Stan comparisons; saturated transfer-MLE fixture. "
                        "No coverage study, no nonsaturated transfer-MLE validation, no full source replay.",
                  checks=[], nonstan=[], stan=[])
    report["package_module_sha256"] = {
        module.__name__: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        for module in (_multiclass_numerics, multiclass, _multiclass_stan, _stan)
    }
    if stan:
        import cmdstanpy
        report["versions"].update(cmdstanpy=version("cmdstanpy"), arviz=version("arviz"),
                                  cmdstan=list(cmdstanpy.cmdstan_version()))
    for population, filename in (("matched", "k20_matched.py"), ("label_shift", "k20_transfer.py")):
        reference = reference_module(directory, filename)
        settings = scenarios[population]["reference_metadata"]["source_settings"][population]
        assert settings["ccc_minimum_usable"] == reference.BOOTSTRAP_MIN_USABLE == 1200
        assert settings["bootstrap_draws"] == reference.BOOTSTRAP_DRAWS == 1500
        reference.BOOTSTRAP_DRAWS = bootstrap
        reference.BOOTSTRAP_MIN_USABLE = (4 * bootstrap + 4) // 5
        reference.BMP_COMPONENT_DRAWS = component
        reference.BMP_SUCCESS_THRESHOLD = 3 * component // 4
        case = scenarios[population]
        seeds = [int(s.generate_state(1)[0]) or 1 for s in
                 np.random.SeedSequence([2026, 20, 20000, 1000, 0]).spawn(5)]
        matrix = reference.load_matrix()
        np.testing.assert_array_equal(case["confusion"], matrix)
        np.testing.assert_array_equal(case["prevalence"], reference.PI)
        if population == "label_shift":
            np.testing.assert_array_equal(case["calibration_prevalence"], reference.RHO)
        args = (20000, 1000, reference.PI)
        if population == "label_shift":
            args += (reference.RHO,)
        target, calibration = reference.generate_counts(*args, matrix, np.random.default_rng(seeds[0]))
        study = run_multiclass_benchmark(
            **case, n_target=20000, n_calibration=1000, n_reps=1, seed=2026, methods=["labels"])
        row = study.counts.iloc[0]
        for name, expected_seed in zip(("data", "bootstrap", "BMP", "Bayes", "Shrinkage-Bayes"), seeds):
            assert row[name] == expected_seed
        np.testing.assert_array_equal(row.target_counts, target)
        np.testing.assert_array_equal(row.calibration_counts, calibration)
        assert reference.BOOTSTRAP_DRAWS == bootstrap
        code = _stan._STAN_CODE if population == "matched" else _multiclass_stan.SHIFT_CODE
        assert code.split() == reference.STAN_CODE.split(), "Stan likelihood differs"
        np.testing.assert_array_equal(reference.ALPHA_P, np.ones(20))
        expected_prior = np.full((20, 20), 20 * .05 / 19)
        np.fill_diagonal(expected_prior, 19.)
        np.testing.assert_allclose(reference.ETA_SHRINK, expected_prior, atol=1e-15, rtol=0)
        report["checks"].append(dict(population=population, counts_identical=True, matrix_identical=True,
                                     stan_model_identical=True, priors_identical=True,
                                     data_seed=seeds[0], target_counts=target.tolist(),
                                     calibration_counts=calibration.tolist()))
        rng = np.random.default_rng(seeds[1])
        vd = rng.multinomial(target.sum(), target / target.sum(), size=bootstrap)
        cd = rng.multinomial(calibration.sum(), (calibration / calibration.sum()).ravel(),
                             size=bootstrap).reshape(-1, 20, 20)
        refs = {}
        for method, counts in (("classify_count", target), ("labels", calibration.sum(axis=1))):
            low, high = reference.clopper_pearson(counts, counts.sum())
            refs[method] = reference.numerical_result(counts / counts.sum(), low, high)
        refs["ppi"] = reference.ppi_result(target, calibration, vd, cd)
        for method, eta in (("constrained_bootstrap", None), ("shrinkage_bootstrap", reference.ETA_SHRINK)):
            refs[method] = reference.ccc_bootstrap_result(target, calibration, vd, cd, eta)
        rng = np.random.default_rng(seeds[2])
        qd = rng.dirichlet(target + 1., size=component)
        md = np.stack([rng.dirichlet(row + 1., size=component) for row in calibration], axis=1)
        refs["moment_propagation"] = reference.method_result(reference.bmp_result_from_draws, qd, md)
        if population == "matched":
            refs["mle"] = reference.estimate_mle(target, calibration, vd, cd)
        for method, expected in refs.items():
            start = time.perf_counter()
            fit = estimate_prevalence(target, calibration, method=method, population=population,
                                      n_bootstrap=bootstrap, n_draws=component,
                                      rng=seeds[2] if method == "moment_propagation" else seeds[1])
            row = compare_result(population, method, expected, fit, time.perf_counter() - start)
            report["nonstan"].append(row)
            print(json.dumps(row), flush=True)
        if population == "label_shift":
            # Exact saturated optimum: tests K=20 transfer MLE without treating a
            # costly finite multistart search as a proof of global optimization.
            c = np.eye(20, dtype=int) * 50
            v = np.arange(1, 21, dtype=int) * 100
            expected_point, _ = reference.mle_estimate(v, c)
            fit = estimate_prevalence(v, c, method="mle", population=population, interval=None)
            np.testing.assert_allclose(fit.estimate, expected_point, atol=1e-12, rtol=0)
            report["transfer_mle_saturated"] = dict(status=fit.status,
                max_absolute_difference=float(np.max(np.abs(fit.estimate - expected_point))),
                interval_tested=False, nonsaturated_search_tested=False)
        if stan and population in stan_populations:
            for method in stan_methods:
                start = time.perf_counter()
                fit = estimate_prevalence(target, calibration, method=method, population=population,
                    chains=settings["stan_chains"], burn_in=settings["stan_warmup"],
                    iterations=settings["stan_warmup"] + settings["stan_retained_per_chain"],
                    stan_max_treedepth=settings["stan_max_treedepth"],
                    rng=seeds[3 if method == "bayes_weak" else 4],
                    stan_directory=str(stan_directory / population))
                row = dict(population=population, method=method, status=fit.status,
                    elapsed_seconds=time.perf_counter() - start, chains=settings["stan_chains"],
                    warmup=settings["stan_warmup"], retained=settings["stan_retained_per_chain"],
                    max_treedepth=settings["stan_max_treedepth"], max_rhat=(max(fit.diagnostics["rhat"]) if "rhat" in fit.diagnostics
                              and np.isfinite(fit.diagnostics["rhat"]).all() else None),
                    min_bulk_ess=(min(fit.diagnostics["ess_bulk"]) if "ess_bulk" in fit.diagnostics
                                  and np.isfinite(fit.diagnostics["ess_bulk"]).all() else None),
                    divergences=fit.diagnostics.get("divergences"),
                    treedepth_hits=fit.diagnostics.get("max_treedepth_hits"),
                    failure_reason=fit.diagnostics.get("failure_reason"),
                    estimate=list(fit.estimate) if np.isfinite(fit.estimate).all() else None)
                report["stan"].append(row)
                print(json.dumps(row), flush=True)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        # Persist completed work so a later long Bayesian fit cannot erase it.
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    report["all_nonstan_comparisons_agree"] = all(row["agrees"] for row in report["nonstan"])
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=20)
    parser.add_argument("--component", type=int, default=24)
    parser.add_argument("--stan", action="store_true")
    parser.add_argument("--stan-directory", type=Path, default=Path("output/k20_stan_validation"))
    parser.add_argument("--stan-methods", nargs="+", choices=("bayes_weak", "bayes_shrinkage"),
                        default=["bayes_weak", "bayes_shrinkage"])
    parser.add_argument("--stan-populations", nargs="+", choices=("matched", "label_shift"),
                        default=["matched", "label_shift"])
    args = parser.parse_args()
    if min(args.bootstrap, args.component) < 4:
        parser.error("Draw budgets must be at least four")
    result = check(args.reference_dir.resolve(), args.bootstrap, args.component, args.stan,
                   args.output.resolve(), args.stan_directory.resolve(),
                   args.stan_methods, args.stan_populations)
    if not result["all_nonstan_comparisons_agree"]:
        raise SystemExit("Reference differences found; inspect the saved report")
