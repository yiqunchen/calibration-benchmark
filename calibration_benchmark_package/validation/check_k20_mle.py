"""Check the K=20 label-shift MLE on paired counts, resamples and a tied optimum.

Run with --reference-dir pointing to k20_transfer.py and va_k20_ml.csv and
--output specifying the JSON report. The point and resample checks use the
study's random streams. Add --full-interval to compare all 1,500 paired fits
and the resulting bounds in addition to the reduced interval.
"""
import argparse
import ast
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
from time import perf_counter
from types import ModuleType
import typing
import warnings

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy.linalg.lapack import get_lapack_funcs  # noqa: E402
from scipy.optimize import linprog, minimize  # noqa: E402

from calibration_benchmark import _multiclass_shift as shift  # noqa: E402
from calibration_benchmark.multiclass import estimate_prevalence, _paired_bootstrap_draws  # noqa: E402
from calibration_benchmark.multiclass_simulation import (  # noqa: E402
    k20_reference_scenarios, simulate_multiclass,
)

HASHES = {
    "k20_transfer.py": "c6c76cb4decf563ce047c9d628482a62cb7419446dc27620b9ec4db2f23619ad",
    "va_k20_ml.csv": "0e64a2cd25791f1df5c07ad2e0d93e6bbab98e9dbefb6a15d02f26ba56f9c9c9",
}
POINT_TOL = 2e-7
LOSS_TOL = 1e-10


def load_reference(directory):
    """Load just the checked numerical definitions, without the Stan workflow."""
    files = {name: (directory / name).read_bytes() for name in HASHES}
    for name, data in files.items():
        if hashlib.sha256(data).hexdigest() != HASHES[name]:
            raise ValueError(f"Reference checksum mismatch for {name}")
    source = ast.parse(files["k20_transfer.py"])
    functions = {"generate_counts", "load_matrix", "clean_simplex_roundoff",
                 "ccc_calibration_matrix"}
    constants = {"K", "PI", "RHO", "SEED", "_IDX", "SOLVER_TOL", "BOOTSTRAP_DRAWS",
                 "BOOTSTRAP_MIN_USABLE"}
    selected = []
    for node in source.body:
        if isinstance(node, ast.FunctionDef):
            if node.name in functions or node.name.startswith(("mle_", "_mle_")):
                selected.append(node)
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in constants or name.startswith("MLE_"):
                selected.append(node)
    ref = ModuleType("reference_mle")
    ref.__dict__.update(np=np, csv=csv, warnings=warnings, get_lapack_funcs=get_lapack_funcs,
                        minimize=minimize, linprog=linprog, MATRIX_CSV=directory / "va_k20_ml.csv",
                        **{k: getattr(typing, k) for k in ("cast", "Any", "Callable", "List",
                                                           "Tuple", "Union")})
    exec(compile(ast.Module(selected, []), "k20_transfer.py", "exec"), ref.__dict__)
    return ref


def paired_inputs(ref):
    case = k20_reference_scenarios()["label_shift"]
    matrix = ref.load_matrix()
    np.testing.assert_array_equal(case["confusion"], matrix)
    np.testing.assert_array_equal(case["prevalence"], ref.PI)
    np.testing.assert_array_equal(case["calibration_prevalence"], ref.RHO)
    entropy = [ref.SEED, ref.K, 20000, 1000, 0]
    streams = np.random.SeedSequence(entropy).spawn(5)
    data_seed, bootstrap_seed = (int(s.generate_state(1)[0]) or 1 for s in streams[:2])
    t, c = ref.generate_counts(20000, 1000, ref.PI, ref.RHO, matrix,
                               np.random.default_rng(data_seed))
    v, a = simulate_multiclass(case["prevalence"], case["confusion"], n_target=20000,
                              n_calibration=1000, calibration_prevalence=case["calibration_prevalence"],
                              rng=data_seed)
    np.testing.assert_array_equal(t, v)
    np.testing.assert_array_equal(c, a)
    if ref.mle_saturated_fit(t, c) is not None or shift.mle_saturated_fit(t, c) is not None:
        raise ValueError("The point fixture must require a nonsaturated fit")
    settings = dict(seed_inputs=entropy, data_seed=data_seed, bootstrap_seed=bootstrap_seed,
                    counts_identical=True, point_saturated=False)
    return settings, t, c


def fit_summary(t, c, fit):
    if isinstance(fit, Exception):
        return dict(status="failed", error=type(fit).__name__)
    p, matrix = fit
    simplex = np.vstack([p, matrix])
    if (not np.isfinite(simplex).all() or simplex.min() < -1e-10
            or np.max(np.abs(simplex.sum(axis=1) - 1)) > 1e-10):
        return dict(status="infeasible")
    value = float(shift.mle_log_likelihood(t, c, p, matrix) / (t.sum() + c.sum()))
    if not np.isfinite(value):
        return dict(status="nonfinite_likelihood")
    return dict(status="ok", log_likelihood_per_observation=value, prevalence=p.tolist())


def compare(left, right, tolerance=POINT_TOL):
    if left["status"] != "ok" or right["status"] != "ok":
        return dict(agrees=False)
    delta = float(np.max(np.abs(np.subtract(left["prevalence"], right["prevalence"]))))
    gap = abs(left["log_likelihood_per_observation"] - right["log_likelihood_per_observation"])
    return dict(max_abs_prevalence_difference=delta, abs_log_likelihood_gap_per_observation=gap,
                agrees=delta <= tolerance and gap <= LOSS_TOL)


def slow_fit(connection, directory, t, c, fallback):
    """Run in a separate process so the time limit applies inside optimizers."""
    with connection:
        fit = load_reference(directory).mle_estimate_reference if fallback else shift.mle_estimate
        start = perf_counter()
        try:
            result = fit(t, c)
        except Exception as exc:
            result = exc
        connection.send(dict(seconds=perf_counter() - start, **fit_summary(t, c, result)))


def bounded_point(directory, t, c, fallback, timeout):
    ctx = multiprocessing.get_context("spawn")
    receive, send = ctx.Pipe(duplex=False)
    process = ctx.Process(target=slow_fit, args=(send, directory, t, c, fallback))
    process.start()
    send.close()
    try:
        with receive:
            if receive.poll(timeout):
                return receive.recv()
            process.terminate()
            return dict(status="timeout", time_limit_seconds=timeout)
    finally:
        process.join()


def timed_batch(solver, targets, calibrations):
    start = perf_counter()
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        fits = solver(targets, calibrations)
    timing = dict(seconds=perf_counter() - start, warnings=len(messages))
    if len(fits) != len(targets):
        raise ValueError("Missing batch results")
    return timing, [fit_summary(t, c, x) for t, c, x in zip(targets, calibrations, fits)]


def compare_full_interval(ref, t, c, vt, ct, seed, reference_point):
    """Count complete reference vectors and compare the public interval on the same draws."""
    count = ref.BOOTSTRAP_DRAWS
    if len(vt) != count or len(ct) != count:
        raise ValueError("Incomplete paired bootstrap stream")
    estimates = []
    for start in range(0, count, 100):
        batch = ref.mle_estimate_many(vt[start:start + 100], ct[start:start + 100])
        for result in batch:
            if isinstance(result, Exception) or np.shape(result[0]) != (ref.K,):
                continue
            try:
                ref.clean_simplex_roundoff(result[0])
            except (ValueError, ArithmeticError):
                continue
            estimates.append(result[0])
    fit = estimate_prevalence(t, c, method="mle", population="label_shift", mle_solver="newton",
                              n_bootstrap=count, rng=seed)
    point_difference = endpoint_difference = None
    if reference_point["status"] == "ok" and np.isfinite(fit.estimate).all():
        point_difference = float(np.max(np.abs(np.subtract(reference_point["prevalence"],
                                                            fit.estimate))))
    if len(estimates) >= ref.BOOTSTRAP_MIN_USABLE and all(fit.interval_available):
        bounds = np.quantile(estimates, ref.MLE_INTERVAL_PROBS, axis=0)
        endpoint_difference = float(np.max(np.abs(bounds - [fit.ci_lower, fit.ci_upper])))
    return dict(attempts=count, reference_usable=len(estimates),
                package_usable=fit.diagnostics["draws_usable"],
                max_abs_endpoint_difference=endpoint_difference,
                max_abs_point_difference=point_difference)


def check(directory, draws, timeout, fallback_timeout=None, full_interval=False):
    from calibration_benchmark import _multiclass_newton as newton

    ref = load_reference(directory)
    settings, t, c = paired_inputs(ref)
    intervals = "reduced and full intervals" if full_interval else "a reduced interval"
    report = dict(scope=f"One nonsaturated K=20 label-shift dataset, selected refits, {intervals} "
                        "and a tied saturated fit. No coverage or global optimality claim.",
                  reference_sha256=HASHES, settings=settings,
                  versions=dict(python=platform.python_version(), numpy=np.__version__,
                                scipy=scipy.__version__),
                  tolerances=dict(prevalence=POINT_TOL, log_likelihood_per_observation=LOSS_TOL,
                                  alternate_solver_prevalence=ref.MLE_PREVALENCE_TOL))
    reference = ref.mle_estimate_many
    package = newton.mle_estimate_many
    rt, (left,) = timed_batch(reference, [t], [c])
    pt, (right,) = timed_batch(package, [t], [c])
    report["point"] = dict(reference_newton={**rt, **left}, package_newton={**pt, **right},
                           **compare(left, right))

    # Generate all target draws first, so the paired calibration draws have the
    # same offsets in the stream as they do with the full bootstrap budget.
    seed = settings["bootstrap_seed"]
    vt, ct = _paired_bootstrap_draws(t, c, ref.BOOTSTRAP_DRAWS, np.random.default_rng(seed))
    rt, expected = timed_batch(reference, vt[:draws], ct[:draws])
    pt, actual = timed_batch(package, vt[:draws], ct[:draws])
    rows = [dict(index=i, reference_status=a["status"], package_status=b["status"], **compare(a, b))
            for i, (a, b) in enumerate(zip(expected, actual))]
    report["paired_refits"] = dict(draws_generated=ref.BOOTSTRAP_DRAWS, fits_compared=draws,
                                   reference_newton=rt, package_newton=pt, comparisons=rows,
                                   agrees=all(row["agrees"] for row in rows))
    if full_interval:
        report["full_interval"] = compare_full_interval(ref, t, c, vt, ct, seed, left)

    # This second stream tests the public percentile interval at a reduced budget.
    ref.BOOTSTRAP_DRAWS = draws
    ref.BOOTSTRAP_MIN_USABLE = (4 * draws + 4) // 5
    rng = np.random.default_rng(seed)
    v = rng.multinomial(t.sum(), t / t.sum(), size=draws)
    a = rng.multinomial(c.sum(), (c / c.sum()).ravel(), size=draws).reshape(-1, 20, 20)
    bounds = ref.mle_bootstrap_from_draws(v, a)
    fit = estimate_prevalence(t, c, method="mle", population="label_shift", mle_solver="newton",
                              n_bootstrap=draws, rng=seed)
    delta, pdiff = None, None
    if left["status"] == "ok" and fit.status == "ok" and all(fit.interval_available):
        delta = float(np.max(np.abs(np.subtract(bounds, [fit.ci_lower, fit.ci_upper]))))
        pdiff = float(np.max(np.abs(np.subtract(left["prevalence"], fit.estimate))))
    report["reduced_interval"] = dict(draws=draws, package_status=fit.status,
                                      usable=fit.diagnostics["draws_usable"],
                                      max_abs_endpoint_difference=delta,
                                      max_abs_prevalence_difference=pdiff,
                                      agrees=delta is not None and max(pdiff, delta) <= POINT_TOL)

    # Identical first two rows allow any split of 0.1. Minimum norm gives 0.05 each.
    tie_c = np.eye(20, dtype=int) * 50
    tie_c[1] = tie_c[0]
    tie_t = np.full(20, 1000)
    tie_t[:2] = [2000, 0]
    results = []
    for solver in (reference, package):
        _, (tied, bad) = timed_batch(solver, [tie_t, tie_t * 0], [tie_c, tie_c])
        error = (float(np.max(np.abs(np.subtract(tied["prevalence"], .05))))
                 if tied["status"] == "ok" else None)
        results.append(dict(tie_max_abs_error=error, invalid_target_status=bad["status"],
                            agrees=error is not None and error < 1e-10 and bad["status"] == "failed"))
    report["tie_and_invalid_batch"] = dict(reference_newton=results[0], package_newton=results[1],
                                           agrees=all(x["agrees"] for x in results))
    report["all_newton_checks_agree"] = all(report[key]["agrees"] for key in
                                            ("point", "paired_refits", "reduced_interval",
                                             "tie_and_invalid_batch"))
    if full_interval:
        full = report["full_interval"]
        report["all_newton_checks_agree"] &= (
            full["reference_usable"] == full["package_usable"]
            and all(full[key] is not None and full[key] <= POINT_TOL for key in
                    ("max_abs_endpoint_difference", "max_abs_point_difference"))
        )
    for name, fallback in (("reference_accelerated_em_slsqp", True), ("package_multistart_slsqp", False)):
        limit = fallback_timeout if fallback and fallback_timeout is not None else timeout
        result = bounded_point(directory, t, c, fallback, limit)
        if result["status"] == "ok":
            result.update(compare(left, result, ref.MLE_PREVALENCE_TOL))
        report[name] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--full-interval", action="store_true",
                        help="Also compare the interval from all 1,500 paired bootstrap fits")
    parser.add_argument("--timeout", type=int, default=90, help="Seconds per alternate point solver")
    parser.add_argument("--fallback-timeout", type=int, help="Override the EM/SLSQP time limit")
    args = parser.parse_args()
    if not 2 <= args.draws <= 100 or args.timeout < 1 or (
            args.fallback_timeout is not None and args.fallback_timeout < 1):
        parser.error("Choose 2 to 100 paired refits and a positive time limit")
    report = check(args.reference_dir.resolve(), args.draws, args.timeout, args.fallback_timeout,
                   args.full_interval)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not report["all_newton_checks_agree"]:
        raise SystemExit("Newton MLE checks failed. Inspect the JSON report.")
