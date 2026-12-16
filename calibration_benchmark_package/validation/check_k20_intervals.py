"""Verify all K=20 simulation streams and replay two ordinary CCC intervals.

Run with --reference-dir pointing to the two analysis scripts and classifier
matrix, and --output pointing to a JSON file. The two replication IDs were
selected to examine sensitivity to numerical acceptance of rank-deficient fits.
No draws are replaced and the shared-fit comparison is diagnostic only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

if __package__:
    from .check_k20_reference import HASHES, reference_module
    from .compare_k20_solvers import CHECK_TOLERANCE, check_solution, sha256
else:
    from check_k20_reference import HASHES, reference_module
    from compare_k20_solvers import CHECK_TOLERANCE, check_solution, sha256

import numpy as np
import scipy

from calibration_benchmark import _multiclass_numerics as numerics
from calibration_benchmark import multiclass
from calibration_benchmark.multiclass_simulation import (
    k20_reference_scenarios, run_multiclass_benchmark,
)


def _simulation(ref, population, case, selected):
    """Check every count table and each of the five independent stream seeds."""
    (n, m), = ref.SAMPLE_SIZE_SETTINGS
    study = run_multiclass_benchmark(
        **case, n_target=n, n_calibration=m, n_reps=ref.N_REPS, methods=["classify_count"])
    matrix = ref.load_matrix()
    args = (n, m, ref.PI, ref.RHO) if population == "label_shift" else (n, m, ref.PI)
    np.testing.assert_array_equal(study.counts.rep, np.arange(ref.N_REPS))
    for row in study.counts.to_dict("records"):
        children = np.random.SeedSequence([ref.SEED, ref.K, n, m, row["rep"]]).spawn(5)
        seeds = [int(child.generate_state(1, dtype=np.uint32)[0]) or 1 for child in children]
        np.testing.assert_array_equal([row[name] for name in ref.SEED_NAMES], seeds)
        target, calibration = ref.generate_counts(*args, matrix, np.random.default_rng(seeds[0]))
        np.testing.assert_array_equal(row["target_counts"], target)
        np.testing.assert_array_equal(row["calibration_counts"], calibration)
    return study.counts.iloc[selected]


class _Trace:
    """Capture one point followed by a slot for every attempted refit."""

    def __init__(self, solve):
        self.solve = solve
        self.results = []
        self.failures = {}

    def __call__(self, q, matrix):
        index = len(self.results)
        self.results.append(np.full(len(q), np.nan))
        try:
            result = self.solve(q, matrix)
        except Exception as exc:
            self.failures[index] = f"{type(exc).__name__}: {exc}"
            raise
        self.results[index] = np.asarray(result).copy()
        return result

    def bootstrap(self, ref, bounds):
        estimates = np.asarray(self.results)
        np.testing.assert_equal(estimates.shape, (1 + ref.BOOTSTRAP_DRAWS, ref.K))
        draws = estimates[1:]
        usable = np.isfinite(draws).all(axis=1)
        if usable.sum() < ref.BOOTSTRAP_MIN_USABLE:
            raise ArithmeticError("Too few successful fits to compare these intervals")
        np.testing.assert_allclose(np.quantile(draws[usable], ref.INTERVAL_PROBS, axis=0),
                                   bounds, rtol=0, atol=1e-14)
        return draws, usable


def _replay(ref, population, row):
    v, c = np.asarray(row.target_counts), np.asarray(row.calibration_counts)
    seed = int(row.bootstrap)
    rng = np.random.default_rng(seed)
    count = ref.BOOTSTRAP_DRAWS
    vt = rng.multinomial(v.sum(), v / v.sum(), size=count)
    ct = rng.multinomial(c.sum(), (c / c.sum()).ravel(), size=count).reshape(-1, ref.K, ref.K)
    paired = multiclass._paired_bootstrap_draws(v, c, count, np.random.default_rng(seed))
    np.testing.assert_array_equal(vt, paired[0])
    np.testing.assert_array_equal(ct, paired[1])
    left = _Trace(ref.ccc_constrained_correction)
    right = _Trace(numerics.ccc_constrained_correction)
    with patch.object(ref, "ccc_constrained_correction", left):
        expected = ref.ccc_bootstrap_result(v, c, vt, ct)
    with patch.object(numerics, "ccc_constrained_correction", right):
        fit = multiclass.estimate_prevalence(v, c, method="CCC", population=population, rng=seed)

    ref_bounds = np.array([expected["ci_low"], expected["ci_high"]])
    pkg_bounds = np.array([fit.ci_lower, fit.ci_upper])
    a, ok_a = left.bootstrap(ref, ref_bounds)
    b, ok_b = right.bootstrap(ref, pkg_bounds)
    np.testing.assert_equal(fit.diagnostics["draws_usable"], ok_b.sum())
    np.testing.assert_equal(fit.diagnostics["minimum_usable"], ref.BOOTSTRAP_MIN_USABLE)
    np.testing.assert_array_equal(expected["interval_available"], fit.interval_available)
    shared = ok_a & ok_b
    common_a = np.quantile(a[shared], ref.INTERVAL_PROBS, axis=0)
    common_b = np.quantile(b[shared], ref.INTERVAL_PROBS, axis=0)
    checks = []
    for i in np.flatnonzero(ok_a != ok_b):
        matrix = ref.ccc_calibration_matrix(ct[i])
        result = check_solution(vt[i] / v.sum(), matrix, a[i] if ok_a[i] else b[i])
        result.pop("point")
        checks.append(dict(draw=int(i + 1), matrix_rank=int(np.linalg.matrix_rank(matrix)),
                           accepted_by="reference" if ok_a[i] else "package", **result))

    gap = np.abs(ref_bounds - pkg_bounds)
    side, label = np.unravel_index(gap.argmax(), gap.shape)
    return dict(
        population=population, rep=int(row.rep), data_seed=int(row.data), bootstrap_seed=seed,
        datasets_checked=ref.N_REPS, stream_seeds_checked=ref.N_REPS * len(ref.SEED_NAMES),
        paired_bootstrap_counts_checked=count, minimum_usable=ref.BOOTSTRAP_MIN_USABLE,
        reference_usable=int(ok_a.sum()), package_usable=int(ok_b.sum()),
        reference_failures=left.failures, package_failures=right.failures,
        max_abs_point_difference=float(np.max(np.abs(expected["estimate"] - fit.estimate))),
        max_abs_shared_fit_difference=float(np.max(np.abs(a[shared] - b[shared]))),
        max_abs_shared_interval_difference=float(np.max(np.abs(common_a - common_b))),
        max_abs_interval_difference=float(gap.max()),
        endpoints_outside_tolerance=int(np.count_nonzero(gap > CHECK_TOLERANCE)),
        largest_gap=dict(endpoint=("lower", "upper")[side], class_number=int(label + 1),
                         reference=float(ref_bounds[side, label]), package=float(pkg_bounds[side, label])),
        independent_checks=checks,
    )


def check(directory):
    for name, expected in HASHES.items():
        if sha256(directory / name) != expected:
            raise ValueError(f"Reference checksum mismatch for {name}")
    scenarios = k20_reference_scenarios()
    cases = []
    for population, name, rep in (("matched", "k20_matched.py", 20),
                                  ("label_shift", "k20_transfer.py", 146)):
        ref = reference_module(directory, name)
        row = _simulation(ref, population, scenarios[population], rep)
        cases.append(_replay(ref, population, row))
    return dict(
        scope="All K=20 simulated counts and seed streams. Ordinary CCC intervals on two "
              "selected samples only. These examples do not estimate a failure rate.",
        indexing="Replication IDs start at zero. Draw and class numbers start at one.",
        reference_sha256=HASHES, numpy=np.__version__, scipy=scipy.__version__,
        absolute_tolerance=CHECK_TOLERANCE, cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = check(args.reference_dir.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for case in report["cases"]:
        if (max(case["max_abs_point_difference"], case["max_abs_shared_fit_difference"],
                case["max_abs_shared_interval_difference"]) > CHECK_TOLERANCE
                or not all(item["checks_pass"] for item in case["independent_checks"])):
            raise SystemExit("Check shared fits and numerical certificates in the report.")
