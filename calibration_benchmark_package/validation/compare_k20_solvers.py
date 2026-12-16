"""Compare package and reference active-set solvers on identical inputs.

Run from the package directory, using its development environment::

    ../.venv/bin/python validation/compare_k20_solvers.py \
        --reference-dir /path/to/read-only/k20 \
        --output docs/k20_solver_comparison.json

The reference directory must contain the three unmodified files named in
REFERENCE_HASHES. Only selected function and
constant definitions are loaded by AST; neither reference program is imported
or run. This is a finite numerical comparison, not a coverage study or a proof
that the two numerical algorithms agree on all inputs.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from copy import deepcopy
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

# Keep this small standalone audit from oversubscribing BLAS worker threads.
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy.optimize import linprog, minimize  # noqa: E402

from calibration_benchmark import _multiclass_numerics as package_numerics  # noqa: E402


REFERENCE_HASHES = {
    "k20_matched.py": "a8d7a70256f6f0875ccd21f5a246315be3445b3309964fde00f690165e18f55a",
    "k20_transfer.py": "c6c76cb4decf563ce047c9d628482a62cb7419446dc27620b9ec4db2f23619ad",
    "va_k20_ml.csv": "0e64a2cd25791f1df5c07ad2e0d93e6bbab98e9dbefb6a15d02f26ba56f9c9c9",
}
REFERENCE_FUNCTIONS = (
    "clean_simplex", "simplex_kkt_error", "active_set_least_squares",
    "minimum_norm_at_fit", "ccc_simplex_least_squares_single",
    "clean_simplex_roundoff", "ccc_constrained_correction",
)
CHECK_TOLERANCE = 1e-8
POINT_COMPARISON_TOLERANCE = 1e-6


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_reference(directory):
    """Verify exact source bytes before evaluating selected definitions."""
    directory = Path(directory)
    for filename, expected in REFERENCE_HASHES.items():
        observed = sha256(directory / filename)
        if observed != expected:
            raise ValueError(f"Reference SHA-256 mismatch for {filename}: {observed}")
    matched = ast.parse((directory / "k20_matched.py").read_text())
    transfer = ast.parse((directory / "k20_transfer.py").read_text())
    functions = {n.name: n for n in matched.body if isinstance(n, ast.FunctionDef)}
    shift_functions = {n.name: n for n in transfer.body if isinstance(n, ast.FunctionDef)}
    def implementation(node):
        node = deepcopy(node)
        if ast.get_docstring(node) is not None:
            node.body = node.body[1:]
        return ast.dump(node)

    # One comparison covers both programs only because these definitions agree.
    for name in REFERENCE_FUNCTIONS:
        if implementation(functions[name]) != implementation(shift_functions[name]):
            raise ValueError(f"Matched and transfer reference solvers differ: {name}")
    selected = [functions[name] for name in REFERENCE_FUNCTIONS]
    namespace = {"np": np, "linprog": linprog, "minimize": minimize,
                 "K": 20, "SOLVER_TOL": 1e-10}
    exec(compile(ast.Module(body=selected, type_ignores=[]),
                 str(directory / "k20_matched.py"), "exec"), namespace)

    def constant(tree, name):
        node = next(n for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
        return eval(compile(ast.Expression(node.value), "<verified reference constant>",
                            "eval"), {"np": np})

    with (directory / "va_k20_ml.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    columns, labels = rows[0][1:], [row[0] for row in rows[1:]]
    matrix = np.array([row[1:] for row in rows[1:]], dtype=float)
    matrix = matrix[:, [columns.index(label) for label in labels]]
    matrix /= matrix.sum(axis=1, keepdims=True)
    return namespace["ccc_constrained_correction"], constant(matched, "PI"), \
        constant(transfer, "RHO"), matrix


def input_digest(q, matrix):
    payload = np.concatenate([q, matrix.ravel()]).astype("<f8", copy=False)
    return hashlib.sha256(payload.tobytes()).hexdigest()


def build_cases(prevalence, shifted_prevalence, population_matrix, seed, reps, draws):
    """Use the source seed rule and shared bootstrap/component draws."""
    k, n, m = 20, 20000, 1000
    eta = np.full((k, k), 20 * .05 / (k - 1))
    np.fill_diagonal(eta, 20 * .95)
    cases = []

    def add(name, family, q, matrix, expected=None):
        cases.append(dict(name=name, family=family, q=np.asarray(q, dtype=float),
                          matrix=np.asarray(matrix, dtype=float), expected=expected))

    for population, rho in (("matched", prevalence), ("label_shift", shifted_prevalence)):
        for rep in range(reps):
            children = np.random.SeedSequence([seed, k, n, m, rep]).spawn(5)
            seeds = [int(child.generate_state(1, dtype=np.uint32)[0]) or 1
                     for child in children]
            data_rng = np.random.default_rng(seeds[0])
            target = data_rng.multinomial(n, population_matrix.T @ prevalence)
            calibration = data_rng.multinomial(
                m, (rho[:, None] * population_matrix).ravel()).reshape(k, k)
            prefix = f"{population}/rep{rep}"
            for method, prior in (("CCC", None), ("Shrinkage-CCC", eta)):
                matrix = package_numerics.ccc_calibration_matrix(calibration, prior)
                add(f"{prefix}/{method}/point", "study_point", target / n, matrix)
            bootstrap_rng = np.random.default_rng(seeds[1])
            target_draws = bootstrap_rng.multinomial(n, target / n, size=draws)
            calibration_draws = bootstrap_rng.multinomial(
                m, (calibration / m).ravel(), size=draws).reshape(draws, k, k)
            for index, (v, c) in enumerate(zip(target_draws, calibration_draws)):
                for method, prior in (("CCC", None), ("Shrinkage-CCC", eta)):
                    add(f"{prefix}/{method}/bootstrap{index}", "study_bootstrap",
                        v / n, package_numerics.ccc_calibration_matrix(c, prior))
            component_rng = np.random.default_rng(seeds[2])
            q_draws = component_rng.dirichlet(target + 1, size=draws)
            matrix_draws = np.stack([
                component_rng.dirichlet(calibration[row] + 1, size=draws)
                for row in range(k)], axis=1)
            for index, (q, matrix) in enumerate(zip(q_draws, matrix_draws)):
                add(f"{prefix}/BMP/component{index}", "study_component", q, matrix)

    rng = np.random.default_rng(np.random.SeedSequence([seed, 991]))
    identity = np.eye(k)
    add("stress/identity_interior", "stress", prevalence, identity, prevalence)
    boundary = np.zeros(k)
    boundary[[0, 4, 19]] = [.25, .5, .25]
    add("stress/identity_boundary", "stress", boundary, identity, boundary)
    duplicate = identity.copy()
    duplicate[1] = duplicate[0]
    q = np.zeros(k)
    q[[0, 1, 19]] = [7 / 12, 2 / 12, 3 / 12]
    expected = q + q[1] / (k - 1)
    expected[0] /= 2
    expected[1] = expected[0]
    add("stress/duplicate_rows_incompatible_prediction", "stress", q, duplicate, expected)
    equal_rows = np.full((k, k), 1 / k)
    add("stress/all_rows_identical", "stress", prevalence, equal_rows, np.full(k, 1 / k))
    blocks = np.zeros((k, k))
    for block in range(5):
        blocks[block * 4:(block + 1) * 4, block] = 1
    block_q = np.r_[np.array([.05, .15, .2, .25, .35]), np.zeros(k - 5)]
    block_expected = np.repeat(block_q[:5] / 4, 4)
    add("stress/five_identifiable_groups", "stress", block_q, blocks, block_expected)
    # A full-rank matrix with nearly identical rows: small prediction residual
    # differences can coexist with substantial prevalence differences.
    near = (1 - 1e-7) * equal_rows + 1e-7 * identity
    add("stress/nearly_identical_rows_feasible", "stress", near.T @ prevalence, near,
        prevalence)
    add("stress/nearly_identical_rows_boundary", "stress", boundary, near)
    nearly_duplicate = duplicate.copy()
    nearly_duplicate[1] = (1 - 1e-8) * duplicate[0] + 1e-8 * identity[1]
    add("stress/nearly_duplicate_rows", "stress", q, nearly_duplicate)
    for population, rho in (("matched", prevalence), ("label_shift", shifted_prevalence)):
        sparse_c = rng.multinomial(40, (rho[:, None] * population_matrix).ravel()).reshape(k, k)
        sparse_v = rng.multinomial(n, population_matrix.T @ prevalence)
        for method, prior in (("CCC", None), ("Shrinkage-CCC", eta)):
            add(f"stress/{population}/m40/{method}", "stress", sparse_v / n,
                package_numerics.ccc_calibration_matrix(sparse_c, prior))
    for index in range(4):
        # Rank-five mixtures without identical rows exercise constrained
        # minimum-norm solutions beyond the analytically simple grouped case.
        latent = rng.dirichlet(np.full(5, .5), size=k)
        channels = rng.dirichlet(np.full(k, .5), size=5)
        rank_five = latent @ channels
        add(f"stress/rank5_mixture{index}/feasible", "stress",
            rank_five.T @ prevalence, rank_five)
        add(f"stress/rank5_mixture{index}/incompatible", "stress",
            rng.dirichlet(np.full(k, .1)), rank_five)
    return cases


def check_solution(q, matrix, point):
    """Independently check simplex feasibility and both convex optimality conditions."""
    point = np.asarray(point, dtype=float)
    if point.shape != q.shape or not np.isfinite(point).all():
        raise ArithmeticError("Returned prevalence vector has invalid shape or values")
    design = matrix.T
    residual = design @ point - q
    gradient = design.T @ residual
    feasibility = max(abs(point.sum() - 1), max(0., -float(point.min())),
                      max(0., float(point.max()) - 1))
    kkt = max(0., float(gradient @ point - gradient.min()))
    result = dict(point=point.tolist(), residual_squared=float(residual @ residual),
                  norm_squared=float(point @ point), simplex_error=float(feasibility),
                  least_squares_kkt_error=kkt)
    full_rank = np.linalg.matrix_rank(design) == len(point)
    result["minimum_norm_check"] = "unique_full_rank_fit"
    norm_gap = 0.
    if not full_rank:
        equality = np.vstack((design, np.ones(len(point))))
        _, singular, vt = np.linalg.svd(equality, full_matrices=False)
        rank = np.sum(singular > singular[0] * max(equality.shape) * np.finfo(float).eps)
        basis = vt[:rank]
        certificate = linprog(point, A_eq=basis, b_eq=basis @ point,
                              bounds=(0, 1), method="highs",
                              options=dict(primal_feasibility_tolerance=1e-10,
                                           dual_feasibility_tolerance=1e-10))
        if not certificate.success:
            result["minimum_norm_check"] = "certificate_failed"
            result["minimum_norm_certificate_message"] = str(certificate.message)
            norm_gap = float("inf")
        else:
            norm_gap = max(0., float(point @ point - certificate.fun))
            result["minimum_norm_check"] = "fixed_fit_linear_optimality_certificate"
    result["minimum_norm_kkt_gap"] = norm_gap if np.isfinite(norm_gap) else None
    result["checks_pass"] = bool(max(feasibility, kkt, norm_gap) <= CHECK_TOLERANCE)
    return result


def run_solver(solver, case):
    started = perf_counter()
    try:
        point = solver(case["q"].copy(), case["matrix"].copy())
    except Exception as exc:
        return dict(success=False, seconds=perf_counter() - started,
                    error=f"{type(exc).__name__}: {exc}")
    seconds = perf_counter() - started
    try:
        result = check_solution(case["q"], case["matrix"], point)
        result.update(success=True, seconds=seconds)
        if case["expected"] is not None:
            result["max_expected_point_error"] = float(np.max(np.abs(point - case["expected"])))
            result["checks_pass"] = bool(result["checks_pass"] and
                result["max_expected_point_error"] <= POINT_COMPARISON_TOLERANCE)
        return result
    except Exception as exc:
        return dict(success=True, checks_pass=False, seconds=seconds,
                    validation_error=f"{type(exc).__name__}: {exc}")


def summarize(rows):
    summary = dict(cases=len(rows), by_family=dict(Counter(row["family"] for row in rows)))
    for solver in ("package", "reference_active_set"):
        results = [row[solver] for row in rows]
        summary[solver] = dict(
            successes=sum(r["success"] for r in results),
            failures=sum(not r["success"] for r in results),
            failed_independent_checks=sum(r["success"] and not r.get("checks_pass", False)
                                          for r in results),
            total_solver_seconds=sum(r["seconds"] for r in results),
            median_solver_seconds=float(np.median([r["seconds"] for r in results])),
            failures_by_case={row["name"]: row[solver].get("error", row[solver].get("validation_error"))
                              for row in rows if not row[solver]["success"] or
                              not row[solver].get("checks_pass", False)},
        )
    paired = [row for row in rows if "comparison" in row]
    summary["both_succeeded"] = len(paired)
    for field in ("point_max_abs_difference", "fitted_prediction_max_abs_difference",
                  "residual_squared_difference", "norm_squared_difference"):
        summary["max_" + field] = max((r["comparison"][field] for r in paired), default=None)
    summary["point_differences_above_tolerance"] = [
        row["name"] for row in paired
        if row["comparison"]["point_max_abs_difference"] > POINT_COMPARISON_TOLERANCE]
    return summary


def audit(reference_dir, *, seed=2026, reps=2, draws=8):
    reference, prevalence, rho, matrix = load_reference(reference_dir)
    cases = build_cases(prevalence, rho, matrix, seed, reps, draws)
    solvers = {"package": package_numerics.ccc_constrained_correction,
               "reference_active_set": reference}
    # Warm up common numerical-library paths before measuring the cases.
    for solver in solvers.values():
        try:
            solver(cases[-1]["q"].copy(), cases[-1]["matrix"].copy())
        except ArithmeticError:
            pass
    rows = []
    for index, case in enumerate(cases):
        row = dict(name=case["name"], family=case["family"],
                   input_sha256=input_digest(case["q"], case["matrix"]),
                   matrix_rank=int(np.linalg.matrix_rank(case["matrix"])),
                   matrix_condition_number=float(np.linalg.cond(case["matrix"])))
        if not np.isfinite(row["matrix_condition_number"]):
            row["matrix_condition_number"] = None
        order = list(solvers) if index % 2 == 0 else list(reversed(solvers))
        for name in order:
            row[name] = run_solver(solvers[name], case)
        if all("point" in row[name] for name in solvers):
            left, right = (np.array(row[name]["point"]) for name in solvers)
            row["comparison"] = dict(
                point_max_abs_difference=float(np.max(np.abs(left - right))),
                fitted_prediction_max_abs_difference=float(np.max(np.abs(case["matrix"].T @ (left - right)))),
                residual_squared_difference=abs(row["package"]["residual_squared"] - row["reference_active_set"]["residual_squared"]),
                norm_squared_difference=abs(row["package"]["norm_squared"] - row["reference_active_set"]["norm_squared"]),
            )
        rows.append(row)
    package_file = Path(inspect.getfile(package_numerics))
    return dict(
        schema_version=2,
        reference=dict(sha256=REFERENCE_HASHES,
                       extraction="AST-selected solver definitions; matched/transfer equality checked"),
        package_solver=dict(module="calibration_benchmark._multiclass_numerics",
                            sha256=sha256(package_file)),
        environment=dict(python=platform.python_version(), numpy=np.__version__,
                         scipy=scipy.__version__, platform=platform.platform(), blas_threads=1),
        settings=dict(seed=seed, replications_per_population=reps, bootstrap_draws=draws,
                      component_draws=draws, n_target=20000, n_calibration=1000,
                      audit_input_seed_rule="SeedSequence([seed, K, n_target, n_calibration, rep]).spawn(5); uint32 child seeds",
                      audit_input_seed_rule_source="Verified K=20 reference scripts; identical inputs supplied to both deterministic solvers",
                      package_benchmark_seed_rule="SeedSequence([seed, K, n_target, n_calibration, rep]).spawn(5)",
                      stress_case_seed_rule="SeedSequence([seed, 991])",
                      independent_check_tolerance=CHECK_TOLERANCE,
                      point_comparison_tolerance=POINT_COMPARISON_TOLERANCE),
        scope=["CCC, shrinkage-CCC and BMP correction steps on shared inputs",
               "matched and label-shift samples, plus sparse, singular and nearly singular stress cases",
               "analytical expected solutions for selected stress cases",
               "timings exclude independent certificate checks; alternate solver order"],
        limitations=["Small deterministic audit; no coverage or full-study reproduction claim",
                     "Timing is one observation per case, not a stable performance benchmark",
                     "Reduced draw budgets are shared by both solvers; they do not reproduce the production bootstrap or BMP trajectory",
                     "A small residual difference need not imply a small prevalence difference for ill-conditioned matrices",
                     "MLE, Stan, and bootstrap acceptance policies are outside this solver-only comparison",
                     "The package solver is not modified by this audit"],
        summary=summarize(rows), cases=rows,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--draws", type=int, default=8)
    args = parser.parse_args(argv)
    if args.seed < 0 or args.reps < 1 or args.draws < 1:
        parser.error("seed must be nonnegative; reps and draws must be positive")
    report = audit(args.reference_dir, seed=args.seed, reps=args.reps, draws=args.draws)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2))
    if report["summary"]["point_differences_above_tolerance"]:
        return 1
    if any(report["summary"][name]["failures"] or
           report["summary"][name]["failed_independent_checks"]
           for name in ("package", "reference_active_set")):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
