"""Reproduce the three historical stratified binary notebook experiments.

Calculations are private; these experiment runners return ``BenchmarkResult``
tables with the original E labels and legacy column names. Use ``save_benchmark``
to export them. No notebook, file or global random generator is used at runtime.
"""
from __future__ import annotations

from collections.abc import Mapping
from itertools import product
import platform

import numpy as np
import pandas as pd
import scipy
from scipy.stats import norm

from ._historical_binary import (
    _interval_comparison_cell, _sensitivity_cell, _simulate_setting, _summarize_cimh_cell,
)
from ._result import BenchmarkResult
from ._utils import _MAX_EXACT_COUNT, _interval_probs, _positive_int, _real
from .simulation import _probability, _size_grid

__all__ = ["run_historical_benchmark", "run_historical_interval_comparison",
           "run_historical_shrinkage_sensitivity", "summarize_historical_performance"]

_SCENARIOS = {
    "B1": {"pi": .20, "f": .10, "t": .70},
    "B2": {"pi": .01, "f": .10, "t": .70},
    "B3": {"pi": .20, "f": .40, "t": .70},
    "B4": {"pi": .20, "f": .10, "t": .40},
}
_METHODS = ["E0", "E1/E2", "E3", "E4", "E5", "E6", "E7"]
_CONDITIONS = [("Sufficient", 5000, 200, "S"),
               ("Calibration-limited", 5000, 100, "C"),
               ("Target-limited", 500, 200, "T"),
               ("Middle", 1500, 150, "M")]


def _configuration(mode, *, n_reps, bootstrap_draws, component_draws, iterations,
                   burn_in, thin, seed, scenarios, n_grid, ncal_grid,
                   confidence_level, strength, anchor_epsilon, comparison=False):
    if mode not in ("quick", "full"):
        raise ValueError("mode must be 'quick' or 'full'")
    quick = mode == "quick"
    defaults = {"n_reps": (50 if comparison else 8) if quick else 2000,
                "bootstrap_draws": 100 if quick else 1500,
                "component_draws": 200 if quick else 4000}
    supplied = {"n_reps": n_reps, "bootstrap_draws": bootstrap_draws,
                "component_draws": component_draws}
    budgets = {name: _positive_int(defaults[name] if value is None else value, name,
                                  minimum=1 if name == "n_reps" else 2)
               for name, value in supplied.items()}
    seed = _positive_int(seed, "seed", minimum=0)
    thin = _positive_int(thin, "thin")
    if scenarios is None:
        scenarios = _SCENARIOS
    if not isinstance(scenarios, Mapping) or not scenarios:
        raise ValueError("scenarios must be a nonempty mapping of names to pi/f/t")
    specs = {}
    for name, spec in scenarios.items():
        if not isinstance(name, str) or not name or not isinstance(spec, Mapping):
            raise ValueError("scenario names must be nonempty strings with mapping values")
        if not {"pi", "f", "t"}.issubset(spec) or set(spec) - {"pi", "f", "t", "description"}:
            raise ValueError("each scenario requires pi, f, t and optional description")
        specs[name] = {key: _probability(spec[key], key) for key in ("pi", "f", "t")}
        if "description" in spec:
            specs[name]["description"] = str(spec["description"])
    strength = _real(strength, "strength")
    anchor_epsilon = _real(anchor_epsilon, "anchor_epsilon")
    if strength <= 0 or not 0 < anchor_epsilon < .5:
        raise ValueError("strength must be positive and anchor_epsilon must be in (0,.5)")
    target_sizes = _size_grid(([500] if quick else [500, 1500, 5000]) if n_grid is None
                              else n_grid, "n_grid")
    cal_sizes = _size_grid(([100] if quick else [100, 150, 200]) if ncal_grid is None
                           else ncal_grid, "ncal_grid")
    cimh_budgets = {}
    for name in specs:
        default_iterations = (600 if name == "B2" else 300) if quick else (
            13000 if name == "B2" else 4000)
        it = _positive_int(default_iterations if iterations is None else iterations, "iterations", minimum=2)
        warmup = _positive_int((100 if quick else 1000) if burn_in is None else burn_in,
                              "burn_in", minimum=0)
        if warmup >= it or len(range(warmup, it, thin)) < 4:
            raise ValueError("CIMH settings must retain at least four draws after burn_in")
        cimh_budgets[name] = {"iterations": it, "burn_in": warmup, "thin": thin,
                              "retained_draws": len(range(warmup, it, thin))}
    return {**budgets, "run_mode": mode, "seed": seed, "scenarios": specs,
            "N_grid": target_sizes, "ncal_grid": cal_sizes,
            "confidence_level": float(confidence_level),
            "interval_probs": list(_interval_probs(confidence_level)),
            "strength": strength, "anchor_epsilon": anchor_epsilon,
            "cimh_budgets": cimh_budgets, "calibration_design": "stratified",
            "schema": "historical_binary_v1", "boundary_eps": .005,
            "software": {"python": platform.python_version(), "numpy": np.__version__,
                         "scipy": scipy.__version__, "pandas": pd.__version__},
            "likelihood": "target predictions and conditional calibration rows; no prevalence row-total factor",
            "bootstrap_missing_draw_policy": "historical nanquantile over finite draws",
            "seed_scheme": "SeedSequence([seed,setting_index]).spawn(5); data/bootstrap/components/E6/E7",
            "setting_order": "scenario insertion order, then N_grid, then ncal_grid",
            "sample_size_note": "ncal is the fixed size of EACH class; calibration total is 2*ncal"}


def _count_table(frame):
    columns = ["scenario", "N", "ncal", "rep", "pi_true", "f_true", "t_true", "q_true",
               "V1", "C0_1", "C1_1", "qhat", "fhat", "that"]
    counts = frame[columns].drop_duplicates(["scenario", "N", "ncal", "rep"]).reset_index(drop=True)
    counts["V0"] = counts["N"] - counts["V1"]
    counts["C0_0"] = counts["ncal"] - counts["C0_1"]
    counts["C1_0"] = counts["ncal"] - counts["C1_1"]
    return counts


def run_historical_benchmark(
    mode="quick", *, n_reps=None, bootstrap_draws=None, component_draws=None,
    iterations=None, burn_in=None, thin=1, seed=2026, scenarios=None,
    n_grid=None, ncal_grid=None, confidence_level=.95, strength=20.,
    anchor_epsilon=.05,
) -> BenchmarkResult:
    """Run original binary E0–E7 with fixed calibration class quotas.

    Full defaults reproduce the notebook's 36 cells, 2,000 replicates per cell,
    1,500 bootstrap and 4,000 component draws. B2 has 13,000 CIMH iterations;
    other scenarios have 4,000; both discard 1,000. Quick defaults reproduce
    its smoke run (four cells, eight replicates). Override budgets for tests.

    E0 has no interval. E3/E4 share bootstrap draws. Historical bootstrap uses
    finite-draw quantiles; flags are retained and never filter estimates. CIMH
    has one chain per replicate and descriptive split-half diagnostics.

    Seed trajectories depend on the original batch sizes and cell order.
    Changing ``n_reps`` does not preserve full-run prefixes. No files are
    written. Return tables use legacy ``estimate,ci_low,ci_high,method`` columns;
    they are not the modern evaluation module's input schema.
    """
    cfg = _configuration(mode, n_reps=n_reps, bootstrap_draws=bootstrap_draws,
                         component_draws=component_draws, iterations=iterations,
                         burn_in=burn_in, thin=thin, seed=seed, scenarios=scenarios,
                         n_grid=n_grid, ncal_grid=ncal_grid, confidence_level=confidence_level,
                         strength=strength, anchor_epsilon=anchor_epsilon)
    cfg.update(version="prevalence_binary_e0_e7_cimh_v2", methods=list(_METHODS),
               source="notebooks/prevalence_binary_e0_e7_cimh_v2.ipynb")
    frames, diagnostics = [], []
    cells = product(cfg["scenarios"].items(), cfg["N_grid"], cfg["ncal_grid"])
    for index, ((name, spec), N, ncal) in enumerate(cells):
        frame, diagnostic = _simulate_setting(
            name, spec, N, ncal, cfg["n_reps"], cfg["bootstrap_draws"],
            cfg["component_draws"], np.random.SeedSequence([cfg["seed"], index]), cfg=cfg)
        frames.append(frame)
        diagnostics.append(diagnostic)
    rows = pd.concat(frames, ignore_index=True)
    return BenchmarkResult(rows, _count_table(rows), pd.concat(diagnostics, ignore_index=True), cfg)


def run_historical_interval_comparison(
    mode="quick", *, n_reps=None, bootstrap_draws=None, seed=2026,
    scenarios=None, n_grid=None, ncal_grid=None, confidence_level=.95,
) -> BenchmarkResult:
    """Reproduce E3 bootstrap versus projected raw-Wald interval comparison.

    Full defaults are 36 cells × 2,000 datasets; quick defaults are four cells
    × 50 datasets. Both intervals use the same projected point estimate and
    observed data. Failed intervals count as uncovered in the historical
    ``covered`` column. Full replicate rows were not supplied in the archive;
    this runner regenerates them directly from the original seed scheme.
    """
    cfg = _configuration(mode, n_reps=n_reps, bootstrap_draws=bootstrap_draws,
                         component_draws=None, iterations=None, burn_in=None, thin=1,
                         seed=seed, scenarios=scenarios, n_grid=n_grid, ncal_grid=ncal_grid,
                         confidence_level=confidence_level, strength=20., anchor_epsilon=.05,
                         comparison=True)
    methods = ["E3 bootstrap CI", "E3 asymptotic CI"]
    cfg.update(version="e3_bootstrap_asymptotic_validation", methods=methods,
               source="notebooks/e3_bootstrap_asymptotic_validation.ipynb")
    frames = []
    for index, ((name, spec), N, ncal) in enumerate(product(
            cfg["scenarios"].items(), cfg["N_grid"], cfg["ncal_grid"])):
        frames.append(_interval_comparison_cell(
            name, spec, N, ncal, cfg["n_reps"], cfg["bootstrap_draws"],
            np.random.SeedSequence([cfg["seed"], index]), probs=cfg["interval_probs"]))
    rows = pd.concat(frames, ignore_index=True)
    rows["method"] = pd.Categorical(rows["method"], methods, ordered=True)
    rows = rows.sort_values(["scenario", "N", "ncal", "rep", "method"]).reset_index(drop=True)
    return BenchmarkResult(rows, _count_table(rows), pd.DataFrame(columns=["method"]), cfg)


def run_historical_shrinkage_sensitivity(
    source, *, strengths=(5., 20., 50.), seed=20260823, bootstrap_draws=None,
    iterations=None, burn_in=None, thin=None, confidence_level=None,
    anchor_epsilon=.05,
) -> BenchmarkResult:
    """Refit historical E4/E7 on one common source experiment at each strength.

    ``source`` is a historical ``BenchmarkResult`` or its legacy replicate/count
    DataFrame. Each dataset must supply scenario,N,ncal,rep, true parameters,
    V1,C0_1,C1_1 and observed rates. The runner validates duplicate count records,
    never regenerates source data and uses sorted scenario/N/ncal order as the
    original sensitivity notebook. It retains all strengths and all diagnostics.
    Use lambda=20 as the reference when comparing the saved metric summaries.

    A bare DataFrame uses full sampling budgets unless explicitly overridden.
    Passing a BenchmarkResult inherits its mode and source budgets. Each
    explicitly supplied sampling option overrides only that option; omitted
    options, including ``thin=None``, retain the source setting. No disk I/O.
    """
    source_config = source.config if isinstance(source, BenchmarkResult) else {}
    frame = source.replicates if isinstance(source, BenchmarkResult) else source
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("source must contain a nonempty historical DataFrame")
    if source_config and source_config.get("calibration_design") != "stratified":
        raise ValueError("source must use stratified calibration")
    columns = ["scenario", "N", "ncal", "rep", "pi_true", "f_true", "t_true", "q_true",
               "V1", "C0_1", "C1_1", "qhat", "fhat", "that"]
    missing = set(columns) - set(frame)
    if missing:
        raise ValueError(f"source is missing columns: {sorted(missing)}")
    rows = frame[columns].copy()
    if not rows["scenario"].map(lambda value: isinstance(value, str) and bool(value)).all():
        raise ValueError("source scenario names must be nonempty strings without missing values")
    for column in ("N", "ncal", "rep", "V1", "C0_1", "C1_1"):
        if rows[column].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"source {column} cannot contain booleans")
        values = rows[column].to_numpy(dtype=float)
        if (not np.isfinite(values).all() or (values != np.floor(values)).any()
                or (values < 0).any() or (values > _MAX_EXACT_COUNT).any()):
            raise ValueError(f"source {column} must contain nonnegative exact integers at most 2**53-1")
        rows[column] = values.astype(np.int64)
    rows = rows.drop_duplicates()
    keys = ["scenario", "N", "ncal", "rep"]
    if rows.duplicated(keys).any():
        raise ValueError("source methods disagree on counts or truth for a shared dataset")
    rows = rows.sort_values(keys).reset_index(drop=True)
    if (rows[["N", "ncal"]] <= 0).any().any():
        raise ValueError("source sample sizes must be positive")
    for count, size, rate in (("V1", "N", "qhat"), ("C0_1", "ncal", "fhat"), ("C1_1", "ncal", "that")):
        if (rows[count] > rows[size]).any() or not np.allclose(rows[rate], rows[count] / rows[size], rtol=0, atol=1e-14):
            raise ValueError("source counts and observed rates are inconsistent")
    try:
        strengths = tuple(_real(value, "strength") for value in strengths)
    except TypeError as error:
        raise ValueError("strengths must be a nonempty sequence") from error
    if not strengths or len(set(strengths)) != len(strengths) or min(strengths) <= 0:
        raise ValueError("strengths must be distinct positive values")
    scenarios = {}
    for name, group in rows.groupby("scenario", sort=True, observed=True):
        truth = group[["pi_true", "f_true", "t_true"]].drop_duplicates()
        if len(truth) != 1:
            raise ValueError("each source scenario must have one fixed set of true parameters")
        scenarios[str(name)] = dict(zip(("pi", "f", "t"), truth.iloc[0]))
        expected_q = truth.iloc[0].f_true + (truth.iloc[0].t_true - truth.iloc[0].f_true) * truth.iloc[0].pi_true
        if not np.allclose(group["q_true"], expected_q, rtol=0, atol=1e-14):
            raise ValueError("source q_true is inconsistent with pi_true,f_true,t_true")
    inherited = source_config.get("cimh_budgets")
    cfg = _configuration(
        source_config.get("run_mode", "full"), n_reps=1,
        bootstrap_draws=source_config.get("bootstrap_draws") if bootstrap_draws is None else bootstrap_draws,
        component_draws=None, iterations=None if inherited else iterations,
        burn_in=None if inherited else burn_in, thin=1 if inherited or thin is None else thin,
        seed=seed, scenarios=scenarios, n_grid=sorted(rows.N.unique()), ncal_grid=sorted(rows.ncal.unique()),
        confidence_level=source_config.get("confidence_level", .95) if confidence_level is None else confidence_level,
        strength=20., anchor_epsilon=anchor_epsilon)
    if inherited:
        # Preserve each scenario's original budget when changing one setting.
        # In particular, overriding only thinning must not reset custom warmup.
        cimh_budgets = {}
        for name in scenarios:
            if name not in inherited:
                raise ValueError(f"source is missing its CIMH budget for {name!r}")
            prior_budget = inherited[name]
            it = _positive_int(prior_budget["iterations"] if iterations is None else iterations,
                               "iterations", minimum=2)
            warmup = _positive_int(prior_budget["burn_in"] if burn_in is None else burn_in,
                                   "burn_in", minimum=0)
            thinning = _positive_int(prior_budget["thin"] if thin is None else thin, "thin")
            retained = len(range(warmup, it, thinning))
            if warmup >= it or retained < 4:
                raise ValueError("CIMH settings must retain at least four draws after burn_in")
            cimh_budgets[name] = {"iterations": it, "burn_in": warmup, "thin": thinning,
                                  "retained_draws": retained}
        cfg["cimh_budgets"] = cimh_budgets
    cfg.update(version="prevalence_binary_shrinkage_sensitivity_v1", methods=["E4", "E7"],
               source="notebooks/shrinkage_sensitivity_e4_e7.ipynb", lambda_grid=list(strengths),
               source_seed=source_config.get("seed"), reference_lambda=20.,
               n_reps_by_cell=[{"scenario": str(name), "N": int(N), "ncal": int(ncal), "n_reps": len(cell)}
                               for (name, N, ncal), cell in rows.groupby(["scenario", "N", "ncal"], sort=True, observed=True)],
               seed_scheme="SeedSequence([seed,setting_index]).spawn(1+len(strengths)); shared bootstrap then E7 by strength",
               setting_order="sorted scenario,N,ncal; source data retained")
    cfg.pop("n_reps")
    frames, diagnostics = [], []
    for index, (_, cell) in enumerate(rows.groupby(["scenario", "N", "ncal"], sort=True, observed=True)):
        result, diag = _sensitivity_cell(cell, index, strengths=strengths, cfg=cfg)
        frames.append(result)
        diagnostics.append(diag)
    return BenchmarkResult(pd.concat(frames, ignore_index=True), rows,
                           pd.concat(diagnostics, ignore_index=True), cfg)


def _summarize_historical_group(group, *, interval_comparison=False, sensitivity=False):
    """Use the notebooks' unconditional coverage and finite error summaries."""
    estimates = group["estimate"].to_numpy(dtype=float)
    truth = group["pi_true"].to_numpy(dtype=float)
    errors = estimates - truth
    low, high = (group[column].to_numpy(dtype=float) for column in ("ci_low", "ci_high"))
    computed = np.isfinite(low) & np.isfinite(high)
    valid_interval = computed & (low <= high)
    covered = computed & (low <= truth) & (truth <= high)
    width = np.where(computed, high - low, np.nan)
    finite = np.isfinite(estimates)
    n = len(group)
    # Avoid RuntimeWarnings for all-missing columns while retaining NaN results.
    error_values = errors[np.isfinite(errors)]
    width_values = width[np.isfinite(width)]
    bias = float(error_values.mean()) if error_values.size else np.nan
    rmse = float(np.sqrt(np.mean(error_values**2))) if error_values.size else np.nan
    coverage = float(covered.mean())
    mean_width = float(width_values.mean()) if width_values.size else np.nan
    if interval_comparison:
        return {"reps": n, "pi_true": truth[0], "f_true": group.f_true.iloc[0],
                "t_true": group.t_true.iloc[0], "q_true": group.q_true.iloc[0],
                "youden_j": group.t_true.iloc[0] - group.f_true.iloc[0],
                "mean_estimate": float(estimates[finite].mean()) if finite.any() else np.nan,
                "bias": bias, "rmse": rmse, "coverage": coverage,
                "mcse_coverage": np.sqrt(coverage * (1 - coverage) / n),
                "mean_width": mean_width,
                "median_width": float(np.median(width_values)) if width_values.size else np.nan,
                "invalid_rate": float((~finite).mean())}
    if sensitivity:
        boundary = finite & ((estimates <= .005) | (estimates >= .995))
        return {"n_reps": n, "bias": bias, "rmse": rmse, "coverage": coverage,
                "mean_width": mean_width, "invalid_rate": float((~finite).mean()),
                "boundary_rate": float(boundary.mean()), "abs_bias": abs(bias)}
    no_interval = str(group.method.iloc[0]) == "E0"
    return {"rows": n, "invalid_rate": float((~finite).mean()), "bias": bias, "rmse": rmse,
            "outside_rate": float((finite & ((estimates < 0) | (estimates > 1))).mean()),
            "interval_computed_rate": np.nan if no_interval else float(computed.mean()),
            "valid_interval_rate": np.nan if no_interval else float(valid_interval.mean()),
            "coverage": np.nan if no_interval else coverage,
            "mean_width": np.nan if no_interval else mean_width}


def _summarize_groups(frame, keys, callback):
    records = []
    for values, group in frame.groupby(keys, observed=True, sort=True):
        record = dict(zip(keys, values))
        record.update(callback(group))
        records.append(record)
    return pd.DataFrame(records)


def _historical_pairwise(metrics):
    comparisons = [("E1/E2", "E3"), ("E3", "E4"), ("E4", "E7"),
                   ("E6", "E7"), ("E5", "E6"), ("E3", "E6")]
    records = []
    keys = ["scenario", "condition", "N", "ncal"]
    for values, group in metrics.groupby(keys, observed=True, sort=True):
        by_method = group.set_index("method")
        for left, right in comparisons:
            record = dict(zip(keys, values))
            record["comparison"] = f"{left} vs {right}"
            for metric, output in (("bias", "bias"), ("rmse", "rmse"),
                                   ("coverage", "coverage"), ("mean_width", "width")):
                record[f"right_minus_left_{output}"] = by_method.loc[right, metric] - by_method.loc[left, metric]
            records.append(record)
    return pd.DataFrame(records, columns=keys + ["comparison", "right_minus_left_bias",
                        "right_minus_left_rmse", "right_minus_left_coverage", "right_minus_left_width"])


def summarize_historical_performance(result: BenchmarkResult) -> dict[str, pd.DataFrame]:
    """Aggregate newly simulated legacy tables using source metric definitions.

    Main experiment returns ``cell_metrics`` for all cells,
    ``representative_metrics``, ``representative_pairs`` and
    ``cimh_cell_diagnostics`` plus representative diagnostics. Interval comparison returns ``e3_summary`` and
    ``e3_differences``. Sensitivity returns ``shrinkage_cells``,
    ``shrinkage_deltas`` (when lambda=20 is present), and CIMH diagnostics.
    Sensitivity also includes representative/calibration-limited contrasts,
    within-cell direction counts, and scenario diagnostic summaries.
    The representative conditions are the four original fixed sample-size pairs.

    Tables bearing the representative/e3/shrinkage figure names feed repository
    plotting functions directly. The original representative figures require the
    complete sample-size grid; quick runs intentionally have only a subset.
    Coverage divides by all simulated datasets, including failed intervals;
    widths and errors use finite observations, and failure rates remain explicit.
    E0's absent interval is represented by NaN, not zero coverage.
    Every returned DataFrame carries its confidence level in ``attrs``.
    Legacy diagnostic/count column names containing ``0_025``, ``0_975`` or
    ``095`` are retained for compatibility; their actual levels follow config.
    """
    if not isinstance(result, BenchmarkResult):
        raise TypeError("result must be a historical BenchmarkResult")
    if result.config.get("schema") != "historical_binary_v1":
        raise ValueError("result must have historical_binary_v1 schema")
    frame = result.replicates
    required = {"scenario", "N", "ncal", "rep", "method", "estimate", "pi_true",
                "ci_low", "ci_high", "f_true", "t_true", "q_true"}
    if frame.empty or not required.issubset(frame):
        raise ValueError("historical replicate table is empty or incomplete")
    keys = ["scenario", "N", "ncal", "method"]
    identity = keys + ["rep"] + (["lambda"] if "lambda" in frame else [])
    if frame.duplicated(identity).any():
        raise ValueError("duplicate historical method/replicate rows")
    tables = {}
    version = result.config.get("version")
    if version == "e3_bootstrap_asymptotic_validation":
        summary = _summarize_groups(frame, keys,
                    lambda g: _summarize_historical_group(g, interval_comparison=True))
        method_order = {name: i for i, name in enumerate(result.config["methods"])}
        summary["_method_order"] = summary.method.map(method_order)
        summary = summary.sort_values(["scenario", "ncal", "N", "_method_order"]).drop(columns="_method_order").reset_index(drop=True)
        wide = summary.pivot(index=["scenario", "N", "ncal"], columns="method",
                              values=["coverage", "mean_width"])
        wide.columns = [f"{metric}__{method}" for metric, method in wide.columns]
        differences = wide.reset_index()
        differences["coverage_boot_minus_asym"] = differences["coverage__E3 bootstrap CI"] - differences["coverage__E3 asymptotic CI"]
        differences["width_boot_minus_asym"] = differences["mean_width__E3 bootstrap CI"] - differences["mean_width__E3 asymptotic CI"]
        differences["width_boot_over_asym"] = differences["mean_width__E3 bootstrap CI"] / differences["mean_width__E3 asymptotic CI"]
        differences["abs_coverage_diff"] = differences.coverage_boot_minus_asym.abs()
        differences["abs_width_diff"] = differences.width_boot_minus_asym.abs()
        tables.update(e3_summary=summary, e3_differences=differences.sort_values(["scenario", "ncal", "N"]).reset_index(drop=True))
    elif version == "prevalence_binary_shrinkage_sensitivity_v1":
        cells = _summarize_groups(frame, keys + ["lambda"],
                                  lambda g: _summarize_historical_group(g, sensitivity=True))
        confidence = result.config["confidence_level"]
        radius = norm.isf((1 - confidence) / 2) * np.sqrt(confidence * (1 - confidence) / cells.n_reps)
        cells["coverage_class"] = np.select([cells.coverage < confidence - radius,
                                             cells.coverage > confidence + radius],
                                            ["below", "above"], default="within")
        tables["shrinkage_cells"] = cells
        reference = cells.loc[cells["lambda"] == 20.]
        if not reference.empty:
            metrics = ["bias", "abs_bias", "rmse", "coverage", "mean_width", "invalid_rate", "boundary_rate"]
            reference = reference[keys + metrics].rename(columns={name: f"{name}_lambda20" for name in metrics})
            deltas = cells.merge(reference, on=keys, validate="many_to_one")
            for metric in metrics:
                deltas[f"delta_{metric}_vs_lambda20"] = deltas[metric] - deltas[f"{metric}_lambda20"]
            deltas["delta_coverage_distance_vs_lambda20"] = (deltas.coverage - confidence).abs() - (deltas.coverage_lambda20 - confidence).abs()
            deltas["shrinkage_change"] = [f"weaker: lambda={value:g} vs 20" if value < 20 else
                                          f"stronger: lambda={value:g} vs 20" if value > 20 else
                                          "reference: lambda=20" for value in deltas["lambda"]]
            tables["shrinkage_deltas"] = deltas
            conditions = pd.DataFrame(_CONDITIONS, columns=["condition", "N", "ncal", "condition_code"])
            contrasts = deltas.loc[deltas["lambda"] != 20].merge(
                conditions, on=["N", "ncal"], validate="many_to_one")
            contrasts["_condition_order"] = contrasts.condition.map(
                {name: index for index, (name, *_) in enumerate(_CONDITIONS)})
            contrasts = contrasts.sort_values(["scenario", "_condition_order", "lambda", "method"]).drop(columns="_condition_order").reset_index(drop=True)
            tables["representative_cell_contrasts"] = contrasts
            tables["calibration_limited_contrasts"] = contrasts.loc[
                contrasts.condition == "Calibration-limited"].reset_index(drop=True)
            direction_keys = ["scenario", "method", "lambda", "shrinkage_change"]
            directions = []
            for values, group in contrasts.groupby(direction_keys, observed=True, sort=True):
                record = dict(zip(direction_keys, values))
                record.update(representative_cells=len(group),
                    abs_bias_reduced_cells=int((group.delta_abs_bias_vs_lambda20 < 0).sum()),
                    rmse_reduced_cells=int((group.delta_rmse_vs_lambda20 < 0).sum()),
                    coverage_closer_to_095_cells=int((group.delta_coverage_distance_vs_lambda20 < 0).sum()),
                    wider_interval_cells=int((group.delta_mean_width_vs_lambda20 > 0).sum()))
                directions.append(record)
            tables["representative_direction_counts"] = pd.DataFrame(directions,
                columns=direction_keys + ["representative_cells", "abs_bias_reduced_cells",
                "rmse_reduced_cells", "coverage_closer_to_095_cells", "wider_interval_cells"])
    elif version == "prevalence_binary_e0_e7_cimh_v2":
        cells = _summarize_groups(frame, keys, _summarize_historical_group)
        conditions = pd.DataFrame([row[:3] for row in _CONDITIONS],
                                   columns=["condition", "N", "ncal"])
        representative = cells.merge(conditions, on=["N", "ncal"], validate="many_to_one")
        ordered = ["scenario", "condition", "N", "ncal", "method"]
        representative = representative[ordered + [name for name in cells if name not in keys]]
        tables.update(cell_metrics=cells, representative_metrics=representative,
                       representative_pairs=_historical_pairwise(representative))
    else:
        raise ValueError(f"unknown historical experiment version: {version!r}")
    if not result.diagnostics.empty:
        diag_keys = keys + (["lambda"] if "lambda" in result.diagnostics else [])
        tables["cimh_cell_diagnostics"] = _summarize_groups(
            result.diagnostics, diag_keys, lambda g: _summarize_cimh_cell(g).to_dict())
        diagnostic_cells = tables["cimh_cell_diagnostics"]
        if version == "prevalence_binary_e0_e7_cimh_v2":
            conditions = pd.DataFrame([row[:3] for row in _CONDITIONS],
                                       columns=["condition", "N", "ncal"])
            representative = diagnostic_cells.merge(conditions, on=["N", "ncal"], validate="many_to_one")
            representative["diagnostic_fail_count"] = representative.n_reps - representative.diagnostic_pass_count
            tables["representative_cimh_diagnostics"] = representative
        elif version == "prevalence_binary_shrinkage_sensitivity_v1":
            tables["cimh_scenario_summary"] = diagnostic_cells.groupby(
                ["scenario", "lambda"], observed=True, sort=True).agg(
                    design_cells=("diagnostic_pass_rate", "size"),
                    mean_pass_rate=("diagnostic_pass_rate", "mean"),
                    min_cell_pass_rate=("diagnostic_pass_rate", "min"),
                    total_numerical_failures=("numerical_failure_count", "sum"),
                    total_diagnostic_invalid=("diagnostic_invalid_count", "sum"),
                    max_low_acceptance_warning_rate=("low_acceptance_warning_rate", "max"),
                ).reset_index()
    confidence_level = float(result.config["confidence_level"])
    _interval_probs(confidence_level)
    for table in tables.values():
        # Preserve level metadata on every derived/filtered table so historical
        # plotting cannot mistake custom intervals for the archived 95% design.
        table.attrs["confidence_level"] = confidence_level
        table.attrs["calibration_design"] = "stratified"
    return tables
