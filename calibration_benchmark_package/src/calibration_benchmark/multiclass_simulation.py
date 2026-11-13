"""Simulate matched K-class data or label shift and evaluate whole-vector estimates."""
from collections.abc import Mapping
import sys

import numpy as np
import pandas as pd

from ._result import BenchmarkResult
from ._utils import _positive_int, _rng
from .multiclass import METHODS, _SOURCE, _estimate_prevalence, _paired_bootstrap_draws


__all__ = [
    "K5_SAMPLE_SIZE_SETTINGS", "k5_reference_scenarios", "simulate_multiclass",
    "run_multiclass_benchmark", "multiclass_replication_metrics", "summarize_multiclass",
]

# Each pair gives the target size and the total calibration size used in the paper.
K5_SAMPLE_SIZE_SETTINGS = ((5000, 1000), (5000, 500), (5000, 100), (500, 500), (500, 1000))


def k5_reference_scenarios():
    """Return the seven matched and three label-shift scenarios from the K=5 study.

    Pass a scenario to run_multiclass_benchmark with ** unpacking. Each entry
    contains fresh arrays, so a modified scenario can be used in a sensitivity study.
    """
    prevalence = {
        "balanced": [0.20, 0.20, 0.20, 0.20, 0.20],
        "skewed": [0.50, 0.20, 0.15, 0.10, 0.05],
        "sparse": [0.80, 0.08, 0.05, 0.04, 0.03],
    }
    matrices = {"good": np.full((5, 5), 0.0375), "weak": np.full((5, 5), 0.1375)}
    np.fill_diagonal(matrices["good"], 0.85)
    np.fill_diagonal(matrices["weak"], 0.45)
    matrices["asymmetric"] = np.array([
        [0.85, 0.06, 0.04, 0.03, 0.02],
        [0.12, 0.65, 0.15, 0.05, 0.03],
        [0.08, 0.20, 0.55, 0.12, 0.05],
        [0.10, 0.05, 0.15, 0.45, 0.25],
        [0.15, 0.05, 0.10, 0.30, 0.40],
    ])
    scenarios = {}
    for classifier, matrix in matrices.items():
        matched = ("balanced", "skewed", "sparse") if classifier == "good" else ("skewed", "sparse")
        for target in matched:
            name = f"{target}_{classifier}"
            scenarios[name] = dict(scenario=name, prevalence=np.array(prevalence[target]),
                                   confusion=matrix.copy())
        # Under label shift only the source prevalence changes. Both samples
        # use the same class-conditional prediction probabilities.
        name = f"sparse_and_skewed_{classifier}"
        scenarios[name] = dict(scenario=name, prevalence=np.array(prevalence["sparse"]),
                               confusion=matrix.copy(), calibration_prevalence=np.array(prevalence["skewed"]))
    return scenarios


def _simplex(values, shape, name):
    array = np.asarray(values, dtype=float)
    if (array.shape != shape or not np.isfinite(array).all() or (array < 0).any()
            or not np.allclose(array.sum(axis=-1), 1., atol=1e-10, rtol=0)):
        raise ValueError(f"{name} must have shape {shape} with nonnegative rows summing to one")
    return array


def simulate_multiclass(prevalence, confusion, *, n_target, n_calibration,
                        calibration_prevalence=None, rng=None):
    """Return independent target counts V and calibration counts C.

    Rows of C are true classes and columns are predictions. Supply a distinct
    calibration prevalence for label shift. Its row totals are random under
    both designs, with a fixed total n_calibration.
    """
    k = np.size(prevalence)
    if k < 2:
        raise ValueError("At least two classes are required")
    p = _simplex(prevalence, (k,), "prevalence")
    rho = p if calibration_prevalence is None else _simplex(calibration_prevalence, (k,), "calibration_prevalence")
    matrix = _simplex(confusion, (k, k), "confusion")
    n, m = _positive_int(n_target, "n_target"), _positive_int(n_calibration, "n_calibration")
    generator = _rng(rng)
    return (generator.multinomial(n, matrix.T @ p),
            generator.multinomial(m, (rho[:, None] * matrix).ravel()).reshape(k, k))


def _shared_bootstrap_samples():
    """Share paired draws, including a resampling failure, within one dataset."""
    batches = {}

    def samples(target, calibration, count, rng):
        # Each budget starts from the same bootstrap seed. Changing the order
        # of methods or requesting a second budget preserves the other fits.
        if count not in batches:
            try:
                batches[count] = _paired_bootstrap_draws(target, calibration, count, rng)
            except Exception as error:
                batches[count] = error
        batch = batches[count]
        if isinstance(batch, Exception):
            raise batch.with_traceback(None)
        return batch

    return samples


def run_multiclass_benchmark(prevalence, confusion, *, n_target, n_calibration, n_reps,
                             methods, calibration_prevalence=None, method_options=None,
                             seed=2026, rep_start=0, scenario=None):
    """One study cell. Methods share counts and the paper's paired bootstrap stream.

    Returns BenchmarkResult tables suitable for simulation.save_benchmark.
    Use rep_start to reproduce a particular paper replicate.
    An optional scenario name labels all output tables.
    Each class row records whether its interval is available and the reason
    for any failure. A Stan sampling warning is reported once per fit on stderr.
    """
    if isinstance(methods, str):
        raise ValueError("methods must be a sequence of distinct descriptive method names")
    methods = tuple(methods)
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError(f"Choose distinct methods from {METHODS}")
    n_reps = _positive_int(n_reps, "n_reps")
    seed = _positive_int(seed, "seed", minimum=0)
    rep_start = _positive_int(rep_start, "rep_start", minimum=0)
    n_target = _positive_int(n_target, "n_target")
    n_calibration = _positive_int(n_calibration, "n_calibration")
    options = {} if method_options is None else method_options
    if not isinstance(options, Mapping) or set(options) - set(methods):
        raise ValueError("method_options keys must be selected methods")
    if scenario is not None and (not isinstance(scenario, str) or not scenario.strip()):
        raise ValueError("scenario must be a nonempty name")
    population = "matched" if calibration_prevalence is None else "label_shift"
    rho = prevalence if calibration_prevalence is None else calibration_prevalence
    cell = dict(population=population, n_target=n_target, n_calibration=n_calibration)
    if scenario is not None:
        cell["scenario"] = scenario
    counts, records, diagnostics = [], [], []
    for rep in range(rep_start, rep_start + n_reps):
        # All methods see the same data. Bootstrap methods also share the
        # target and calibration resamples when their draw counts agree.
        children = np.random.SeedSequence([seed, n_target, n_calibration, rep]).spawn(5)
        seeds = {name: int(s.generate_state(1)[0]) or 1 for name, s in
                 zip(("data", "bootstrap", "BMP", "Bayes", "Shrinkage-Bayes"), children)}
        v, c = simulate_multiclass(prevalence, confusion, n_target=n_target, n_calibration=n_calibration,
                                   calibration_prevalence=calibration_prevalence, rng=seeds["data"])
        counts.append(dict(**cell, rep=rep, target_counts=v.tolist(), calibration_counts=c.tolist(), **seeds))
        q = np.asarray(confusion).T @ prevalence
        bootstrap_samples = _shared_bootstrap_samples()
        for method in methods:
            source = _SOURCE[method]
            stream = source if source in ("BMP", "Bayes", "Shrinkage-Bayes") else "bootstrap"
            fit = _estimate_prevalence(v, c, method=method, rng=seeds[stream], population=population,
                                       bootstrap_samples=bootstrap_samples, **options.get(method, {}))
            if source in ("Bayes", "Shrinkage-Bayes"):
                for warning in fit.diagnostics.get("warnings", ()):
                    print(f"Stan warning: {scenario or population}, N={n_target}, m={n_calibration}, "
                          f"rep={rep}, {source}: {warning}", file=sys.stderr, flush=True)
            diagnostics.append(dict(**cell, rep=rep, method=method, seed=seeds[stream],
                                    status=fit.status, **fit.diagnostics))
            available, reasons = fit.interval_available, fit.failure_reason
            for i in fit.classes:
                records.append(dict(**cell, rep=rep, class_id=i, method=method, source_label=source,
                                    p_true=prevalence[i], q_true=q[i], rho_true=rho[i],
                                    estimand=fit.estimand, estimate=fit.estimate[i], status=fit.status,
                                    point_available=bool(np.isfinite(fit.estimate[i])),
                                    interval_available=available[i], failure_reason=reasons[i],
                                    confidence_level=fit.confidence_level, interval_kind=fit.interval_kind,
                                    ci_lower=np.nan if fit.ci_lower is None else fit.ci_lower[i],
                                    ci_upper=np.nan if fit.ci_upper is None else fit.ci_upper[i]))
    config = dict(**cell, K=len(prevalence), prevalence=np.asarray(prevalence).tolist(),
                  calibration_prevalence=np.asarray(rho).tolist(), confusion=np.asarray(confusion).tolist(),
                  seed=seed, rep_start=rep_start, n_reps=n_reps, methods=list(methods),
                  method_options=dict(options))
    return BenchmarkResult(pd.DataFrame(records), pd.DataFrame(counts), pd.DataFrame(diagnostics), config)


def multiclass_replication_metrics(study, *, truth="target"):
    """Return one metric row per method and replication in a benchmark cell.

    'target' compares every method with target prevalence as in the paper.
    'estimand' scores classify-and-count against predicted prevalence and
    label proportions against calibration prevalence under label shift.
    Coverage is the fraction of classes whose marginal intervals cover truth.
    """
    if truth not in ("target", "estimand"):
        raise ValueError("truth must be target or estimand")
    classes = range(study.config["K"])
    cell = {name: study.config[name] for name in ("scenario", "population", "n_target", "n_calibration")
            if name in study.config}
    metrics = []
    for method, rows in study.replicates.groupby("method", sort=False):
        truth_col = "p_true"
        if truth == "estimand":
            truth_col = {"predicted_prevalence": "q_true", "calibration_prevalence": "rho_true",
                         "prevalence": "p_true"}[rows.estimand.iloc[0]]
        columns = [truth_col, "estimate", "ci_lower", "ci_upper"]
        wide = rows.pivot(index="rep", columns="class_id", values=columns)
        p, point, low, high = (wide[col].reindex(columns=classes).to_numpy() for col in columns)

        # The paper requires a complete vector for each metric. A failed interval
        # still leaves a finite point estimate eligible for the accuracy summaries.
        valid_point = np.isfinite(point).all(axis=1)
        valid_ci = (np.isfinite(low) & np.isfinite(high) & (low <= high)).all(axis=1)
        if "interval_available" in rows:
            # Earlier tables only recorded the endpoints. Newer tables, like
            # the paper archive, can also explicitly mark a class unavailable.
            flags = rows.pivot(index="rep", columns="class_id", values="interval_available")
            valid_ci &= flags.reindex(columns=classes).eq(True).fillna(False).all(axis=1).to_numpy()
        error = np.where(valid_point[:, None], point - p, np.nan)
        options = study.config.get("method_options", {}).get(method, {})
        # Older benchmark tables stored the confidence level in the configuration.
        level = (rows.confidence_level.iloc[0] if "confidence_level" in rows
                 else options.get("confidence_level", .95))
        metrics.append(pd.DataFrame(dict(
            **cell, method=method, rep=wide.index, truth=truth_col, confidence_level=level,
            point_available=valid_point, interval_available=valid_ci,
            l1_error=np.abs(error).sum(axis=1), squared_l2_error=(error**2).sum(axis=1),
            coverage=np.where(valid_ci, ((low <= p) & (p <= high)).mean(axis=1), np.nan),
            mean_width=(np.where(valid_ci[:, None], high, np.nan)
                        - np.where(valid_ci[:, None], low, np.nan)).mean(axis=1),
        )))
    return pd.concat(metrics, ignore_index=True)


def summarize_multiclass(study, *, truth="target"):
    """Summarize whole-vector errors and marginal intervals over replications.

    See multiclass_replication_metrics for the truth choices and availability rules.
    Vector RMSE takes the square root after averaging the squared vector errors.
    Coverage MCSE uses independent replications as its sampling units.
    """
    metrics = multiclass_replication_metrics(study, truth=truth)
    summary = metrics.groupby("method", sort=False, as_index=False).agg(
        truth=("truth", "first"),
        replications=("rep", "size"),
        valid_points=("point_available", "sum"),
        valid_intervals=("interval_available", "sum"),
        l1_error=("l1_error", "mean"),
        vector_rmse=("squared_l2_error", "mean"),
        coverage=("coverage", "mean"),
        coverage_mcse=("coverage", "sem"),
        mean_width=("mean_width", "mean"),
    )
    summary["vector_rmse"] = np.sqrt(summary["vector_rmse"])
    return summary
