"""Finite-output performance metrics and paired Monte Carlo comparisons.

Metrics retain finite results with diagnostic flags. Numerical availability and
sampler diagnostic flags are reported separately, so inconvenient replications
are not silently discarded. Binary rows describe the positive class only.
"""

from __future__ import annotations

from collections.abc import Sequence
import numpy as np
import pandas as pd

from ._result import BenchmarkResult

__all__ = ["summarize_performance", "compare_methods", "summarize_sampler_diagnostics"]

_DEFAULT_GROUPS = ["scenario", "n_target", "n_calibration", "method", "class_id", "estimand", "interval_kind", "confidence_level"]
_FLAG_STATUSES = {"flagged", "sampler_diagnostic_flag"}


def _table(value: pd.DataFrame | BenchmarkResult, component: str) -> pd.DataFrame:
    if isinstance(value, BenchmarkResult):
        value = getattr(value, component)
    if not isinstance(value, pd.DataFrame):
        raise TypeError(f"expected a pandas DataFrame or BenchmarkResult for {component}")
    return value.copy()


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"missing required columns: {missing}")


def _group_columns(frame: pd.DataFrame, groupby: Sequence[str] | None, *, defaults: Sequence[str]) -> list[str]:
    if isinstance(groupby, (str, bytes)):
        raise ValueError("groupby must be a sequence of column names, not a string")
    columns = [name for name in defaults if name in frame] if groupby is None else list(groupby)
    if len(columns) != len(set(columns)):
        raise ValueError("groupby must not contain duplicate columns")
    _require_columns(frame, columns)
    # Pooling distinct estimands yields a meaningless bias or coverage measure.
    if "estimand" in frame and "estimand" not in columns:
        columns.append("estimand")
    return columns


def _groups(frame: pd.DataFrame, columns: Sequence[str]):
    if not columns:
        yield {}, frame
        return
    grouper = columns[0] if len(columns) == 1 else list(columns)
    for values, group in frame.groupby(grouper, sort=False, dropna=False, observed=True):
        values = values if len(columns) > 1 else (values,)
        yield dict(zip(columns, values)), group


def _numeric(frame: pd.DataFrame, column: str) -> np.ndarray:
    try:
        return pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{column} must contain numeric values or missing values") from error


def _truth(frame: pd.DataFrame) -> np.ndarray:
    _require_columns(frame, ["estimand", "pi_true", "q_true"])
    if not frame["estimand"].isin(["prevalence", "predicted_prevalence"]).all():
        raise ValueError("estimand must be 'prevalence' or 'predicted_prevalence'")
    truth = np.where(
        frame["estimand"].eq("predicted_prevalence"),
        _numeric(frame, "q_true"),
        _numeric(frame, "pi_true"),
    )
    if not np.isfinite(truth).all() or np.any((truth < 0) | (truth > 1)):
        raise ValueError("the truth corresponding to each estimand must be a finite probability")
    return truth


def _mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if len(values) else float("nan")


def _mcse(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else float("nan")


def summarize_performance(
    results: pd.DataFrame | BenchmarkResult,
    *,
    groupby: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Summarize point errors, interval coverage/width, and availability.

    The default groups are scenario, sample sizes, method, class, estimand,
    interval kind, and confidence level where those columns exist. A custom
    grouping always retains ``estimand``. ``predicted_prevalence`` is evaluated
    against ``q_true``; prevalence methods are evaluated against ``pi_true``.

    ``n_point`` counts finite point estimates. 
    ``n_interval`` counts requested intervals with finite, ordered endpoints, 
    independently of point success.
    Bias/RMSE/MAE use ``n_point``. 
    ``coverage_conditional`` (also ``coverage``)
    and ``mean_width`` use ``n_interval``. 
    ``coverage_unconditional`` counts
    unavailable intervals as misses and divides by ``n_interval_requested``.
    ``interval_kind='none'`` denotes no requested interval and contributes to
    neither interval denominator. 
    A returned bootstrap interval with omitted draws counts as available and
    contributes to ``n_bootstrap_partial``. Every denominator is returned explicitly.
    MCSEs use sample standard deviations and are NaN below two observations.
    Untruncated finite estimates and intervals remain eligible.
    """
    frame = _table(results, "replicates")
    _require_columns(frame, ["estimate", "ci_lower", "ci_upper", "interval_kind", "status", "estimand", "pi_true", "q_true"])
    _truth(frame)  # Validate before grouping, including an empty input's schema.
    columns = _group_columns(frame, groupby, defaults=_DEFAULT_GROUPS)
    summaries = []
    for key, group in _groups(frame, columns):
        truth = _truth(group)
        point = _numeric(group, "estimate")
        lower, upper = _numeric(group, "ci_lower"), _numeric(group, "ci_upper")
        requested = group["interval_kind"].notna().to_numpy() & ~group["interval_kind"].eq("none").to_numpy()
        point_ok = np.isfinite(point)
        interval_ok = requested & np.isfinite(lower) & np.isfinite(upper) & (lower <= upper)
        covered = interval_ok & (lower <= truth) & (truth <= upper)
        errors = point[point_ok] - truth[point_ok]
        squared_errors = errors**2
        widths = upper[interval_ok] - lower[interval_ok]
        n_total, n_point, n_requested, n_interval = len(group), int(point_ok.sum()), int(requested.sum()), int(interval_ok.sum())
        mse = _mean(squared_errors)
        rmse = float(np.sqrt(mse))
        coverage = _mean(covered[interval_ok].astype(float))
        flags = group["status"].isin(_FLAG_STATUSES)
        partial = group["status"].eq("bootstrap_partial")
        status_failures = ~(group["status"].eq("ok") | flags | partial)
        summaries.append({
            **key,
            "n_total": n_total,
            "n_point": n_point,
            "n_interval_requested": n_requested,
            "n_interval": n_interval,
            "n_covered": int(covered.sum()),
            "n_bootstrap_partial": int(partial.sum()),
            "n_flagged": int(flags.sum()),
            "point_failure_rate": 1 - n_point / n_total if n_total else np.nan,
            "interval_failure_rate": 1 - n_interval / n_requested if n_requested else np.nan,
            "status_failure_rate": float(status_failures.mean()) if n_total else np.nan,
            "flag_rate": float(flags.mean()) if n_total else np.nan,
            "bias": _mean(errors),
            "bias_mcse": _mcse(errors),
            "mae": _mean(np.abs(errors)),
            "mse": mse,
            "mse_mcse": _mcse(squared_errors),
            "rmse": rmse,
            "rmse_mcse": _mcse(squared_errors) / (2 * rmse) if rmse > 0 else (0.0 if n_point > 1 and rmse == 0 else np.nan),
            "out_of_bounds_rate": _mean(((point[point_ok] < 0) | (point[point_ok] > 1)).astype(float)),
            "boundary_rate": _mean(((point[point_ok] == 0) | (point[point_ok] == 1)).astype(float)),
            "coverage": coverage,
            "coverage_conditional": coverage,
            "coverage_mcse": _mcse(covered[interval_ok].astype(float)),
            "coverage_unconditional": _mean(covered[requested].astype(float)),
            "coverage_unconditional_mcse": _mcse(covered[requested].astype(float)),
            "mean_width": _mean(widths),
            "width_mcse": _mcse(widths),
        })
    return pd.DataFrame.from_records(summaries)


def compare_methods(
    results: pd.DataFrame | BenchmarkResult,
    method_a: str,
    method_b: str,
    *,
    groupby: Sequence[str] | None = None,
    dataset_keys: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compare squared errors on paired, finite, same-estimand datasets.

    The reported ``mse_difference`` is MSE(method_a) - MSE(method_b), so a
    negative difference favors method_a. Its MCSE is computed from each pair's
    squared-error difference, retaining pairing. ``n_matched`` includes shared
    datasets before finite-output filtering; ``n_pairs`` is the denominator of
    the comparison. Unmatched and failed datasets are counted explicitly.

    By default rows are paired by ``dataset_id`` and ``class_id`` (if present).
    Duplicate method/key rows, conflicting truth or experiment metadata, and
    distinct estimands are errors, rather than many-to-many merges or silently
    invalid comparisons. No significance test or ranking is implied.
    """
    frame = _table(results, "replicates")
    _require_columns(frame, ["method", "estimate", "estimand", "pi_true", "q_true"])
    if not isinstance(method_a, str) or not isinstance(method_b, str) or method_a == method_b:
        raise ValueError("method_a and method_b must be distinct method names")
    if method_a not in set(frame["method"]) or method_b not in set(frame["method"]):
        raise ValueError("both methods must be present")
    frame = frame[frame["method"].isin([method_a, method_b])].copy()
    _truth(frame)
    if isinstance(dataset_keys, (str, bytes)):
        raise ValueError("dataset_keys must be a sequence of column names")
    keys = (["dataset_id"] + (["class_id"] if "class_id" in frame else [])) if dataset_keys is None else list(dataset_keys)
    if not keys or len(keys) != len(set(keys)) or "method" in keys:
        raise ValueError("dataset_keys must be nonempty and unique, and exclude method")
    _require_columns(frame, keys)
    if frame[keys].isna().any().any():
        raise ValueError("dataset keys must not be missing")
    if frame.duplicated(keys + ["method"]).any():
        raise ValueError("duplicate dataset/method keys; paired comparisons require one row per method and dataset")
    defaults = [name for name in _DEFAULT_GROUPS if name not in {"method", "interval_kind", "confidence_level"}]
    columns = _group_columns(frame, groupby, defaults=defaults)
    if "method" in columns:
        raise ValueError("groupby must exclude method for paired comparisons")
    estimands = [set(frame.loc[frame["method"].eq(method), "estimand"]) for method in (method_a, method_b)]
    if estimands[0] != estimands[1]:
        raise ValueError("cannot compare methods with different estimands")

    left = frame[frame["method"].eq(method_a)]
    right = frame[frame["method"].eq(method_b)]
    merged = left.merge(right, on=keys, how="outer", suffixes=("_a", "_b"), indicator=True, validate="one_to_one")
    matched = merged["_merge"].eq("both")
    paired_truth = ["estimand", "pi_true", "q_true"]
    metadata = set(columns) | set(paired_truth)
    for name in metadata:
        if name in keys:
            continue
        a, b = merged[f"{name}_a"], merged[f"{name}_b"]
        same = a.eq(b) | (a.isna() & b.isna())
        if not same[matched].all():
            raise ValueError(f"paired datasets disagree on {name}")
        merged[name] = a.combine_first(b)

    summaries = []
    for key, group in _groups(merged, columns):
        present_a = ~group["_merge"].eq("right_only").to_numpy()
        present_b = ~group["_merge"].eq("left_only").to_numpy()
        matched_here = present_a & present_b
        a, b = _numeric(group, "estimate_a"), _numeric(group, "estimate_b")
        valid = matched_here & np.isfinite(a) & np.isfinite(b)
        truth = _truth(group)
        se_a, se_b = (a[valid] - truth[valid]) ** 2, (b[valid] - truth[valid]) ** 2
        difference = se_a - se_b
        n_matched, n_pairs = int(matched_here.sum()), int(valid.sum())
        summaries.append({
            **key,
            "method_a": method_a, "method_b": method_b,
            "n_method_a": int(present_a.sum()), "n_method_b": int(present_b.sum()),
            "n_matched": n_matched, "n_pairs": n_pairs,
            "n_unmatched_a": int((present_a & ~present_b).sum()),
            "n_unmatched_b": int((present_b & ~present_a).sum()),
            "paired_failure_rate": 1 - n_pairs / n_matched if n_matched else np.nan,
            "mse_a": _mean(se_a), "mse_b": _mean(se_b),
            "mse_difference": _mean(difference), "mse_difference_mcse": _mcse(difference),
            "rmse_a": float(np.sqrt(_mean(se_a))), "rmse_b": float(np.sqrt(_mean(se_b))),
        })
    return pd.DataFrame.from_records(summaries)


def summarize_sampler_diagnostics(
    diagnostics: pd.DataFrame | BenchmarkResult,
    *,
    groupby: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Summarize sampler flags and finite scalar diagnostics separately.

    Every numeric diagnostic gets ``_n_finite``, ``_mean``, ``_min``, ``_median``,
    and ``_max`` columns. Dataset identifiers, truth, seeds, and settings are
    excluded. 
    
    Benchmark diagnostic tables retain nested per-parameter JSON and
    expose scalar fields such as ``pi_rhat`` and ``pi_ess_bulk`` for summaries.
    
    This function uses those scalar fields; it does not parse JSON cells.
    Non-Bayesian rows are excluded when a method column is available.
    """
    frame = _table(diagnostics, "diagnostics")
    _require_columns(frame, ["status"])
    if "method" in frame:
        frame = frame[frame["method"].isin(["bayes_weak", "bayes_shrinkage"])].copy()
    columns = _group_columns(frame, groupby, defaults=["scenario", "n_target", "n_calibration", "method", "class_id", "estimand"])
    excluded = set(columns) | {
        "dataset_id", "scenario", "method", "class_id", "replicate", "n_target", "n_calibration",
        "pi_true", "q_true", "f_true", "t_true", "data_seed", "method_seed", "confidence_level", "status",
    }
    numeric_columns = [name for name in frame.select_dtypes(include=[np.number]).columns if name not in excluded]
    summaries = []
    for key, group in _groups(frame, columns):
        flags = group["status"].isin(_FLAG_STATUSES)
        failures = ~group["status"].isin({"ok", *_FLAG_STATUSES})
        row = {
            **key, "n_total": len(group), "n_flagged": int(flags.sum()),
            "flag_rate": float(flags.mean()) if len(group) else np.nan,
            "status_failure_rate": float(failures.mean()) if len(group) else np.nan,
        }
        for name in numeric_columns:
            values = _numeric(group, name)
            values = values[np.isfinite(values)]
            row.update({
                f"{name}_n_finite": len(values),
                f"{name}_mean": _mean(values),
                f"{name}_min": float(np.min(values)) if len(values) else np.nan,
                f"{name}_median": float(np.median(values)) if len(values) else np.nan,
                f"{name}_max": float(np.max(values)) if len(values) else np.nan,
            })
        summaries.append(row)
    return pd.DataFrame.from_records(summaries)
