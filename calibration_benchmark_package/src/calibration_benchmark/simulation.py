"""Binary simulation, reproducible benchmarking, and export.

Calibration is an independent simple random sample with a fixed total size.
Its true-class totals are random. The target and calibration populations have
common prevalence ``pi`` and confusion probabilities ``f`` and ``t``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import inspect
import json
import numbers
import os
from pathlib import Path
import platform
import tempfile
from typing import Any

import numpy as np
import pandas as pd
import scipy

from . import __version__
from ._result import BenchmarkResult
from ._utils import _MAX_EXACT_COUNT, _rng
from .binary import METHODS, estimate_prevalence

__all__ = [
    "simulate_binary",
    "run_binary_benchmark",
    "binary_reference_config",
    "save_benchmark",
]


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be a positive integer")
    if not 1 <= value <= _MAX_EXACT_COUNT:
        raise ValueError(f"{name} must be a positive integer no larger than 2**53 - 1")
    return int(value)


def _probability(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite probability in [0, 1]")
    value = float(value)
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite probability in [0, 1]")
    return value


def _size_grid(value: int | Sequence[int], name: str) -> list[int]:
    if isinstance(value, numbers.Integral):
        values = [_positive_integer(value, name)]
    else:
        if isinstance(value, (str, bytes)):
            raise ValueError(f"{name} must be an integer or a nonempty sequence of integers")
        try:
            values = [_positive_integer(item, name) for item in value]
        except TypeError as error:
            raise ValueError(f"{name} must be an integer or a nonempty sequence of integers") from error
    if not values or len(set(values)) != len(values):
        raise ValueError(f"{name} must be nonempty and contain no duplicate sizes")
    return values


def simulate_binary(
    *,
    pi: float,
    f: float,
    t: float,
    n_target: int,
    n_calibration: int,
    rng: np.random.Generator | int | None = None,
) -> dict[str, np.ndarray]:
    """Generate independent binary target and random-calibration counts.

    Parameters
    ----------
    pi : float
        Common positive-class prevalence in the target and calibration samples.
    f, t : float
        False-positive and true-positive probabilities of the fixed classifier.
    n_target, n_calibration : int
        Positive total sample sizes. ``n_calibration`` is not a per-class size.
    rng : numpy.random.Generator, int, or None
        Random generator or seed; an existing generator is advanced in place.

    Returns
    -------
    dict
        ``target_counts`` has order [predicted 0, predicted 1].
        ``calibration_counts`` is 2 by 2, with true class on rows and predicted
        class on columns. All counts are nonnegative integers.

    Notes
    -----
    Boundary prevalences and uninformative classifiers are permitted so that
    numerical availability can be studied. No training procedure is simulated;
    classifier performance is held fixed across the two independent samples.
    """
    pi, f, t = (_probability(value, name) for value, name in [(pi, "pi"), (f, "f"), (t, "t")])
    n_target = _positive_integer(n_target, "n_target")
    n_calibration = _positive_integer(n_calibration, "n_calibration")
    generator = _rng(rng)
    q = (1 - pi) * f + pi * t
    target_counts = generator.multinomial(n_target, [1 - q, q])
    # Sampling pairs jointly preserves the multinomial variability of the row
    # totals. Fixing each row's size here would silently implement stratification.
    pair_probabilities = [(1 - pi) * (1 - f), (1 - pi) * f, pi * (1 - t), pi * t]
    calibration_counts = generator.multinomial(n_calibration, pair_probabilities).reshape(2, 2)
    return {"target_counts": target_counts, "calibration_counts": calibration_counts}


def _seed_for(master_seed: int, *identity: Any) -> int:
    """Use a stable digest, never Python's process-randomized string hash."""
    encoded = json.dumps([master_seed, *identity], sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(encoded.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def _json_value(value: Any) -> Any:
    """Convert scientific-Python values to strict, portable JSON values."""
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _diagnostic_cells(diagnostics: Mapping[str, Any]) -> dict[str, Any]:
    cells = {}
    for name, value in diagnostics.items():
        if isinstance(value, (Mapping, list, tuple, np.ndarray)):
            cells[name] = json.dumps(_json_value(value), sort_keys=True, allow_nan=False)
        else:
            cells[name] = value
        if name == "parameters" and isinstance(value, Mapping):
            # Retain the original structured diagnostics while making the
            # per-parameter R-hat/ESS fields usable in CSV summaries directly.
            for parameter, metrics in value.items():
                if isinstance(metrics, Mapping):
                    for metric, scalar in metrics.items():
                        if not isinstance(scalar, (Mapping, list, tuple, np.ndarray)):
                            cells[f"{parameter}_{metric}"] = scalar
    return cells


def _validate_finite_options(value: Any) -> None:
    """Never normalize a nonfinite caller option to JSON null unnoticed."""
    if isinstance(value, Mapping):
        for item in value.values():
            _validate_finite_options(item)
    elif isinstance(value, (tuple, list, np.ndarray)):
        for item in np.asarray(value, dtype=object).flat:
            _validate_finite_options(item)
    elif isinstance(value, numbers.Real) and not np.isfinite(value):
        raise ValueError("method_options must not contain NaN or infinite values")


def run_binary_benchmark(
    scenarios: Mapping[str, Mapping[str, float]],
    n_target: int | Sequence[int],
    n_calibration: int | Sequence[int],
    *,
    methods: Sequence[str],
    n_reps: int,
    seed: int,
    confidence_level: float = 0.95,
    method_options: Mapping[str, Mapping[str, Any]] | None = None,
) -> BenchmarkResult:
    """Apply methods to matched datasets over a Cartesian sample-size grid.

    ``scenarios`` maps names to dictionaries with exactly ``pi``, ``f``, ``t``.
    All methods receive the same counts within each dataset. Data and method
    seeds depend on the named scenario, its parameters, sizes, and replicate,
    so changing method or scenario order does not change any existing fit.
    Constrained and shrinkage bootstrap share their random-number seed, giving
    matched resamples whenever their bootstrap budgets agree.

    ``method_options`` maps method names to keyword arguments accepted by
    :func:`calibration_benchmark.binary.estimate_prevalence`. The runner controls method,
    confidence level, calibration design, and RNG. Recorded numerical failures
    remain in the tables; unexpected execution errors propagate to the caller.
    This function neither prints nor writes files.
    """
    if not isinstance(scenarios, Mapping) or not scenarios:
        raise ValueError("scenarios must be a nonempty mapping")
    scenario_specs: dict[str, dict[str, float]] = {}
    for name, spec in scenarios.items():
        if not isinstance(name, str) or not name:
            raise ValueError("scenario names must be nonempty strings")
        if not isinstance(spec, Mapping) or set(spec) != {"pi", "f", "t"}:
            raise ValueError(f"scenario {name!r} must contain exactly pi, f, and t")
        scenario_specs[name] = {key: _probability(spec[key], key) for key in ["pi", "f", "t"]}
    target_sizes = _size_grid(n_target, "n_target")
    calibration_sizes = _size_grid(n_calibration, "n_calibration")
    n_reps = _positive_integer(n_reps, "n_reps")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, numbers.Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    seed = int(seed)
    confidence_level = _probability(confidence_level, "confidence_level")
    if confidence_level in (0, 1):
        raise ValueError("confidence_level must be strictly between 0 and 1")
    if isinstance(methods, (str, bytes)):
        raise ValueError("methods must be a nonempty sequence of method names")
    try:
        methods = list(methods)
    except TypeError as error:
        raise ValueError("methods must be a nonempty sequence of method names") from error
    if not methods or any(not isinstance(method, str) or method not in METHODS for method in methods):
        raise ValueError(f"methods must be selected from {METHODS}")
    if len(set(methods)) != len(methods):
        raise ValueError("methods must not contain duplicates")
    options: dict[str, dict[str, Any]] = {}
    if method_options is not None:
        if not isinstance(method_options, Mapping):
            raise ValueError("method_options must map method names to option dictionaries")
        valid_options = set(inspect.signature(estimate_prevalence).parameters)
        reserved = {"target_counts", "calibration_counts", "method", "calibration_design", "confidence_level", "rng"}
        for method, values in method_options.items():
            if method not in methods or not isinstance(values, Mapping):
                raise ValueError("method_options keys must be selected methods with mapping values")
            invalid = set(values) - (valid_options - reserved)
            if invalid:
                raise ValueError(f"unsupported or runner-controlled options for {method}: {sorted(invalid)}")
            _validate_finite_options(values)
            options[method] = dict(values)

    recorded_options = _json_value(options)
    records: list[dict[str, Any]] = []
    counts: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for scenario, spec in scenario_specs.items():
        pi, f, t = spec["pi"], spec["f"], spec["t"]
        q = (1 - pi) * f + pi * t
        for target_size in target_sizes:
            for calibration_size in calibration_sizes:
                for replicate in range(n_reps):
                    identity = [scenario, spec, target_size, calibration_size, replicate]
                    data_seed = _seed_for(seed, *identity, "data")
                    # The digest includes the scenario parameters and master seed:
                    # IDs therefore remain unambiguous after concatenating studies.
                    dataset_id = f"{scenario}-{data_seed:016x}"
                    common = {
                        "dataset_id": dataset_id,
                        "scenario": scenario,
                        "n_target": target_size,
                        "n_calibration": calibration_size,
                        "replicate": replicate,
                        "pi_true": pi,
                        "q_true": q,
                        "f_true": f,
                        "t_true": t,
                        "data_seed": data_seed,
                    }
                    sampled = simulate_binary(
                        **spec, n_target=target_size, n_calibration=calibration_size, rng=data_seed
                    )
                    target, calibration = sampled["target_counts"], sampled["calibration_counts"]
                    counts.append({
                        **common,
                        "target_0": int(target[0]), "target_1": int(target[1]),
                        **{f"calibration_{i}{j}": int(calibration[i, j]) for i in range(2) for j in range(2)},
                    })
                    for method in methods:
                        stream = "bootstrap" if method in {"constrained_bootstrap", "shrinkage_bootstrap"} else method
                        method_seed = _seed_for(seed, *identity, stream)
                        if (method in ("bayes_weak", "bayes_shrinkage") and
                                options.get(method, {}).get("bayes_backend", "auto") in ("auto", "stan")):
                            # CmdStan accepts only unsigned 32-bit seeds. Record
                            # the actual seed so direct replay uses the same fit.
                            method_seed = (method_seed % 2**32) or 1
                        result = estimate_prevalence(
                            target, calibration, method=method, calibration_design="random",
                            confidence_level=confidence_level, rng=method_seed, **options.get(method, {})
                        )
                        if result.interval_kind == "percentile":
                            recorded_options.setdefault(method, {})["bootstrap_invalid"] = result.settings["bootstrap_invalid"]
                        fit_common = {**common, "class_id": 1, "method": method, "method_seed": method_seed}
                        records.append({
                            **fit_common,
                            "estimate": result.estimate,
                            "ci_lower": result.ci_lower,
                            "ci_upper": result.ci_upper,
                            "estimand": result.estimand,
                            "source_label": result.source_label,
                            "interval_kind": result.interval_kind,
                            "confidence_level": result.confidence_level,
                            "status": result.status,
                        })
                        diagnostics.append({
                            **_diagnostic_cells(result.diagnostics),
                            **fit_common,
                            "estimand": result.estimand,
                            "status": result.status,
                            "settings": json.dumps(_json_value(result.settings), sort_keys=True, allow_nan=False),
                        })
    config = {
        "schema_version": 1,
        "scenarios": scenario_specs,
        "n_target": target_sizes,
        "n_calibration": calibration_sizes,
        "methods": methods,
        "n_reps": n_reps,
        "seed": seed,
        "confidence_level": confidence_level,
        "method_options": recorded_options,
        "calibration_design": "random",
        "population_assumption": "equal prevalence and confusion probabilities in independent samples",
        "calibration_budget": "fixed total; true-class row totals are random",
        "seed_scheme": "sha256-v1; separate dataset/method streams; shared constrained/shrinkage bootstrap stream",
        "stan_seed_mapping": "nonzero uint32 remainder of the method seed",
        "software": {
            "calibration_benchmark": __version__, "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
        },
    }
    return BenchmarkResult(
        replicates=pd.DataFrame.from_records(records),
        counts=pd.DataFrame.from_records(counts),
        diagnostics=pd.DataFrame.from_records(diagnostics),
        config=config,
    )


def binary_reference_config(mode: str = "quick") -> dict[str, Any]:
    """Return a fresh runnable configuration based on the binary random study.

    The full grid uses source scenarios R1--R4, target sizes 500/5000,
    calibration *total* sizes 500/1000, and 2000 replicates. It can be expensive.
    The quick variant reduces sizes, replicates, and Monte Carlo budgets solely
    for exercising the workflow; it is not a scientifically adequate study.
    The refactored method set includes raw corrected count in addition to the
    random-calibration source's nine-method comparison.
    """
    if mode not in {"quick", "full"}:
        raise ValueError("mode must be 'quick' or 'full'")
    config: dict[str, Any] = {
        "scenarios": {
            "R1": {"pi": 0.50, "f": 0.15, "t": 0.85},
            "R2": {"pi": 0.20, "f": 0.15, "t": 0.85},
            "R3": {"pi": 0.10, "f": 0.15, "t": 0.85},
            "R4": {"pi": 0.20, "f": 0.35, "t": 0.65},
        },
        "n_target": [500, 5000],
        "n_calibration": [500, 1000],
        "methods": list(METHODS),
        "n_reps": 2000,
        "seed": 2026,
        "confidence_level": 0.95,
        "method_options": {},
    }
    if mode == "quick":
        config.update(n_target=[500], n_calibration=[100], n_reps=2)
        config["method_options"] = {
            "constrained_bootstrap": {"n_bootstrap": 100},
            "shrinkage_bootstrap": {"n_bootstrap": 100},
            "moment_propagation": {"n_draws": 200},
            "bayes_weak": {"iterations": 600, "burn_in": 200, "chains": 2},
            "bayes_shrinkage": {"iterations": 600, "burn_in": 200, "chains": 2},
        }
    return config


def save_benchmark(
    result: BenchmarkResult,
    directory: str | Path,
    *,
    summary: pd.DataFrame | None = None,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Save explicit CSV tables and strict JSON configuration to ``directory``.

    Existing output files are refused unless ``overwrite=True``. All content
    is serialized to temporary files before destination files are published;
    each publication is atomic, but the collection is not a transactional
    database. Nested configuration values retain their JSON structure; CSV
    diagnostic cells with nested values contain JSON strings.
    """
    if not isinstance(result, BenchmarkResult):
        raise TypeError("result must be a BenchmarkResult")
    if summary is not None and not isinstance(summary, pd.DataFrame):
        raise TypeError("summary must be a pandas DataFrame")
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a bool")
    directory = Path(directory).expanduser()
    if directory.exists() and not directory.is_dir():
        raise NotADirectoryError(directory)
    tables = {"replicates": result.replicates, "counts": result.counts, "diagnostics": result.diagnostics}
    if summary is not None:
        tables["summary"] = summary
    paths = {key: directory / f"{key}.csv" for key in tables}
    paths["config"] = directory / "config.json"
    existing = [path for path in paths.values() if path.exists() or path.is_symlink()]
    if existing and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing benchmark outputs: {existing}")
    # Serialize JSON before making a directory so invalid metadata has no side
    # effects. allow_nan=False avoids nonstandard JSON NaN/Infinity literals.
    config_text = json.dumps(_json_value(result.config), indent=2, sort_keys=True, allow_nan=False) + "\n"
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".benchmark-", dir=directory) as staging:
        staged = Path(staging)
        for key, table in tables.items():
            table.to_csv(staged / paths[key].name, index=False)
        (staged / paths["config"].name).write_text(config_text, encoding="utf-8")
        for path in paths.values():
            # Recheck to avoid silently overwriting a file created during staging.
            if (path.exists() or path.is_symlink()) and not overwrite:
                raise FileExistsError(f"refusing to overwrite {path}")
        for path in paths.values():
            if overwrite:
                (staged / path.name).replace(path)
            else:
                # A hard link publishes a fully written file atomically and
                # fails if another writer creates the destination meanwhile.
                os.link(staged / path.name, path)
    return paths
