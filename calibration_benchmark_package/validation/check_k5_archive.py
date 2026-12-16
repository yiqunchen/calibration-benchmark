"""Check K=5 summary definitions on saved classes and replay two selected datasets.

Use --reference-dir for a directory containing plot_paper.py, data_manifest.json
and the compressed data/ tables. Summary checks do not refit any estimators.
Use --points for CC, Labels, PPI and matched MLE points across the full grid.
Use --refit for seven non-Bayesian fits per design at the study budgets.
"""
from __future__ import annotations

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

import numpy as np
import pandas as pd
import scipy

from calibration_benchmark._result import BenchmarkResult
from calibration_benchmark.multiclass import _SOURCE
from calibration_benchmark.multiclass_simulation import (
    k5_reference_scenarios, run_multiclass_benchmark, summarize_multiclass,
)


PLOT_SHA = "38652fe0c63d329101ea62423acffbe50c89ffd89c9cd432cd6daa21c36a6ab0"
MANIFEST_SHA = "7d7ce4c841de6a8ee1787ad87b933fd7abe0b1a9af03f582e5cb7b7b63f8ea45"
NAMES = {label: method for method, label in _SOURCE.items()}
TOL = 1e-8


def _verified(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path.name}")
    return data


def _load(root):
    script = root / "plot_paper.py"
    source = _verified(script, PLOT_SHA)
    manifest = json.loads(_verified(root / "data_manifest.json", MANIFEST_SHA))
    for entry in manifest["files"]:
        raw = _verified(root / "data" / entry["file"], entry["gzip_sha256"])
        if sha256(gzip.decompress(raw)).hexdigest() != entry["sha256"]:
            raise ValueError(f"Uncompressed checksum mismatch for {entry['file']}")
    module = ModuleType("k5_summary")
    module.__file__ = str(script)
    exec(compile(source, script.name, "exec"), module.__dict__)
    return module


def _study(rows):
    """Convert class codes and column names without modifying estimates or bounds."""
    rows = rows.rename(columns={"ci_low": "ci_lower", "ci_high": "ci_upper"}).copy()
    rows["class_id"] = rows["class"] - 1
    if set(rows.class_id) != set(range(5)) or set(rows.method) != set(NAMES):
        raise ValueError("Unexpected classes or methods")
    rows["method"] = rows.method.map(NAMES)
    return BenchmarkResult(rows, pd.DataFrame(), pd.DataFrame(), {"K": 5})


def _point_replay(rows, scenario, n, m):
    case = k5_reference_scenarios()[scenario]
    methods = ["classify_count", "labels", "ppi"]
    if "calibration_prevalence" not in case:
        methods.append("mle")
    fit = run_multiclass_benchmark(
        **case, methods=methods, method_options={name: {"interval": None} for name in methods},
        n_target=int(n), n_calibration=int(m), n_reps=1000, seed=2026,
    )
    keys = ["rep", "class_id"]
    records = []
    for method in methods:
        a = fit.replicates[fit.replicates.method == method].sort_values(keys)
        b = rows[rows.method == _SOURCE[method]].sort_values(["rep", "class"])
        np.testing.assert_array_equal(a.rep, b.rep)
        np.testing.assert_array_equal(a.class_id + 1, b["class"])
        np.testing.assert_array_equal(a.p_true, b.p_true)
        delta = np.abs(a.estimate.to_numpy() - b.estimate.to_numpy()).reshape(-1, 5)
        if not np.isfinite(delta).all():
            raise ValueError("Unexpected missing or nonfinite point estimate")
        records.append(dict(method=_SOURCE[method], datasets=len(delta),
                            different_vectors=int((delta.max(axis=1) > TOL).sum()),
                            max_difference=float(delta.max())))
    return records


def _summaries(ref, points):
    with TemporaryDirectory() as temporary:
        ref.SUMMARY = Path(temporary)
        expected, _ = ref.summarize()
    tables, records = [], []
    for sid, (filename, _) in ref.SCENARIOS.items():
        frame = pd.read_csv(ref.DATA / filename, low_memory=False)
        for (n, m), rows in frame.groupby(["N", "m_calibration"]):
            if points:
                records.extend(_point_replay(rows, rows.scenario.iloc[0], n, m))
            part = summarize_multiclass(_study(rows))
            tables.append(part.assign(scenario=sid, N=n, m=m, method=part.method.map(_SOURCE)))
    keys = ["scenario", "N", "m", "method"]
    actual = pd.concat(tables).set_index(keys).sort_index()
    expected = expected.set_index(keys).sort_index()
    pd.testing.assert_index_equal(actual.index, expected.index, exact=False)
    if len(actual) != 450:
        raise ValueError("Expected ten scenarios, five sample sizes and nine methods")
    for a, b in (("valid_points", "n_point"), ("valid_intervals", "n_interval"),
                 ("replications", "n_rep")):
        np.testing.assert_array_equal(actual[a], expected[b])
    differences = {}
    for name in ("l1_error", "vector_rmse", "coverage", "mean_width", "coverage_mcse"):
        other = expected["mean_l1" if name == "l1_error" else name]
        if name in ("coverage", "coverage_mcse"):
            other = other / 100
        np.testing.assert_allclose(actual[name], other, atol=1e-12, rtol=0, equal_nan=True)
        differences[name] = float((actual[name] - other).abs().max())
    result = {"method_cells": len(actual), "class_rows": int(actual.replications.sum()) * 5,
              "availability_counts_equal": True, "max_abs_difference": differences}
    if points:
        totals = pd.DataFrame(records).groupby("method").agg(
            datasets=("datasets", "sum"), different_vectors=("different_vectors", "sum"),
            max_difference=("max_difference", "max"))
        result["point_replay"] = dict(absolute_tolerance=TOL, methods=totals.to_dict("index"))
    return result


def _difference(left, right):
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Expected finite, paired values for the selected refits")
    return float(np.abs(left - right).max())


def _refit(ref):
    records = []
    methods = [m for m in _SOURCE if not m.startswith("bayes_")]
    for sid in ("S1", "T1"):
        filename, scenario = ref.SCENARIOS[sid]
        data = pd.read_csv(ref.DATA / filename, float_precision="round_trip", low_memory=False)
        saved = data.loc[(data.N == 500) & (data.m_calibration == 500) & (data.rep == 0)]
        for method in methods:
            result = run_multiclass_benchmark(
                **k5_reference_scenarios()[scenario], methods=[method], n_target=500,
                n_calibration=500, n_reps=1, seed=2026,
            ).replicates.sort_values("class_id")
            rows = saved[saved.method == _SOURCE[method]].sort_values("class")
            np.testing.assert_array_equal(rows["class"], result.class_id + 1)
            np.testing.assert_array_equal(rows.p_true, result.p_true)
            np.testing.assert_array_equal(rows.interval_available, result.interval_available)
            record = dict(
                scenario=scenario, method=_SOURCE[method],
                point_max_abs_difference=_difference(result.estimate, rows.estimate),
                endpoint_max_abs_difference=_difference(
                    result[["ci_lower", "ci_upper"]], rows[["ci_low", "ci_high"]]),
            )
            print(json.dumps(record), flush=True)
            records.append(record)
    return {"n_target": 500, "n_calibration": 500, "rep": 0, "seed": 2026,
            "bootstrap": 1500, "component": 4000, "comparisons": records}


def check(root, refit=False, points=False):
    ref = _load(root)
    report = {
        "software": dict(numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__),
        "input_sha256": {"plot_paper.py": PLOT_SHA, "data_manifest.json": MANIFEST_SHA},
        "scope": "Summary statistics use all saved rows. Selected refits compare with saved "
                 "outputs independently of the paired implementation checks.",
        "summaries": _summaries(ref, points),
    }
    if refit:
        report["refits"] = _refit(ref)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--points", action="store_true")
    args = parser.parse_args()
    result = check(args.reference_dir.resolve(), args.refit, args.points)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
