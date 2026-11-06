"""Tools for verifying archive files, running source notebooks and comparing tabular results."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
import gzip
import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["read_table", "verify_files", "run_notebook", "compare_tables", "assert_tables_match"]


def read_table(path, **csv_options):
    """Read an archived CSV with round-trip float precision, including CSV.GZ.

    If a requested .csv is absent, try the same filename with .gz appended.
    pandas read_csv options such as usecols or chunksize are passed through.
    Round-trip precision is available with the default C parser.
    """
    path = Path(path)
    if not path.exists() and path.suffix == ".csv":
        path = path.with_suffix(".csv.gz")
    if csv_options.get("engine") in (None, "c"):
        csv_options.setdefault("float_precision", "round_trip")
    return pd.read_csv(path, **csv_options)


def verify_files(directory, checksums: Mapping[str, str], *, decompress_gzip=False):
    """Verify relative filenames against expected SHA-256 digests; return the count.

    Supply a mapping read from the archive's manifest or pinned in the caller.
    Hash file bytes by default. Set decompress_gzip for a mapping of hashes of
    uncompressed gzip content. A missing file or a mismatch raises immediately.
    """
    root = Path(directory).resolve()
    opener = gzip.open if decompress_gzip else open
    for name, expected in checksums.items():
        path = (root / name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(root):
            raise ValueError(f"unsafe path in archive: {name}")
        digest = hashlib.sha256()
        with opener(path, "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            kind = "decompressed" if decompress_gzip else "archive"
            raise ValueError(f"{kind} checksum mismatch: {name}")
    return len(checksums)


def run_notebook(source, *, workdir, env=None, kernel_name=None, timeout=600, cell_limit=None):
    """Execute a trusted notebook in a fresh kernel and return its executed copy.

    workdir is an existing directory for the notebook's relative inputs and
    outputs. env overrides apply only to that kernel. By default use the
    notebook's recorded kernel; pass kernel_name to select an installed one.
    timeout is in seconds per cell, or None for an unlimited run.
    cell_limit executes just the first N cells (including Markdown cells).
    Requires the notebook extra. The source notebook is never written.
    """
    try:
        import nbformat
        from nbclient import NotebookClient
    except ImportError as error:
        raise ImportError("Running notebooks requires calibration-benchmark[notebook].") from error

    directory = Path(workdir).resolve()
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    notebook = nbformat.read(Path(source), as_version=4)
    if cell_limit is not None:
        if type(cell_limit) is not int or not 1 <= cell_limit <= len(notebook.cells):
            raise ValueError("cell_limit must be a positive integer within the notebook")
        notebook.cells = notebook.cells[:cell_limit]
    options = {} if kernel_name is None else {"kernel_name": kernel_name}
    client = NotebookClient(notebook, timeout=timeout, allow_errors=False,
                            force_raise_errors=True, **options)
    return client.execute(cwd=str(directory), env={**os.environ, **(env or {})})


def _check_keys(actual, reference, keys):
    if isinstance(keys, str):
        keys = [keys]
    else:
        keys = list(keys)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("keys must contain distinct column names")
    for label, table in (("actual", actual), ("reference", reference)):
        if table.columns.duplicated().any():
            raise ValueError(f"{label} has duplicate column names")
        missing = set(keys) - set(table.columns)
        if missing:
            raise ValueError(f"{label} is missing key columns: {sorted(missing)}")
        if table[keys].isna().any().any():
            raise ValueError(f"{label} has null keys")
        if table.duplicated(keys).any():
            raise ValueError(f"{label} has duplicate keys")
    return keys


def _numeric_differences(actual, reference, *, atol, rtol=0.):
    """Return distances and agreement while retaining integer and complex precision."""
    a = pd.to_numeric(actual, errors="coerce")
    b = pd.to_numeric(reference, errors="coerce")
    complex_values = any(pd.api.types.is_complex_dtype(v.dtype) for v in (a, b))
    dtype = complex if complex_values else float
    av, bv = (v.to_numpy(dtype=dtype, na_value=np.nan) for v in (a, b))
    finite = np.isfinite(av) & np.isfinite(bv)
    delta = np.full(len(a), np.nan)
    delta[finite] = np.abs(av[finite] - bv[finite])
    # Consecutive integers above 2**53 can round to the same float.
    if not complex_values and any(pd.api.types.is_integer_dtype(v.dtype) for v in (a, b)):
        large = finite & ((np.abs(av) >= 2**53) | (np.abs(bv) >= 2**53))
        for i in np.flatnonzero(large):
            x, y = a.iloc[i], b.iloc[i]
            delta[i] = abs(Fraction(x.item()) - Fraction(y.item()))
    with np.errstate(invalid="ignore"):
        matches = np.isclose(av, bv, atol=atol, rtol=rtol, equal_nan=True)
        matches[finite] = delta[finite] <= atol + rtol * np.abs(bv[finite])
    matches &= ~(actual.notna().to_numpy() & np.isnan(av))
    return delta, matches, finite


def assert_tables_match(actual, expected, keys, *, atol=1e-12, rtol=0.):
    """Assert matching keys, columns and values without materializing per-metric detail rows.

    Return the row count and largest finite absolute numeric difference. Use
    compare_tables when extra diagnostic columns or a detailed report are wanted.
    """
    keys = _check_keys(actual, expected, keys)
    if any(not np.isfinite(tol) or tol < 0 for tol in (atol, rtol)):
        raise ValueError("tolerances must be finite and nonnegative")
    if set(actual.columns) != set(expected.columns):
        raise ValueError("result columns differ from the reference")
    actual_keys = pd.MultiIndex.from_frame(actual[keys])
    expected_keys = pd.MultiIndex.from_frame(expected[keys])
    positions = actual_keys.get_indexer(expected_keys)
    if len(actual) != len(expected) or (positions < 0).any():
        raise AssertionError("result row keys differ from the reference")
    actual = actual.iloc[positions][expected.columns].reset_index(drop=True)
    expected = expected.reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_categorical=False,
                                  check_exact=False, atol=atol, rtol=rtol)
    maximum = 0.
    for column in expected.drop(columns=keys).select_dtypes(include=np.number):
        delta, matches, finite = _numeric_differences(actual[column], expected[column],
                                                      atol=atol, rtol=rtol)
        if not matches.all():
            raise AssertionError(f"numeric values differ in column {column!r}")
        if finite.any():
            maximum = max(maximum, float(delta[finite].max()))
    return {"rows": len(actual), "max_absolute_difference": maximum}


def compare_tables(
    actual: pd.DataFrame, reference: pd.DataFrame, keys: str | Sequence[str], atol: float = 1e-12,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare every reference metric after an outer, one-to-one key join.

    Missing/extra rows, missing reference columns, changed nonnumeric values,
    and mismatched NaN or infinity patterns fail the comparison. Extra actual
    columns (e.g. package diagnostics) are reported but permitted. Duplicate or
    null keys are rejected rather than producing an ambiguous Cartesian join.
    """
    keys = _check_keys(actual, reference, keys)
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    # Keep detail fields stable even for archives keyed by names such as "metric".
    detail_fields = {"metric", "actual", "reference", "absolute_difference", "matches"}
    detail_keys = {}
    occupied = set(keys) | detail_fields
    for key in keys:
        name = key
        if key in detail_fields:
            while name in occupied:
                name = f"key_{name}"
        detail_keys[key] = name
        occupied.add(name)
    missing_columns = [c for c in reference if c not in actual]
    extra_columns = [c for c in actual if c not in reference]
    # Prefix all non-key columns to avoid collisions with metric names/suffixes.
    join_keys = {key: f"key__{i}" for i, key in enumerate(keys)}
    left = actual.rename(columns={**join_keys, **{c: f"actual__{c}" for c in actual if c not in keys}})
    right = reference.rename(columns={**join_keys, **{c: f"reference__{c}" for c in reference if c not in keys}})
    # Nullable integers retain exact values when the outer join adds missing rows.
    for frame in (left, right):
        for column in frame.select_dtypes(include="integer"):
            frame[column] = frame[column].convert_dtypes()
    joined = left.merge(right, on=list(join_keys.values()), how="outer", validate="one_to_one", indicator=True)
    paired = joined["_merge"].eq("both").to_numpy()
    numeric_metrics = [c for c in reference if c not in keys
                       and pd.api.types.is_numeric_dtype(reference[c])]
    frames = []
    nonfinite_mismatches = 0
    nonnumeric_mismatches = 0
    for metric in [c for c in reference if c not in keys]:
        a = joined.get(f"actual__{metric}", pd.Series(np.nan, index=joined.index))
        b = joined[f"reference__{metric}"]
        if metric not in numeric_metrics:
            present = a.notna() & b.notna()
            same = (a.isna() & b.isna()).to_numpy(copy=True)
            same[present] = a[present].astype(object).eq(b[present].astype(object)).to_numpy()
            nonnumeric_mismatches += int((~(same & paired)).sum())
            continue
        delta, matches, finite = _numeric_differences(a, b, atol=atol)
        matches &= paired & (metric not in missing_columns)
        nonfinite_mismatches += int((~finite & ~matches).sum())
        part = joined[list(join_keys.values())].copy()
        part.columns = list(detail_keys.values())
        part["metric"] = metric
        part["actual"] = a
        part["reference"] = b
        part["absolute_difference"] = delta
        part["matches"] = matches
        frames.append(part)
    comparisons = (pd.concat(frames, ignore_index=True) if frames else
                   pd.DataFrame(columns=list(detail_keys.values()) + ["metric", "actual", "reference",
                                               "absolute_difference", "matches"]))
    missing_rows = int(joined["_merge"].eq("right_only").sum())
    extra_rows = int(joined["_merge"].eq("left_only").sum())
    numeric_mismatches = int((~comparisons["matches"].astype(bool)).sum())
    maximum = comparisons["absolute_difference"].max()
    metadata = {
        "all_match": not (missing_rows or extra_rows or missing_columns
                          or numeric_mismatches or nonnumeric_mismatches),
        "detail_key_columns": detail_keys,
        "atol": float(atol), "actual_rows": len(actual), "reference_rows": len(reference),
        "matched_rows": int(paired.sum()), "missing_actual_rows": missing_rows,
        "extra_actual_rows": extra_rows, "missing_columns": missing_columns,
        "extra_columns": extra_columns, "numeric_comparisons": len(comparisons),
        "numeric_mismatches": numeric_mismatches,
        "nonfinite_mismatches": nonfinite_mismatches,
        "nonnumeric_mismatches": nonnumeric_mismatches,
        "max_abs_difference": float(maximum) if pd.notna(maximum) else None,
    }
    return comparisons, metadata
