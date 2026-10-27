import argparse
from pathlib import Path
import numpy as np
import pandas as pd


KEYS = ["scenario", "N", "m_calibration", "method"]
REQUIRED = KEYS + [
    "rep", "class", "p_true", "estimate", "ci_low", "ci_high",
    "interval_available", "failure_reason",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    path = parser.parse_args().input
    df = pd.read_csv(path, dtype={"interval_available": "string"})
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Input CSV is empty.")
    if df[KEYS + ["rep", "class"]].isna().any().any():
        raise ValueError("Grouping keys, rep and class must not be missing.")
    if df.duplicated(KEYS + ["rep", "class"]).any():
        raise ValueError("Duplicate grouping keys + rep + class.")

    flags = df["interval_available"].str.strip().str.lower()
    bool_map = {
        "true": True, "1": True, "1.0": True, "yes": True, "t": True,
        "false": False, "0": False, "0.0": False, "no": False, "f": False,
        "": False,
    }
    unknown = flags.notna() & ~flags.isin(bool_map)
    if unknown.any():
        raise ValueError(f"Unknown interval_available: {flags[unknown].unique().tolist()}")
    df["interval_available"] = flags.fillna("").map(bool_map)
    for col in ["p_true", "estimate", "ci_low", "ci_high"]:
        df[col] = pd.to_numeric(df[col], errors="raise")
    if not (np.isfinite(df["p_true"]) & df["p_true"].between(0, 1)).all():
        raise ValueError("p_true must be finite and within [0, 1].")

    classes = pd.Index(df["class"].unique(), name="class")
    k = len(classes)
    overall_rows, class_tables, rep_tables = [], [], []

    for key, group in df.groupby(KEYS, sort=False, observed=True):
        meta = dict(zip(KEYS, key))
        if group.groupby("class")["p_true"].nunique().gt(1).any():
            raise ValueError(f"p_true varies within a class in {meta}.")

        g = group.copy()
        error = g["estimate"] - g["p_true"]
        g["_error"], g["_abs"], g["_sq"] = error, error.abs(), error ** 2
        g["_point"] = np.isfinite(g["estimate"])
        g["_interval"] = (
            g["interval_available"]
            & np.isfinite(g["ci_low"]) & np.isfinite(g["ci_high"])
            & (g["ci_low"] >= 0) & (g["ci_low"] <= g["ci_high"])
            & (g["ci_high"] <= 1)
        )
        g["_cover"] = (g["ci_low"] <= g["p_true"]) & (g["p_true"] <= g["ci_high"])
        g["_width"] = g["ci_high"] - g["ci_low"]

        reps = g.groupby("rep", sort=False).agg(
            _n=("class", "size"),
            point_available=("_point", "all"),
            interval_available=("_interval", "all"),
            l1_error=("_abs", "sum"),
            coverage_fraction=("_cover", "mean"),
            mean_width=("_width", "mean"),
        )
        complete = reps.pop("_n").eq(k)
        reps["point_available"] &= complete
        reps["interval_available"] &= complete
        reps.loc[~reps["point_available"], "l1_error"] = np.nan
        reps.loc[~reps["interval_available"], ["coverage_fraction", "mean_width"]] = np.nan

        # Every class uses the same complete-rep set P or V.
        p = g[g["rep"].map(reps["point_available"])]
        v = g[g["rep"].map(reps["interval_available"])]
        by_class = p.groupby("class", sort=False).agg(
            bias=("_error", "mean"), mae=("_abs", "mean"),
            rmse=("_sq", "mean"), empirical_sd=("estimate", "std"),
        ).reindex(classes)
        by_class["rmse"] = np.sqrt(by_class["rmse"])
        by_class = by_class.join(v.groupby("class", sort=False).agg(
            coverage=("_cover", "mean"), mean_width=("_width", "mean"),
        ))
        truth = g.groupby("class")["p_true"].first().reindex(classes)
        by_class.insert(0, "p_true", truth)

        r = len(reps)
        rp = int(reps["point_available"].sum())
        rv = int(reps["interval_available"].sum())
        rmse = float(np.sqrt(p["_sq"].mean()))
        row = dict(
            **meta,
            l1_mean=reps["l1_error"].mean(),
            rmse=rmse,
            coverage=reps["coverage_fraction"].mean(),
            mean_width=reps["mean_width"].mean(),
            point_availability=rp / r, interval_availability=rv / r,
            n_rep=r, n_point_rep=rp, n_interval_rep=rv,
            l1_mcse=reps["l1_error"].std(ddof=1) / np.sqrt(rp) if rp >= 2 else np.nan,
            coverage_mcse=(reps["coverage_fraction"].std(ddof=1) / np.sqrt(rv)
                           if rv >= 2 else np.nan),
        )

        checks = [
            (row["l1_mean"], by_class["mae"].sum(min_count=k)),
            (rmse ** 2, (by_class["rmse"] ** 2).mean()),
            (row["coverage"], by_class["coverage"].mean()),
            (row["mean_width"], by_class["mean_width"].mean()),
        ]
        for actual, expected in checks:
            if pd.notna(actual) and pd.notna(expected) and not np.isclose(actual, expected):
                raise AssertionError(f"Summary identity failed in {meta}: {actual} != {expected}")

        overall_rows.append(row)
        class_tables.append(by_class.reset_index().assign(**meta)[
            KEYS + ["class", "p_true", "bias", "mae", "rmse", "empirical_sd", "coverage", "mean_width"]
        ])
        rep_tables.append(reps.reset_index().assign(**meta)[
            KEYS + ["rep", "point_available", "interval_available", "l1_error", "coverage_fraction", "mean_width"]
        ])

    outputs = {
        "overall_summary": pd.DataFrame(overall_rows),
        "by_class_summary": pd.concat(class_tables, ignore_index=True),
        "by_rep": pd.concat(rep_tables, ignore_index=True),
    }
    for suffix, table in outputs.items():
        table.to_csv(path.with_name(f"{path.stem}_{suffix}.csv"), index=False)


if __name__ == "__main__":
    main()
