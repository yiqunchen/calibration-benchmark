"""Private static refactor of the historical stratified binary calculations.

Derived from notebooks/prevalence_binary_e0_e7_cimh_v2.ipynb. Batched draw
ordering, collapsed independence MH, and descriptive single-chain diagnostics
are preserved for reproducibility. Configuration is passed explicitly; importing
this module never executes a notebook, samples data, changes RNG state or writes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.stats import norm

from ._cimh import _full_bayes_cimh_binary, _single_chain_pi_diagnostics


def _interval_comparison_cell(scenario_id, scenario, N, ncal, n_reps,
                              bootstrap_draws, seed_sequence, *, probs):
    """Preserve the validation notebook's three batched binomial draw streams."""
    streams = seed_sequence.spawn(5)
    data_rng, bootstrap_rng = (np.random.default_rng(s) for s in streams[:2])
    q_true = scenario["f"] + (scenario["t"] - scenario["f"]) * scenario["pi"]
    rep = np.arange(n_reps)
    V1 = data_rng.binomial(N, q_true, size=n_reps)
    C01 = data_rng.binomial(ncal, scenario["f"], size=n_reps)
    C11 = data_rng.binomial(ncal, scenario["t"], size=n_reps)
    qhat, fhat, that = V1 / N, C01 / ncal, C11 / ncal
    raw = _raw_corrected_count(qhat, fhat, that)
    estimate = _clip01(raw)
    Vstar = bootstrap_rng.binomial(N, qhat[:, None], size=(n_reps, bootstrap_draws))
    C0star = bootstrap_rng.binomial(ncal, fhat[:, None], size=(n_reps, bootstrap_draws))
    C1star = bootstrap_rng.binomial(ncal, that[:, None], size=(n_reps, bootstrap_draws))
    draws = _clip01(_raw_corrected_count(Vstar / N, C0star / ncal, C1star / ncal))
    low, high = _row_quantiles(draws, probs=probs)
    common = (scenario_id, scenario, N, ncal, rep, V1, C01, C11, qhat, fhat, that)
    bootstrap = _make_result_frame("E3 bootstrap CI", *common, estimate, low, high)
    # Preserve the validation notebook's summation order (f term before t).
    # Its main-benchmark sibling sums the same terms in the opposite order.
    numerator = (qhat * (1 - qhat) / N
                 + (1 - raw)**2 * fhat * (1 - fhat) / ncal
                 + raw**2 * that * (1 - that) / ncal)
    gap = that - fhat
    variance = np.divide(numerator, gap**2, out=np.full_like(qhat, np.nan),
                         where=(np.abs(gap) > 1e-12) & np.isfinite(raw))
    se = np.sqrt(np.where(variance >= 0, variance, np.nan))
    z = norm.isf(probs[0])
    raw_low, raw_high = raw - z * se, raw + z * se
    asymptotic = _make_result_frame("E3 asymptotic CI", *common, estimate,
                                    _clip01(raw_low), _clip01(raw_high))
    for frame in (bootstrap, asymptotic):
        frame["pi_raw"] = raw
        frame["youden_j"] = scenario["t"] - scenario["f"]
        frame["description"] = scenario.get("description", scenario_id)
    bootstrap["asym_se"] = bootstrap["ci_low_raw"] = bootstrap["ci_high_raw"] = np.nan
    asymptotic["asym_se"] = se
    asymptotic["ci_low_raw"], asymptotic["ci_high_raw"] = raw_low, raw_high
    return pd.concat([bootstrap, asymptotic], ignore_index=True)


def _sensitivity_cell(cell, setting_index, *, strengths, cfg):
    """Refit E4/E7 with shared bootstrap draws and independent lambda streams."""
    cell = cell.sort_values("rep")
    scenario_id = str(cell["scenario"].iloc[0])
    scenario = cfg["scenarios"][scenario_id]
    N, ncal = int(cell["N"].iloc[0]), int(cell["ncal"].iloc[0])
    rep = cell["rep"].to_numpy(dtype=np.int64)
    V1, C01, C11 = (cell[c].to_numpy(dtype=np.int64) for c in ("V1", "C0_1", "C1_1"))
    qhat, fhat, that = (cell[c].to_numpy(dtype=float) for c in ("qhat", "fhat", "that"))
    streams = np.random.SeedSequence([cfg["seed"], setting_index]).spawn(1 + len(strengths))
    bootstrap_rng = np.random.default_rng(streams[0])
    shape = (len(cell), cfg["bootstrap_draws"])
    Vstar = bootstrap_rng.binomial(N, qhat[:, None], size=shape)
    C0star = bootstrap_rng.binomial(ncal, fhat[:, None], size=shape)
    C1star = bootstrap_rng.binomial(ncal, that[:, None], size=shape)
    method_frames, diagnostic_frames = [], []
    common = (scenario_id, scenario, N, ncal, rep, V1, C01, C11, qhat, fhat, that)
    for strength, stream in zip(strengths, streams[1:]):
        error = strength * cfg["anchor_epsilon"]
        correct = strength * (1 - cfg["anchor_epsilon"])
        denom = ncal + strength
        estimate = _clip01(_raw_corrected_count(qhat, (C01 + error) / denom,
                                               (C11 + correct) / denom))
        draws = _clip01(_raw_corrected_count(Vstar / N, (C0star + error) / denom,
                                             (C1star + correct) / denom))
        low, high = _row_quantiles(draws, probs=cfg["interval_probs"])
        extra = {"lambda": strength, "anchor_epsilon": cfg["anchor_epsilon"],
                 "anchor_error_pseudocount": error, "anchor_correct_pseudocount": correct}
        e4 = _make_result_frame("E4", *common, estimate, low, high,
                                extra={**extra, "bootstrap_draws": cfg["bootstrap_draws"]})
        prior = (1., 1., error, correct, correct, error)
        e7, diagnostics = _summarize_cimh_method(
            "E7", prior, *common, np.random.default_rng(stream), cfg=cfg)
        for key, value in extra.items():
            e7[key] = value
        diagnostics["lambda"] = strength
        method_frames.extend((e4, e7))
        diagnostic_frames.append(diagnostics)
    return pd.concat(method_frames, ignore_index=True), pd.concat(diagnostic_frames, ignore_index=True)

def _raw_corrected_count(q, f, t, tol=1e-12):
    """Compute (q-f)/(t-f); return NaN when the denominator is too small."""
    q_b, f_b, t_b = np.broadcast_arrays(
        np.asarray(q, dtype=float),
        np.asarray(f, dtype=float),
        np.asarray(t, dtype=float),
    )
    denominator = t_b - f_b
    out = np.full(q_b.shape, np.nan, dtype=float)
    valid = np.abs(denominator) > tol
    out[valid] = (q_b[valid] - f_b[valid]) / denominator[valid]
    return out


def _clip01(values):
    """Project finite values onto [0, 1] while preserving non-finite values."""
    values = np.asarray(values, dtype=float)
    return np.where(np.isfinite(values), np.clip(values, 0.0, 1.0), np.nan)


def _row_quantiles(draws, probs=(0.025, 0.975)):
    """Equal-tail quantiles for each row of a draw matrix."""
    quantiles = np.nanquantile(np.asarray(draws, dtype=float), probs, axis=1).T
    return quantiles[:, 0], quantiles[:, 1]


def _row_mean_quantiles(draws, probs=(0.025, 0.975)):
    """Posterior mean and equal-tail quantiles for every row."""
    draws = np.asarray(draws, dtype=float)
    lower, upper = _row_quantiles(draws, probs=probs)
    return np.nanmean(draws, axis=1), lower, upper


def _delta_wald_variance(qhat, fhat, that, pi_hat, N, ncal, tol=1e-12):
    """Plug-in delta-method variance for the unprojected estimator."""
    qhat = np.asarray(qhat, dtype=float)
    fhat = np.asarray(fhat, dtype=float)
    that = np.asarray(that, dtype=float)
    pi_hat = np.asarray(pi_hat, dtype=float)
    denominator = that - fhat
    numerator = (
        qhat * (1.0 - qhat) / N
        + pi_hat**2 * that * (1.0 - that) / ncal
        + (1.0 - pi_hat) ** 2 * fhat * (1.0 - fhat) / ncal
    )
    variance = np.full_like(qhat, np.nan, dtype=float)
    valid = (np.abs(denominator) > tol) & np.isfinite(pi_hat)
    variance[valid] = numerator[valid] / denominator[valid] ** 2
    return variance


def _make_result_frame(
    method,
    scenario_id,
    scenario,
    N,
    ncal,
    rep,
    V1,
    C0_1,
    C1_1,
    qhat,
    fhat,
    that,
    estimate,
    ci_low=None,
    ci_high=None,
    extra=None,
):
    """Create one long-format result block for one method and one setting."""
    estimate = np.asarray(estimate, dtype=float)
    if ci_low is None:
        ci_low = np.full(estimate.shape, np.nan, dtype=float)
    if ci_high is None:
        ci_high = np.full(estimate.shape, np.nan, dtype=float)

    pi_true = float(scenario["pi"])
    f_true = float(scenario["f"])
    t_true = float(scenario["t"])
    q_true = f_true * (1.0 - pi_true) + t_true * pi_true

    frame = pd.DataFrame(
        {
            "scenario": scenario_id,
            "N": int(N),
            "ncal": int(ncal),
            "rep": rep,
            "pi_true": pi_true,
            "f_true": f_true,
            "t_true": t_true,
            "q_true": q_true,
            "V1": V1,
            "C0_1": C0_1,
            "C1_1": C1_1,
            "qhat": qhat,
            "fhat": fhat,
            "that": that,
            "method": method,
            "estimate": estimate,
            "ci_low": np.asarray(ci_low, dtype=float),
            "ci_high": np.asarray(ci_high, dtype=float),
        }
    )
    frame["interval_computed"] = (
        np.isfinite(frame["ci_low"]) & np.isfinite(frame["ci_high"])
    )
    frame["invalid"] = ~np.isfinite(frame["estimate"])
    frame["boundary_estimate"] = np.isfinite(frame["estimate"]) & (
        (frame["estimate"] <= 0.005)
        | (frame["estimate"] >= 1.0 - 0.005)
    )
    frame["outside_unit_interval"] = np.isfinite(frame["estimate"]) & (
        (frame["estimate"] < 0.0) | (frame["estimate"] > 1.0)
    )
    frame["covered"] = frame["interval_computed"] & (
        (frame["ci_low"] <= pi_true) & (pi_true <= frame["ci_high"])
    )
    frame["width"] = np.where(
        frame["interval_computed"], frame["ci_high"] - frame["ci_low"], np.nan
    )
    frame["error"] = frame["estimate"] - pi_true

    if extra:
        for name, value in extra.items():
            frame[name] = value
    return frame


def _summarize_cimh_method(
    method,
    prior,
    scenario_id,
    scenario,
    N,
    ncal,
    rep,
    V1,
    C0_1,
    C1_1,
    qhat,
    fhat,
    that,
    rng,
    *, cfg,
):
    """Run one E6/E7 chain per replicate and immediately summarize pi."""
    budget = cfg["cimh_budgets"][scenario_id]
    pi_draws, acceptance_rate = _full_bayes_cimh_binary(
        V1,
        N,
        C0_1,
        C1_1,
        ncal,
        rng,
        prior,
        iterations=budget["iterations"],
        burn_in=budget["burn_in"],
        thin=budget["thin"],
    )
    expected_shape = (rep.size, budget["retained_draws"])
    if pi_draws.shape != expected_shape:
        raise RuntimeError(
            f"{method} produced {pi_draws.shape}; expected {expected_shape}"
        )

    # These are numerical-integrity failures, not convergence judgments.
    numerical_failure = (
        ~np.isfinite(pi_draws).all(axis=1)
        | (pi_draws < 0.0).any(axis=1)
        | (pi_draws > 1.0).any(axis=1)
        | (~np.isfinite(acceptance_rate))
    )
    (
        split_half_rhat,
        ess_mean,
        ess_0_025,
        ess_0_975,
    ) = _single_chain_pi_diagnostics(pi_draws, probs=cfg["interval_probs"])
    estimate, ci_low, ci_high = _row_mean_quantiles(pi_draws, probs=cfg["interval_probs"])
    estimate = np.where(numerical_failure, np.nan, estimate)
    ci_low = np.where(numerical_failure, np.nan, ci_low)
    ci_high = np.where(numerical_failure, np.nan, ci_high)

    method_frame = _make_result_frame(
        method,
        scenario_id,
        scenario,
        N,
        ncal,
        rep,
        V1,
        C0_1,
        C1_1,
        qhat,
        fhat,
        that,
        estimate,
        ci_low,
        ci_high,
        extra={
            "posterior_draws": budget["retained_draws"],
            "posterior_sampler": "collapsed independence MH",
        },
    )
    diagnostic_frame = pd.DataFrame(
        {
            "scenario": scenario_id,
            "N": int(N),
            "ncal": int(ncal),
            "rep": rep,
            "method": method,
            "cimh_chains": 1,
            "cimh_iterations": budget["iterations"],
            "cimh_burn_in": budget["burn_in"],
            "cimh_thin": budget["thin"],
            "posterior_draws": budget["retained_draws"],
            "acceptance_rate": acceptance_rate,
            "numerical_failure": numerical_failure,
            "split_half_rhat": split_half_rhat,
            "ess_mean": ess_mean,
            "ess_0_025": ess_0_025,
            "ess_0_975": ess_0_975,
        }
    )
    diagnostic_columns = [
        "split_half_rhat", "ess_mean", "ess_0_025", "ess_0_975"
    ]
    diagnostic_frame["diagnostic_valid"] = np.isfinite(
        diagnostic_frame[diagnostic_columns]
    ).all(axis=1)
    diagnostic_frame["diagnostic_pass"] = (
        (~diagnostic_frame["numerical_failure"])
        & diagnostic_frame["diagnostic_valid"]
        & (diagnostic_frame["split_half_rhat"] < 1.01)
        & (diagnostic_frame["ess_mean"] > 400.0)
        & (diagnostic_frame["ess_0_025"] > 400.0)
        & (diagnostic_frame["ess_0_975"] > 400.0)
    )
    diagnostic_frame["low_acceptance_warning"] = (
        diagnostic_frame["acceptance_rate"] < 0.05
    )
    return method_frame, diagnostic_frame


def _simulate_setting(
    scenario_id,
    scenario,
    N,
    ncal,
    n_reps,
    bootstrap_draws,
    e5_component_draws,
    seed_sequence,
    *, cfg,
):
    """Simulate E0–E7 for one experiment cell."""
    NORMAL_CRITICAL_VALUE = norm.isf(cfg["interval_probs"][0])
    ANCHOR_STRENGTH = cfg["strength"]
    ANCHOR_EPSILON = cfg["anchor_epsilon"]
    ANCHOR_ERROR_PSEUDOCOUNT = ANCHOR_STRENGTH * ANCHOR_EPSILON
    ANCHOR_CORRECT_PSEUDOCOUNT = ANCHOR_STRENGTH * (1 - ANCHOR_EPSILON)
    E5_BETA_ALPHA = E5_BETA_BETA = 1.0
    E6_PRIOR = (1., 1., 1., 1., 1., 1.)
    E7_PRIOR = (1., 1., ANCHOR_ERROR_PSEUDOCOUNT, ANCHOR_CORRECT_PSEUDOCOUNT,
                ANCHOR_CORRECT_PSEUDOCOUNT, ANCHOR_ERROR_PSEUDOCOUNT)
    data_rng, bootstrap_rng, e5_rng, e6_rng, e7_rng = [
        np.random.default_rng(child) for child in seed_sequence.spawn(5)
    ]
    pi_true = float(scenario["pi"])
    f_true = float(scenario["f"])
    t_true = float(scenario["t"])
    q_true = f_true * (1.0 - pi_true) + t_true * pi_true

    rep = np.arange(n_reps, dtype=np.int64)
    V1 = data_rng.binomial(N, q_true, size=n_reps)
    C0_1 = data_rng.binomial(ncal, f_true, size=n_reps)
    C1_1 = data_rng.binomial(ncal, t_true, size=n_reps)
    qhat = V1 / N
    fhat = C0_1 / ncal
    that = C1_1 / ncal

    method_frames = []
    diagnostic_frames = []

    # E0: classify-and-count; no calibration correction and no interval.
    method_frames.append(
        _make_result_frame(
            "E0", scenario_id, scenario, N, ncal, rep,
            V1, C0_1, C1_1, qhat, fhat, that, qhat,
        )
    )

    # E1/E2: raw corrected count with delta-method Wald interval.
    raw = _raw_corrected_count(qhat, fhat, that)
    variance = _delta_wald_variance(qhat, fhat, that, raw, N, ncal)
    standard_error = np.sqrt(np.where(variance >= 0.0, variance, np.nan))
    method_frames.append(
        _make_result_frame(
            "E1/E2", scenario_id, scenario, N, ncal, rep,
            V1, C0_1, C1_1, qhat, fhat, that, raw,
            raw - NORMAL_CRITICAL_VALUE * standard_error,
            raw + NORMAL_CRITICAL_VALUE * standard_error,
        )
    )

    # Shared parametric-bootstrap counts for E3 and E4.
    V1_star = bootstrap_rng.binomial(
        N, qhat[:, None], size=(n_reps, bootstrap_draws)
    )
    C0_star = bootstrap_rng.binomial(
        ncal, fhat[:, None], size=(n_reps, bootstrap_draws)
    )
    C1_star = bootstrap_rng.binomial(
        ncal, that[:, None], size=(n_reps, bootstrap_draws)
    )
    q_star = V1_star / N
    f_star = C0_star / ncal
    t_star = C1_star / ncal

    # E3: projected corrected count with a projected parametric-bootstrap CI.
    e3_estimate = _clip01(raw)
    e3_draws = _clip01(_raw_corrected_count(q_star, f_star, t_star))
    e3_low, e3_high = _row_quantiles(e3_draws, probs=cfg["interval_probs"])
    method_frames.append(
        _make_result_frame(
            "E3", scenario_id, scenario, N, ncal, rep,
            V1, C0_1, C1_1, qhat, fhat, that,
            e3_estimate, e3_low, e3_high,
            extra={"bootstrap_draws": bootstrap_draws},
        )
    )

    # E4: shrink each calibration row toward the softened identity
    # anchor. ANCHOR_STRENGTH is the total pseudo-count per row.
    shrinkage_denominator = ncal + ANCHOR_STRENGTH
    f_shrunk = (
        C0_1 + ANCHOR_ERROR_PSEUDOCOUNT
    ) / shrinkage_denominator
    t_shrunk = (
        C1_1 + ANCHOR_CORRECT_PSEUDOCOUNT
    ) / shrinkage_denominator
    e4_estimate = _clip01(_raw_corrected_count(qhat, f_shrunk, t_shrunk))

    # Apply exactly the same anchor pseudo-counts inside each bootstrap draw.
    f_star_shrunk = (
        C0_star + ANCHOR_ERROR_PSEUDOCOUNT
    ) / shrinkage_denominator
    t_star_shrunk = (
        C1_star + ANCHOR_CORRECT_PSEUDOCOUNT
    ) / shrinkage_denominator
    e4_draws = _clip01(
        _raw_corrected_count(q_star, f_star_shrunk, t_star_shrunk)
    )
    e4_low, e4_high = _row_quantiles(e4_draws, probs=cfg["interval_probs"])
    method_frames.append(
        _make_result_frame(
            "E4", scenario_id, scenario, N, ncal, rep,
            V1, C0_1, C1_1, qhat, fhat, that,
            e4_estimate, e4_low, e4_high,
            extra={
                "bootstrap_draws": bootstrap_draws,
                "anchor_epsilon": ANCHOR_EPSILON,
                "anchor_strength": ANCHOR_STRENGTH,
            },
        )
    )
    del (
        V1_star,
        C0_star,
        C1_star,
        q_star,
        f_star,
        t_star,
        e3_draws,
        f_star_shrunk,
        t_star_shrunk,
        e4_draws,
    )

    # E5: independently update q, f, and t under common Beta(1,1)
    # component specifications, then apply the projected moment map.
    q_draws = e5_rng.beta(
        V1[:, None] + E5_BETA_ALPHA,
        N - V1[:, None] + E5_BETA_BETA,
        size=(n_reps, e5_component_draws),
    )
    f_draws = e5_rng.beta(
        C0_1[:, None] + E5_BETA_ALPHA,
        ncal - C0_1[:, None] + E5_BETA_BETA,
        size=(n_reps, e5_component_draws),
    )
    t_draws = e5_rng.beta(
        C1_1[:, None] + E5_BETA_ALPHA,
        ncal - C1_1[:, None] + E5_BETA_BETA,
        size=(n_reps, e5_component_draws),
    )
    e5_draws = _clip01(_raw_corrected_count(q_draws, f_draws, t_draws))
    e5_estimate, e5_low, e5_high = _row_mean_quantiles(e5_draws, probs=cfg["interval_probs"])
    method_frames.append(
        _make_result_frame(
            "E5", scenario_id, scenario, N, ncal, rep,
            V1, C0_1, C1_1, qhat, fhat, that,
            e5_estimate, e5_low, e5_high,
            extra={
                "component_draws": e5_component_draws,
                "component_beta_alpha": E5_BETA_ALPHA,
                "component_beta_beta": E5_BETA_BETA,
            },
        )
    )
    del q_draws, f_draws, t_draws, e5_draws

    # E6: weak Beta(1,1) priors for pi, f, and t.
    e6_results, e6_diagnostics = _summarize_cimh_method(
        "E6", E6_PRIOR, scenario_id, scenario, N, ncal, rep,
        V1, C0_1, C1_1, qhat, fhat, that, e6_rng, cfg=cfg,
    )
    method_frames.append(e6_results)
    diagnostic_frames.append(e6_diagnostics)

    # E7: the E6 likelihood with priors matched to the E4 softened anchor.
    e7_results, e7_diagnostics = _summarize_cimh_method(
        "E7", E7_PRIOR, scenario_id, scenario, N, ncal, rep,
        V1, C0_1, C1_1, qhat, fhat, that, e7_rng, cfg=cfg,
    )
    method_frames.append(e7_results)
    diagnostic_frames.append(e7_diagnostics)

    return (
        pd.concat(method_frames, ignore_index=True),
        pd.concat(diagnostic_frames, ignore_index=True),
    )


def _finite_quantile(values, probability):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return np.quantile(values, probability) if values.size else np.nan


def _summarize_cimh_cell(group):
    valid = group["diagnostic_valid"].astype(bool)
    valid_rhat = group.loc[valid, "split_half_rhat"]
    result = {
        "n_reps": len(group),
        "numerical_failure_count": int(group["numerical_failure"].sum()),
        "numerical_failure_rate": float(group["numerical_failure"].mean()),
        "diagnostic_valid_count": int(valid.sum()),
        "diagnostic_invalid_count": int((~valid).sum()),
        "diagnostic_pass_count": int(group["diagnostic_pass"].sum()),
        "diagnostic_pass_rate": float(group["diagnostic_pass"].mean()),
        "split_half_rhat_median": _finite_quantile(valid_rhat, 0.50),
        "split_half_rhat_q95": _finite_quantile(valid_rhat, 0.95),
        "split_half_rhat_max": (
            float(valid_rhat.max()) if len(valid_rhat) else np.nan
        ),
        "split_half_rhat_fail_rate": (
            float((valid_rhat >= 1.01).mean()) if len(valid_rhat) else np.nan
        ),
        "acceptance_rate_median": _finite_quantile(
            group["acceptance_rate"], 0.50
        ),
        "acceptance_rate_q05": _finite_quantile(
            group["acceptance_rate"], 0.05
        ),
        "low_acceptance_warning_rate": float(
            group["low_acceptance_warning"].mean()
        ),
    }
    for column in ["ess_mean", "ess_0_025", "ess_0_975"]:
        values = group.loc[valid, column]
        result[f"{column}_median"] = _finite_quantile(values, 0.50)
        result[f"{column}_q05"] = _finite_quantile(values, 0.05)
        result[f"{column}_min"] = (
            float(values.min()) if len(values) else np.nan
        )
        result[f"{column}_fail_rate"] = (
            float((values <= 400.0).mean()) if len(values) else np.nan
        )
    return pd.Series(result)
