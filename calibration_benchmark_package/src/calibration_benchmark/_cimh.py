"""Private conditional Bayesian sampler for stratified binary calibration.

Fixed calibration row totals carry no prevalence likelihood. The sampler uses
collapsed independence Metropolis--Hastings (CIMH), followed by conditional
prevalence draws. These calculation and diagnostic helpers support the public
``estimate_prevalence`` function; archived experiment runners are not included.
"""
from __future__ import annotations

import numpy as np
from scipy.special import betainc, betaincinv, betaln, xlogy

from ._utils import _counts, _positive_int, _rng


def _sample_cimh(V, C, *, prior, iterations, burn_in, thin, rng,
                 probs=(0.025, 0.975)):
    """Sample one stratified dataset; return retained pi draws and diagnostics.

    Each calibration row is conditioned on its observed size; unequal sizes
    are supported. In particular, the row totals provide no prevalence
    likelihood. This is the historical conditional model, not the matched
    random-calibration model. The descriptive split-half R-hat compares halves
    of one chain and is not a multichain convergence certificate.
    """
    V = _counts(V, (2,), "target_counts")
    C = _counts(C, (2, 2), "calibration_counts")
    iterations = _positive_int(iterations, "iterations", minimum=2)
    burn_in = _positive_int(burn_in, "burn_in", minimum=0)
    thin = _positive_int(thin, "thin")
    if burn_in >= iterations or len(range(burn_in, iterations, thin)) < 4:
        raise ValueError("CIMH must retain at least four draws after burn_in")
    prior = np.asarray(prior, dtype=float)
    if prior.shape != (6,) or not np.isfinite(prior).all() or (prior <= 0).any():
        raise ValueError("prior must contain six finite positive Beta shapes")
    draws, acceptance = _full_bayes_cimh_binary(
        V[1:2], int(V.sum()), C[0, 1:2], C[1, 1:2],
        int(C[0].sum()), _rng(rng), prior, iterations=iterations,
        burn_in=burn_in, thin=thin, ncal1=int(C[1].sum()))
    rhat, ess_mean, ess_lower, ess_upper = _single_chain_pi_diagnostics(draws, probs=probs)
    metrics = dict(split_half_rhat=float(rhat[0]), ess_mean=float(ess_mean[0]),
                   ess_lower=float(ess_lower[0]), ess_upper=float(ess_upper[0]))
    valid = bool(np.isfinite(list(metrics.values())).all())
    passed = bool(valid and rhat[0] < 1.01 and
                  min(ess_mean[0], ess_lower[0], ess_upper[0]) > 400)
    diagnostics = {
        **metrics, "acceptance_rate": float(acceptance[0]),
        "diagnostic_valid": valid, "diagnostics_ok": passed,
        "diagnostic_pass": passed, "chains": 1,
        "draws_requested": int(draws.size), "draws_usable": int(draws.size),
        "sampler": "collapsed independence MH", "backend": "cimh",
        "diagnostic_kind": "single-chain split-half stability; not independent-chain R-hat",
        "low_acceptance_warning": bool(acceptance[0] < 0.05),
    }
    return draws[0], diagnostics


def _geyer_single_chain_ess(values, n_fft):
    """Geyer initial-positive/monotone ESS for each row of `values`."""
    values = np.asarray(values, dtype=np.float64)
    n_rows, n_draws = values.shape
    tiny = np.finfo(float).tiny
    result = np.full(n_rows, np.nan, dtype=float)

    centered = values - values.mean(axis=1, keepdims=True)
    sum_squares = np.einsum("ij,ij->i", centered, centered)
    valid = np.isfinite(sum_squares) & (sum_squares > tiny)
    if not valid.any():
        return result

    centered_valid = centered[valid]
    spectrum = np.fft.rfft(centered_valid, n=n_fft, axis=1)
    autocovariance = np.fft.irfft(
        spectrum * np.conjugate(spectrum), n=n_fft, axis=1
    )[:, :n_draws]
    autocorrelation = autocovariance / autocovariance[:, [0]]
    n_pairs = n_draws // 2
    paired = (
        autocorrelation[:, : 2 * n_pairs : 2]
        + autocorrelation[:, 1 : 2 * n_pairs : 2]
    )
    positive_prefix = np.logical_and.accumulate(paired > 0.0, axis=1)
    monotone_pairs = np.minimum.accumulate(
        np.where(positive_prefix, paired, np.inf), axis=1
    )
    monotone_pairs = np.where(positive_prefix, monotone_pairs, 0.0)
    tau = np.maximum(-1.0 + 2.0 * monotone_pairs.sum(axis=1), 1.0)
    result[valid] = np.clip(n_draws / tau, 1.0, float(n_draws))
    return result


def _single_chain_pi_diagnostics(draws, batch_size=64, *, probs=(0.025, 0.975)):
    """Return split-half stability and mean/quantile ESS for each pi chain.

    `ess_mean` is the Geyer ESS of the retained pi draws. Quantile ESS at
    probability p is the Geyer ESS of I(pi <= Q_p), which directly measures
    the effective information for the empirical posterior CDF at the reported
    equal-tail interval endpoint.
    """
    draws = np.asarray(draws)
    if draws.ndim != 2:
        raise ValueError("draws must have shape (n_chains, n_draws)")

    n_chains, original_n_draws = draws.shape
    half = original_n_draws // 2
    if half < 2:
        raise ValueError("At least four retained draws are required")
    n_draws = 2 * half
    n_fft = 1 << (2 * n_draws - 1).bit_length()
    tiny = np.finfo(float).tiny

    split_half_rhat = np.full(n_chains, np.nan, dtype=float)
    ess_mean = np.full(n_chains, np.nan, dtype=float)
    ess_0_025 = np.full(n_chains, np.nan, dtype=float)
    ess_0_975 = np.full(n_chains, np.nan, dtype=float)

    for start in range(0, n_chains, batch_size):
        stop = min(start + batch_size, n_chains)
        batch = np.asarray(draws[start:stop, :n_draws], dtype=np.float64)
        finite_rows = np.isfinite(batch).all(axis=1)
        if not finite_rows.any():
            continue

        finite_positions = np.flatnonzero(finite_rows)
        values = batch[finite_rows]

        # Descriptive first-half versus second-half classical split statistic.
        halves = np.stack((values[:, :half], values[:, half:]), axis=1)
        half_means = halves.mean(axis=2)
        within = halves.var(axis=2, ddof=1).mean(axis=1)
        between = half * half_means.var(axis=1, ddof=1)
        variance_plus = ((half - 1.0) / half) * within + between / half
        valid_rhat = (
            (within > tiny)
            & np.isfinite(variance_plus)
            & (variance_plus >= 0.0)
        )
        local_rhat = np.full(values.shape[0], np.nan, dtype=float)
        local_rhat[valid_rhat] = np.sqrt(
            variance_plus[valid_rhat] / within[valid_rhat]
        )
        split_half_rhat[start + finite_positions] = local_rhat

        ess_mean[start + finite_positions] = _geyer_single_chain_ess(
            values, n_fft
        )

        quantiles = np.quantile(values, probs, axis=1)
        lower_indicator = values <= quantiles[0, :, None]
        upper_indicator = values <= quantiles[1, :, None]
        indicator_ess = _geyer_single_chain_ess(
            np.concatenate((lower_indicator, upper_indicator), axis=0),
            n_fft,
        )
        local_count = values.shape[0]
        ess_0_025[start + finite_positions] = indicator_ess[:local_count]
        ess_0_975[start + finite_positions] = indicator_ess[local_count:]

    return split_half_rhat, ess_mean, ess_0_025, ess_0_975


def _collapsed_beta_interval_terms(f, t, beta_a, beta_b):
    """Return stable interval terms and log collapsed weight for CIMH.

    The common factor B(beta_a, beta_b) is omitted because it cancels in the
    Metropolis-Hastings ratio. CDF and survival-function differences are
    mathematically identical; taking the numerically better-resolved one avoids
    cancellation in either tail.
    """
    lower = np.minimum(f, t)
    upper = np.maximum(f, t)
    gap = upper - lower

    cdf_lower = betainc(beta_a, beta_b, lower)
    cdf_upper = betainc(beta_a, beta_b, upper)
    sf_upper = betainc(beta_b, beta_a, 1.0 - upper)
    sf_lower = betainc(beta_b, beta_a, 1.0 - lower)
    mass_cdf = np.maximum(cdf_upper - cdf_lower, 0.0)
    mass_sf = np.maximum(sf_lower - sf_upper, 0.0)
    interval_mass = np.maximum(mass_cdf, mass_sf)

    log_weight = np.full(gap.shape, -np.inf, dtype=np.float64)
    resolved = (gap > 0.0) & (interval_mass > 0.0)
    log_weight[resolved] = (
        np.log(interval_mass[resolved]) - np.log(gap[resolved])
    )

    # When the CDF difference is below floating-point resolution, use the
    # continuous t -> f limit. The switch occurs only at machine-scale gaps.
    midpoint = 0.5 * (lower + upper)
    machine_scale = np.sqrt(np.finfo(np.float64).eps)
    limit_case = (~resolved) & (gap <= machine_scale)
    log_weight[limit_case] = (
        xlogy(beta_a[limit_case] - 1.0, midpoint[limit_case])
        + xlogy(beta_b[limit_case] - 1.0, 1.0 - midpoint[limit_case])
        - betaln(beta_a[limit_case], beta_b[limit_case])
    )
    return (
        log_weight, lower, upper, cdf_lower, cdf_upper, sf_upper, sf_lower
    )


def _draw_cimh_conditional_pi(
    f,
    t,
    beta_a,
    beta_b,
    lower,
    upper,
    cdf_lower,
    cdf_upper,
    sf_upper,
    sf_lower,
    rng,
):
    """Draw pi exactly from q|f,t,D = truncated Beta, then transform."""
    gap = upper - lower
    mass_cdf = np.maximum(cdf_upper - cdf_lower, 0.0)
    mass_sf = np.maximum(sf_lower - sf_upper, 0.0)
    use_sf = mass_sf > mass_cdf
    interval_mass = np.maximum(mass_cdf, mass_sf)

    pi = np.empty(f.shape, dtype=np.float64)
    q = np.empty(f.shape, dtype=np.float64)
    exact_equal = gap == 0.0
    if exact_equal.any():
        pi[exact_equal] = rng.random(exact_equal.sum())
        q[exact_equal] = f[exact_equal]

    inverse_rows = (~exact_equal) & (interval_mass > 0.0)
    cdf_rows = inverse_rows & (~use_sf)
    if cdf_rows.any():
        probability = cdf_lower[cdf_rows] + (
            rng.random(cdf_rows.sum()) * mass_cdf[cdf_rows]
        )
        q[cdf_rows] = betaincinv(
            beta_a[cdf_rows], beta_b[cdf_rows], probability
        )

    sf_rows = inverse_rows & use_sf
    if sf_rows.any():
        reflected_probability = sf_upper[sf_rows] + (
            rng.random(sf_rows.sum()) * mass_sf[sf_rows]
        )
        q[sf_rows] = 1.0 - betaincinv(
            beta_b[sf_rows], beta_a[sf_rows], reflected_probability
        )

    positive_gap = inverse_rows & (t > f)
    negative_gap = inverse_rows & (t < f)
    pi[positive_gap] = (q[positive_gap] - f[positive_gap]) / gap[positive_gap]
    pi[negative_gap] = (f[negative_gap] - q[negative_gap]) / gap[negative_gap]

    # If an incomplete-Beta tail is below machine resolution, sample directly
    # from p(pi|f,t,D) by exact rejection instead of approximating the interval.
    unresolved = (~exact_equal) & (
        (interval_mass <= 0.0)
        | (~np.isfinite(pi))
        | (pi < 0.0)
        | (pi > 1.0)
    )
    active = np.flatnonzero(unresolved)
    while active.size:
        proposal_pi = rng.random(active.size)
        proposal_q = f[active] + (t[active] - f[active]) * proposal_pi
        q_mode = np.clip(
            (beta_a[active] - 1.0)
            / (beta_a[active] + beta_b[active] - 2.0),
            lower[active],
            upper[active],
        )
        log_kernel = (
            xlogy(beta_a[active] - 1.0, proposal_q)
            + xlogy(beta_b[active] - 1.0, 1.0 - proposal_q)
        )
        log_kernel_max = (
            xlogy(beta_a[active] - 1.0, q_mode)
            + xlogy(beta_b[active] - 1.0, 1.0 - q_mode)
        )
        accepted = np.log(rng.random(active.size)) < np.minimum(
            0.0, log_kernel - log_kernel_max
        )
        accepted_rows = active[accepted]
        pi[accepted_rows] = proposal_pi[accepted]
        q[accepted_rows] = proposal_q[accepted]
        active = active[~accepted]

    return pi


def _full_bayes_cimh_binary(
    V1,
    N,
    C0_1,
    C1_1,
    ncal,
    rng,
    prior,
    iterations=4000,
    burn_in=1000,
    thin=1,
    ncal1=None,
):
    """Vectorized exact-target CIMH sampler: one chain per replicate."""
    V1 = np.asarray(V1, dtype=np.int64)
    C0_1 = np.asarray(C0_1, dtype=np.int64)
    C1_1 = np.asarray(C1_1, dtype=np.int64)
    if not (V1.shape == C0_1.shape == C1_1.shape):
        raise ValueError("V1, C0_1, and C1_1 must have identical shapes")
    if iterations <= burn_in or burn_in < 0 or thin < 1:
        raise ValueError("Require iterations > burn_in >= 0 and thin >= 1")

    a_pi, b_pi, a_f, b_f, a_t, b_t = map(float, prior)
    if min(a_pi, b_pi, a_f, b_f, a_t, b_t) <= 0.0:
        raise ValueError("All Beta prior shape parameters must be positive")
    if not np.allclose((a_pi, b_pi), (1.0, 1.0), rtol=0.0, atol=0.0):
        raise ValueError("Analytic CIMH collapse requires the uniform pi prior")

    n_reps = V1.size
    V0 = N - V1
    C0_0 = ncal - C0_1
    C1_0 = (ncal if ncal1 is None else ncal1) - C1_1
    retained = len(range(burn_in, iterations, thin))
    pi_draws = np.empty((n_reps, retained), dtype=np.float64)
    beta_a = V1.astype(np.float64) + 1.0
    beta_b = V0.astype(np.float64) + 1.0
    f_alpha = C0_1.astype(np.float64) + a_f
    f_beta = C0_0.astype(np.float64) + b_f
    t_alpha = C1_1.astype(np.float64) + a_t
    t_beta = C1_0.astype(np.float64) + b_t

    # The initialization uses the fixed independence proposal. It affects only
    # warm-up; all subsequent proposals receive the exact collapsed MH correction.
    f = rng.beta(f_alpha, f_beta)
    t = rng.beta(t_alpha, t_beta)
    terms = _collapsed_beta_interval_terms(f, t, beta_a, beta_b)
    log_weight = terms[0]
    initialization_attempts = 0
    while (~np.isfinite(log_weight)).any():
        invalid = ~np.isfinite(log_weight)
        f[invalid] = rng.beta(f_alpha[invalid], f_beta[invalid])
        t[invalid] = rng.beta(t_alpha[invalid], t_beta[invalid])
        terms = _collapsed_beta_interval_terms(f, t, beta_a, beta_b)
        log_weight = terms[0]
        initialization_attempts += 1
        if initialization_attempts > 1000:
            raise FloatingPointError(
                "Unable to initialize finite collapsed CIMH weights"
            )

    accepted_count = np.zeros(n_reps, dtype=np.int64)
    kept = 0
    for iteration in range(iterations):
        proposal_f = rng.beta(f_alpha, f_beta)
        proposal_t = rng.beta(t_alpha, t_beta)
        proposal_terms = _collapsed_beta_interval_terms(
            proposal_f, proposal_t, beta_a, beta_b
        )
        proposal_log_weight = proposal_terms[0]
        log_acceptance = np.minimum(0.0, proposal_log_weight - log_weight)
        accepted = np.log(rng.random(n_reps)) < log_acceptance
        accepted_count += accepted

        f[accepted] = proposal_f[accepted]
        t[accepted] = proposal_t[accepted]
        log_weight[accepted] = proposal_log_weight[accepted]
        for position in range(1, len(terms)):
            terms[position][accepted] = proposal_terms[position][accepted]

        if iteration >= burn_in and (iteration - burn_in) % thin == 0:
            pi_draws[:, kept] = _draw_cimh_conditional_pi(
                f, t, beta_a, beta_b, *terms[1:], rng
            )
            kept += 1

    if kept != retained:
        raise RuntimeError(f"Stored {kept} posterior draws; expected {retained}")
    return pi_draws, accepted_count / float(iterations)
