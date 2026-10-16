"""Private Bayesian inference for binary, randomly sampled calibration data.

The population prevalence ``pi`` is shared by calibration and target samples.
With false-positive probability ``f`` and sensitivity ``t``, the likelihood is
``Multinomial(C; [(1-pi)(1-f), (1-pi)f, pi(1-t), pi*t])`` times
``Binomial(V[1]; sum(V), q)``, where ``q = (1-pi)*f + pi*t``. Thus calibration
row totals inform prevalence. This is the binary specialization of the random
calibration model in ``scripts/prevalence_k5_parallel.py``.

Introducing the unobserved true labels of target items gives exact conjugate
Gibbs updates. "Exact" describes the conditionals, not a finite Monte Carlo
estimate: a run can mix poorly, especially with little calibration information.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import expit, ndtri
from scipy.stats import rankdata


_LOWER_FLOAT = np.nextafter(0.0, 1.0)
_UPPER_FLOAT = np.nextafter(1.0, 0.0)


def _split_chains(draws: np.ndarray) -> np.ndarray:
    """Split chains in half, discarding the central draw for an odd length."""
    half = draws.shape[1] // 2
    return np.concatenate((draws[:, :half], draws[:, -half:]), axis=0)


def _rank_normalize(draws: np.ndarray) -> np.ndarray:
    """Transform pooled average ranks using the Blom normal-score formula."""
    ranks = rankdata(draws, method="average").reshape(draws.shape)
    return ndtri((ranks - 3.0 / 8.0) / (draws.size + 1.0 / 4.0))


def _basic_rhat(draws: np.ndarray) -> float:
    """Compute variance-based R-hat for already transformed, split chains."""
    n = draws.shape[1]
    within = float(np.var(draws, axis=1, ddof=1).mean())
    between_means = float(np.var(draws.mean(axis=1), ddof=1))
    if within == 0.0:
        # Identical constants contain no information about mixing, so R-hat
        # must not become 1 merely because all chains got stuck together.
        return float("inf") if between_means > 0.0 else float("nan")
    variance = ((n - 1.0) / n) * within + between_means
    return float(np.sqrt(variance / within))


def _effective_sample_size(draws: np.ndarray) -> float:
    """Estimate multichain ESS by Geyer's initial positive/monotone sequence.

    The variance estimate uses both within-chain and between-chain variation.
    FFT autocovariances use denominator N. Pair sums start at lags (0, 1),
    are truncated at the first nonpositive pair, then made nonincreasing.
    We conservatively cap ESS at the number of draws rather than reporting
    larger values for antithetic chains. Input chains have already been split.

    Formulas follow the Stan Reference Manual, Posterior Analysis:
    https://mc-stan.org/docs/reference-manual/analysis.html
    """
    m, n = draws.shape
    centered = draws - draws.mean(axis=1, keepdims=True)
    fft_length = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(centered, n=fft_length, axis=1)
    autocov = np.fft.irfft(spectrum * spectrum.conj(), n=fft_length, axis=1)
    autocov = autocov[:, :n] / n
    within = float(np.var(draws, axis=1, ddof=1).mean())
    variance = (n - 1.0) / n * within + float(np.var(draws.mean(axis=1), ddof=1))
    if not np.isfinite(variance) or variance <= 0.0:
        return 0.0
    rho = 1.0 - (within - autocov.mean(axis=0)) / variance
    rho[0] = 1.0
    even_length = (n // 2) * 2
    pairs = rho[:even_length].reshape(-1, 2).sum(axis=1)
    first_nonpositive = np.flatnonzero(pairs <= 0.0)
    if first_nonpositive.size:
        pairs = pairs[: first_nonpositive[0]]
    if not pairs.size:
        return float(m * n)
    pairs = np.minimum.accumulate(pairs)
    autocorrelation_time = max(1.0, -1.0 + 2.0 * float(pairs.sum()))
    return float(min(m * n, m * n / autocorrelation_time))


def _diagnose_parameter(draws: np.ndarray) -> dict[str, Any]:
    """Summarize mixing; passing these checks is not proof of convergence.

    R-hat is the maximum of rank-normalized split R-hat and folded rank-
    normalized split R-hat (Vehtari et al., 2021, doi:10.1214/20-BA1221).
    Bulk ESS uses ranks; tail ESS is the smaller ESS of indicators below the
    pooled 5% and 95% quantiles. Mean ESS and mean MCSE use untransformed draws.
    MCSE describes simulation error in the posterior mean, not uncertainty
    about prevalence, and should not be trusted when the chains have not mixed.
    """
    unavailable: dict[str, Any] = {
        "rhat": float("nan"),
        "ess_bulk": 0.0,
        "ess_tail": 0.0,
        "ess_mean": 0.0,
        "mcse_mean": float("nan"),
        "diagnostic_ok": False,
        "available": False,
    }
    if (
        draws.ndim != 2
        or draws.shape[0] < 2
        or draws.shape[1] < 8
        or not np.isfinite(draws).all()
    ):
        return unavailable

    split = _split_chains(draws)
    ranked = _rank_normalize(split)
    folded = _rank_normalize(np.abs(split - np.median(split)))
    rhat = max(_basic_rhat(ranked), _basic_rhat(folded))
    ess_bulk = _effective_sample_size(ranked)
    cutoffs = np.quantile(split, (0.05, 0.95))
    ess_tail = min(
        _effective_sample_size((split <= cutoff).astype(float)) for cutoff in cutoffs
    )
    ess_mean = _effective_sample_size(split)
    mcse = float(np.std(draws, ddof=1) / np.sqrt(ess_mean)) if ess_mean > 0 else float("nan")
    minimum_ess = 100 * draws.shape[0]
    passed = bool(
        np.isfinite(rhat)
        and rhat <= 1.01
        and ess_bulk >= minimum_ess
        and ess_tail >= minimum_ess
        and ess_mean >= minimum_ess
        and np.isfinite(mcse)
    )
    return {
        "rhat": float(rhat),
        "ess_bulk": ess_bulk,
        "ess_tail": ess_tail,
        "ess_mean": ess_mean,
        "mcse_mean": mcse,
        "diagnostic_ok": passed,
        "available": True,
    }


def _sample_posterior(
    V: np.ndarray,
    C: np.ndarray,
    *,
    prior: tuple[float, float, float, float, float, float],
    iterations: int,
    burn_in: int,
    thin: int,
    chains: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Draw prevalence from the matched-population random-calibration posterior.

    ``C[true_label, predicted_label]`` and ``V[predicted_label]`` contain counts
    for labels 0 and 1. All six positive prior parameters use success/failure
    Beta order: ``(a_pi, b_pi, a_f, b_f, a_t, b_t)``. The caller validates counts,
    priors, and settings. ``iterations`` includes burn-in; iteration indices
    ``range(burn_in, iterations, thin)`` are retained after their Gibbs update.
    The returned prevalence array has shape ``(chains, retained_per_chain)``.

    Chains have independent RNG streams seeded from the supplied generator,
    and independent dispersed U(0.05, 0.95) initial values. Global NumPy random
    state is never read or changed. The complete-data updates include both the
    randomly sampled calibration labels and imputed target labels. Calibration
    row totals MUST appear in the prevalence update for this sampling design.

    Diagnostics inspect pi, f, t, and q. They can identify some failures but
    cannot exclude missed modes or prove convergence. In particular, extremely
    weak calibration can leave the classifier direction poorly identified.
    """
    a_pi, b_pi, a_f, b_f, a_t, b_t = prior
    v0, v1 = (int(value) for value in V)
    c00, c01, c10, c11 = (int(value) for value in np.asarray(C).flat)
    n0, n1 = c00 + c01, c10 + c11
    retained = len(range(burn_in, iterations, thin))
    samples = np.empty((chains, retained, 4), dtype=float)
    seeds = rng.integers(0, np.iinfo(np.uint64).max, size=chains, dtype=np.uint64)
    boundary_clips = 0

    for chain, seed in enumerate(seeds):
        chain_rng = np.random.default_rng(seed)
        pi, f, t = chain_rng.uniform(0.05, 0.95, size=3)
        position = 0
        for iteration in range(iterations):
            # Work in log odds to keep the conditional label probabilities
            # defined even when one classifier probability is extremely small.
            log_pi_odds = math.log(pi) - math.log1p(-pi)
            true1_given_positive = expit(log_pi_odds + math.log(t) - math.log(f))
            true1_given_negative = expit(log_pi_odds + math.log1p(-t) - math.log1p(-f))
            z11 = int(chain_rng.binomial(v1, true1_given_positive))
            z10 = int(chain_rng.binomial(v0, true1_given_negative))
            z01, z00 = v1 - z11, v0 - z10

            pi = float(chain_rng.beta(a_pi + n1 + z11 + z10, b_pi + n0 + z01 + z00))
            f = float(chain_rng.beta(a_f + c01 + z01, b_f + c00 + z00))
            t = float(chain_rng.beta(a_t + c11 + z11, b_t + c10 + z10))
            # Beta draws can round to an endpoint for extremely concentrated
            # boundary priors. Move only exact floating-point endpoints inward
            # so log odds remain defined, and disclose every such adjustment.
            if pi == 0.0 or pi == 1.0:
                boundary_clips += 1
                pi = max(_LOWER_FLOAT, min(_UPPER_FLOAT, pi))
            if f == 0.0 or f == 1.0:
                boundary_clips += 1
                f = max(_LOWER_FLOAT, min(_UPPER_FLOAT, f))
            if t == 0.0 or t == 1.0:
                boundary_clips += 1
                t = max(_LOWER_FLOAT, min(_UPPER_FLOAT, t))
            if iteration >= burn_in and (iteration - burn_in) % thin == 0:
                samples[chain, position] = pi, f, t, (1.0 - pi) * f + pi * t
                position += 1

    parameters = {
        name: _diagnose_parameter(samples[:, :, index])
        for index, name in enumerate(("pi", "f", "t", "q"))
    }
    unavailable = any(not value["available"] for value in parameters.values())
    failed = tuple(name for name, value in parameters.items() if not value["diagnostic_ok"])
    warnings: list[str] = []
    if unavailable:
        warnings.append("Diagnostics require at least two chains with eight finite retained draws each.")
    elif failed:
        warnings.append(
            "MCMC diagnostics failed for " + ", ".join(failed)
            + "; require R-hat <= 1.01 and bulk, tail, and mean ESS >= 100 per chain."
        )
    if boundary_clips:
        warnings.append(
            f"{boundary_clips} Beta draws rounded to floating-point boundaries and were moved inward."
        )
    diagnostics: dict[str, Any] = {
        "sampler": "latent_label_gibbs",
        "chains": chains,
        "iterations": iterations,
        "burn_in": burn_in,
        "thin": thin,
        "draws_per_chain": retained,
        "diagnostics_ok": not failed and boundary_clips == 0,
        "diagnostic_status": "unavailable" if unavailable else ("warning" if warnings else "ok"),
        "parameters": parameters,
        "warnings": tuple(warnings),
        "numerical_boundary_clips": boundary_clips,
    }
    return samples[:, :, 0].copy(), diagnostics
