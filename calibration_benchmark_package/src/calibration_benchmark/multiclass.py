"""K-class quantification with random calibration, matched or under label shift."""
from __future__ import annotations

from functools import partial

import numpy as np
from scipy.stats import norm

from ._multiclass_numerics import (
    ccc_constrained_correction, estimate_ccc, matched_mle_marginals,
    ppi_estimate, project_to_simplex,
)
from ._multiclass_shift import mle_estimate
from ._result import MulticlassResult
from ._utils import _counts, _interval_probs, _positive_int, _real, _rng
from .binary import _clopper_pearson

_SOURCE = {
    "classify_count": "CC", "labels": "Labels", "ppi": "PPI",
    "constrained_bootstrap": "CCC", "shrinkage_bootstrap": "Shrinkage-CCC",
    "moment_propagation": "BMP", "mle": "MLE",
    "bayes_weak": "Bayes", "bayes_shrinkage": "Shrinkage-Bayes",
}
METHODS = tuple(_SOURCE)
__all__ = ["estimate_prevalence", "METHODS", "MulticlassResult"]
_NUMERIC_ERRORS = (ArithmeticError, RuntimeError, np.linalg.LinAlgError)


def _shrinkage(k, strength, epsilon):
    strength = _real(strength, "strength")
    epsilon = _real(epsilon, "anchor_epsilon")
    if strength <= 0 or not 0 < epsilon < 1:
        raise ValueError("strength must be positive and anchor_epsilon must be in (0, 1)")
    eta = np.full((k, k), strength * epsilon / (k - 1))
    np.fill_diagonal(eta, strength * (1 - epsilon))
    return eta


def _draw_summary(samples, fit, count, minimum, probs, diagnostics):
    accepted = []
    diagnostics.update(draws_requested=count, minimum_usable=minimum)
    for args in samples:
        try:
            point = fit(*args)
            if not np.isfinite(point).all():
                raise ArithmeticError("Nonfinite draw")
            accepted.append(point)
        except _NUMERIC_ERRORS as exc:
            diagnostics.setdefault("first_draw_failure", str(exc))
    diagnostics["draws_usable"] = len(accepted)
    if len(accepted) < minimum:
        return None
    draws = np.asarray(accepted)
    low, high = np.quantile(draws, probs, axis=0)
    return draws.mean(axis=0), low, high


def _bootstrap_fit(target, calibration, method, eta, population, protocol, rng,
                   count, probs, compute_interval, diag, alternating):
    if method == "mle" and population == "label_shift":
        extended = protocol == "paper"
        initial = mle_estimate(target, calibration, interior_starts=extended, alternating=alternating)
        point = initial[0]

        def fit(v, c):
            return mle_estimate(v, c, initial if extended else None, interior_starts=extended)[0]
    else:
        if method == "mle":
            fit = matched_mle_marginals
        elif method == "ppi":
            def fit(v, c):
                return project_to_simplex(ppi_estimate(v, c)[0])
        else:
            fit = partial(estimate_ccc, pseudocount=eta)
        point = fit(target, calibration)
    if not compute_interval:
        return point, None, None, "ok"
    n, m, k = int(target.sum()), int(calibration.sum()), len(target)
    vstar = rng.multinomial(n, target / n, size=count)
    cstar = rng.multinomial(m, (calibration / m).ravel(), size=count).reshape(-1, k, k)
    minimum = (4 * count + 4) // 5
    if protocol == "k20" and population == "label_shift" and method in (
            "constrained_bootstrap", "shrinkage_bootstrap"):
        minimum = count
    result = _draw_summary(zip(vstar, cstar), fit, count, minimum, probs, diag)
    if result is None:
        # A failed bootstrap leaves the original-sample point estimate intact.
        missing = np.full(k, np.nan)
        return point, missing, missing, "bootstrap_incomplete"
    _, low, high = result
    return point, low, high, "ok"


def estimate_prevalence(target_counts, calibration_counts=None, *, method="constrained_bootstrap",
                        population="matched", protocol="auto", confidence_level=.95,
                        interval="auto", n_bootstrap=1500, n_draws=4000, rng=None,
                        strength=20., anchor_epsilon=.05, chains=4, iterations=6000,
                        burn_in=2000, stan_directory=None, stan_adapt_delta=None,
                        stan_max_treedepth=10, mle_alternating=False) -> MulticlassResult:
    """Estimate the K class fractions and marginal intervals in input order.

    Supply K target prediction counts and a K by K calibration table (true
    classes in rows, predictions in columns). Counts are independent random
    samples. Matched populations share prevalences and confusion probabilities.
    Label shift allows distinct prevalences but retains shared confusion rows.

    Methods accept descriptive names in METHODS or the source CSV identifiers.
    The paper protocol uses projected PPI with percentile bootstrap. The k20
    protocol uses raw PPI with untruncated Wald intervals and the K20 transfer
    fitting rules. Auto chooses k20 at K=20 and paper elsewhere. interval=None
    suppresses bounds. rng is a seed or NumPy Generator. Stan uses independent
    chains, iterations including burn-in, and temporary CSVs unless a directory
    is supplied. See docs/multiclass.md for diagnostics and failure policies.
    """
    k = np.size(target_counts)
    if k < 2:
        raise ValueError("target_counts requires at least two classes")
    target = _counts(target_counts, (k,), "target_counts")
    if not isinstance(method, str):
        raise ValueError("method must be a multiclass method name")
    if method not in METHODS:
        method = next((name for name, source in _SOURCE.items() if source == method), None)
    if method is None:
        raise ValueError(f"method must be one of {METHODS} or their source identifiers")
    if population not in ("matched", "label_shift") or protocol not in ("auto", "paper", "k20"):
        raise ValueError("population must be matched/label_shift and protocol must be auto/paper/k20")
    if protocol == "auto":
        protocol = "k20" if k == 20 else "paper"
    if not isinstance(mle_alternating, bool):
        raise TypeError("mle_alternating must be bool")
    if mle_alternating and (method, population, protocol) != ("mle", "label_shift", "paper"):
        raise ValueError("Alternating MLE starts require the paper label-shift MLE")
    if interval not in ("auto", None):
        raise ValueError("interval must be 'auto' or None")
    calibration = None if calibration_counts is None else _counts(calibration_counts, (k,k), "calibration_counts")
    if calibration is None and method != "classify_count":
        raise ValueError("calibration_counts are required for this method")
    is_bayes = method in ("bayes_weak", "bayes_shrinkage")
    if not is_bayes and (stan_directory is not None or stan_adapt_delta is not None):
        raise ValueError("Stan output and adaptation options require a Bayesian method")
    probs = _interval_probs(confidence_level)
    generator = _rng(rng)
    missing = np.full(k, np.nan)
    settings = dict(population=population, protocol=protocol, n_target=int(target.sum()),
                    n_calibration=None if calibration is None else int(calibration.sum()))
    diag = dict(draws_requested=0, draws_usable=0)
    estimand, status, kind = "prevalence", "ok", "percentile"
    eta = None
    if method in ("shrinkage_bootstrap", "bayes_shrinkage"):
        eta = _shrinkage(k, strength, anchor_epsilon)
        settings.update(strength=float(strength), anchor_epsilon=float(anchor_epsilon))
    try:
        if method in ("classify_count", "labels"):
            kind = "clopper_pearson"
            if method == "classify_count":
                counts, estimand = target, "predicted_prevalence"
            else:
                counts = calibration.sum(axis=1)
                if population == "label_shift":
                    estimand = "calibration_prevalence"
            point = counts / counts.sum()
            low, high = np.asarray([_clopper_pearson(x, counts.sum(), probs) for x in counts]).T
        elif method == "ppi" and protocol == "k20":
            kind = "wald"
            point, cov = ppi_estimate(target, calibration)
            if np.min(np.diag(cov)) < -1e-12:
                raise ArithmeticError("Negative estimated variance beyond roundoff")
            delta = norm.ppf(probs[1]) * np.sqrt(np.maximum(np.diag(cov), 0))
            low, high = point - delta, point + delta
            diag["covariance"] = cov.tolist()
        elif method == "moment_propagation":
            kind = "component"
            count = _positive_int(n_draws, "n_draws", minimum=2)
            settings["n_draws"] = count
            q = generator.dirichlet(target + 1., size=count)
            matrices = np.stack([generator.dirichlet(row + 1., size=count)
                                 for row in calibration], axis=1)
            summary = _draw_summary(zip(q, matrices), ccc_constrained_correction, count,
                                    3 * count // 4 + 1, probs, diag)
            if summary is None:
                point = low = high = missing
                status = "component_incomplete"
            else:
                point, low, high = summary
        elif is_bayes:
            from ._multiclass_stan import sample
            kind = "credible"
            chains = _positive_int(chains, "chains", minimum=2)
            iterations = _positive_int(iterations, "iterations")
            burn_in = _positive_int(burn_in, "burn_in", minimum=0)
            if iterations - burn_in < 4:
                raise ValueError("Stan requires at least four retained draws per chain")
            adapt = .99 if method == "bayes_shrinkage" else .9
            if stan_adapt_delta is not None:
                adapt = _real(stan_adapt_delta, "stan_adapt_delta")
            if not 0 < adapt < 1:
                raise ValueError("stan_adapt_delta must be in (0, 1)")
            seed = (int(rng) if isinstance(rng, (int, np.integer))
                    else int(generator.integers(1, 2**32)))
            if not 0 <= seed < 2**32:
                raise ValueError("Stan seed must fit uint32")
            settings.update(chains=chains, iterations=iterations, burn_in=burn_in, adapt_delta=adapt,
                            max_treedepth=_positive_int(stan_max_treedepth, "stan_max_treedepth"))
            point, low, high, status, diag = sample(
                target, calibration, np.ones((k, k)) if eta is None else eta,
                population, probs, seed, settings, stan_directory)
        else:
            count = _positive_int(n_bootstrap, "n_bootstrap", minimum=2)
            settings["n_bootstrap"] = count
            if method == "mle" and population == "label_shift":
                settings["mle_alternating"] = mle_alternating
            point, low, high, status = _bootstrap_fit(
                target, calibration, method, eta, population, protocol, generator, count,
                probs, interval is not None, diag, mle_alternating)
    except _NUMERIC_ERRORS as exc:
        if is_bayes:  # Setup/compilation exceptions require user action.
            raise
        diag["failure_reason"] = str(exc)
        status = "fit_failed"
        point = low = high = missing
    return MulticlassResult(estimate=tuple(map(float, point)),
                            ci_lower=None if interval is None else tuple(map(float, low)),
                            ci_upper=None if interval is None else tuple(map(float, high)),
                            method=method, source_label=_SOURCE[method], classes=tuple(range(k)),
                            estimand=estimand, confidence_level=float(confidence_level),
                            interval_kind="none" if interval is None else kind,
                            status=status, diagnostics=diag, settings=settings)
