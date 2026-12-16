"""K-class quantification with random calibration, matched or under label shift."""
from __future__ import annotations

from functools import partial
import warnings

import numpy as np

from ._multiclass_numerics import (
    ccc_constrained_correction, clean_simplex_roundoff, estimate_ccc, matched_mle_marginals,
    project_to_simplex, raw_ppi,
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


def _shrinkage(k, strength, epsilon):
    strength = _real(strength, "strength")
    epsilon = _real(epsilon, "anchor_epsilon")
    if strength <= 0 or not 0 < epsilon < 1:
        raise ValueError("strength must be positive and anchor_epsilon must be in (0, 1)")
    eta = np.full((k, k), strength * epsilon / (k - 1))
    np.fill_diagonal(eta, strength * (1 - epsilon))
    return eta


def _draws_above_threshold(target_draws, calibration_draws, fit, diag, k,
                          component=False, transfer_mle=False):
    """Attempt all draws. One unusable class makes that draw unusable."""
    count, minimum = diag["draws_requested"], diag["minimum_usable"]
    label = "BMP" if component else "Bootstrap"
    if np.shape(target_draws) != (count, k) or np.shape(calibration_draws) != (count, k, k):
        required = "draws" if component else "paired draws"
        raise ValueError(f"{label} requires all {count} {required}.")
    draws = np.empty((count, k))
    usable = np.zeros(count, dtype=bool)
    for index, (target, calibration) in enumerate(zip(target_draws, calibration_draws)):
        try:
            draws[index] = fit(target, calibration)
            if not np.isfinite(draws[index]).all():
                name = "Solver" if component else "Bootstrap fit"
                raise ArithmeticError(f"{name} returned a nonfinite point estimate.")
            usable[index] = True
        except Exception as exc:
            draw = f"draw {index + 1}" if transfer_mle else f"{label} draw {index + 1}/{count}"
            diag.setdefault("first_draw_failure", f"{draw}: {type(exc).__name__}: {exc}")

    accepted = int(usable.sum())
    diag["draws_usable"] = accepted
    if accepted < minimum:
        if component:
            reason = f"bmp_insufficient_usable: {accepted}/{count} usable draws; required > {minimum - 1}"
        elif transfer_mle:
            reason = (f"bootstrap_insufficient_usable: {accepted}/{count} usable; "
                      f"minimum={minimum}; failed={count - accepted}")
        else:
            reason = (f"bootstrap_insufficient_usable: {accepted}/{count} usable draws; "
                      f"required at least {minimum}")
        raise RuntimeError(f"{reason}; first failure: {diag['first_draw_failure']}")
    if transfer_mle and accepted < count:
        warnings.warn(
            f"MLE bootstrap: {accepted}/{count} usable; failed={count - accepted}; "
            f"percentile interval uses all successful fits; first failure: {diag['first_draw_failure']}",
            RuntimeWarning, stacklevel=2)
    return draws[usable]


def _paired_bootstrap_draws(target, calibration, count, rng):
    """Resample the target counts and the full random-calibration table independently."""
    n, m = int(target.sum()), int(calibration.sum())
    k = len(target)
    return (rng.multinomial(n, target / n, size=count),
            rng.multinomial(m, (calibration / m).ravel(), size=count).reshape(-1, k, k))


def _bootstrap_fit(target, calibration, method, eta, population, rng, count, probs,
                   compute_interval, diag, alternating, bootstrap_samples, mle_solver):
    k = len(target)
    transfer_mle = method == "mle" and population == "label_shift"
    if transfer_mle:
        if mle_solver == "newton":
            from ._multiclass_newton import mle_estimate_many
            initial = mle_estimate_many([target], [calibration])[0]
            if isinstance(initial, Exception):
                raise initial
        else:
            initial = mle_estimate(target, calibration, alternating=alternating)
        point = initial[0]

        def fit(v, c):
            if mle_solver == "newton":
                result = next(batch)
                if isinstance(result, Exception):
                    raise result
                estimate, _ = result
            else:
                estimate, _ = mle_estimate(v, c, initial)
            if np.shape(estimate) != (k,):
                raise ValueError("Bootstrap MLE must return a K-vector.")
            # Validate without changing the estimate used in the percentiles.
            clean_simplex_roundoff(estimate)
            return estimate
    else:
        if method == "mle":
            fit = matched_mle_marginals
        elif method == "ppi":
            def fit(v, c):
                return project_to_simplex(raw_ppi(v, c))
        else:
            fit = partial(estimate_ccc, pseudocount=eta)
        point = fit(target, calibration)
        if method != "ppi" and not np.isfinite(point).all():
            name = "Matched MLE" if method == "mle" else "Solver"
            raise ArithmeticError(f"{name} returned a nonfinite point estimate.")
    if not compute_interval:
        return point, None, None, "ok"

    minimum = (4 * count + 4) // 5
    diag.update(draws_requested=count, minimum_usable=minimum)
    missing = np.full(k, np.nan)
    try:
        vstar, cstar = bootstrap_samples(target, calibration, count, rng)
    except Exception as exc:
        diag["failure_reason"] = f"Bootstrap resampling: {type(exc).__name__}: {exc}"
        return point, missing, missing, "bootstrap_incomplete"

    try:
        if method == "ppi":
            if np.shape(vstar) != (count, k) or np.shape(cstar) != (count, k, k):
                raise ValueError(f"PPI requires all {count} paired draws.")
            # Project each paired fit before taking the marginal percentiles.
            n, m = target.sum(), calibration.sum()
            raw = vstar / n + (cstar.sum(axis=2) - cstar.sum(axis=1)) / m
            finite = np.isfinite(raw).all(axis=1)
            diag["draws_usable"] = int(finite.sum())
            if diag["draws_usable"] < minimum:
                raise RuntimeError("PPI bootstrap has insufficient finite fits.")
            draws = project_to_simplex(raw[finite])
        else:
            if transfer_mle and mle_solver == "newton":
                batch = iter(mle_estimate_many(vstar, cstar))
            draws = _draws_above_threshold(vstar, cstar, fit, diag, k, transfer_mle=transfer_mle)
        low, high = np.quantile(draws, probs, axis=0)
    except Exception as exc:
        # A failed bootstrap leaves the original-sample point estimate intact.
        diag["failure_reason"] = f"{type(exc).__name__}: {exc}"
        return point, missing, missing, "bootstrap_incomplete"
    return point, low, high, "ok"


def _validate_result_shape(point, low, high, k, interval):
    values = (point,) if interval is None else (point, low, high)
    if any(np.shape(value) != (k,) for value in values):
        raise ValueError("Method results must contain K components.")


def _count_interval(counts, probs):
    """Classwise Clopper–Pearson intervals, including empty and full counts."""
    total = counts.sum()
    return np.asarray([_clopper_pearson(x, total, probs) for x in counts]).T


def estimate_prevalence(target_counts, calibration_counts=None, *, method="constrained_bootstrap",
                        population="matched", confidence_level=.95,
                        interval="auto", n_bootstrap=1500, n_draws=4000, rng=None,
                        strength=20., anchor_epsilon=.05, chains=4, iterations=6000,
                        burn_in=2000, stan_directory=None, stan_adapt_delta=None,
                        stan_max_treedepth=10, mle_alternating=False,
                        mle_solver="slsqp") -> MulticlassResult:
    """Estimate the K class fractions and marginal intervals in input order.

    Supply K target prediction counts and a K by K calibration table (true
    classes in rows, predictions in columns). Counts are independent random
    samples. Matched populations share prevalences and confusion probabilities.
    Label shift allows distinct prevalences but retains shared confusion rows.

    Methods accept descriptive names in METHODS or the source CSV identifiers.
    PPI projects the original estimate and each paired bootstrap fit onto the
    probability simplex before computing marginal percentiles. interval=None suppresses bounds.
    Matched MLE is closed form. Label-shift MLE checks for an exact fit
    before using multistart SLSQP by default at every K, including K=20.
    Only 20-class label-shift MLE accepts mle_solver="newton". If Newton
    cannot certify a solution, a warning precedes SLSQP on the same data.
    rng is a seed or NumPy Generator. Stan uses independent
    chains, iterations including burn-in, and temporary CSVs unless a directory
    is supplied. See docs/multiclass.md for diagnostics and failure policies.
    """
    return _estimate_prevalence(
        target_counts, calibration_counts, method=method, population=population,
        confidence_level=confidence_level, interval=interval, n_bootstrap=n_bootstrap,
        n_draws=n_draws, rng=rng, strength=strength, anchor_epsilon=anchor_epsilon,
        chains=chains, iterations=iterations, burn_in=burn_in, stan_directory=stan_directory,
        stan_adapt_delta=stan_adapt_delta, stan_max_treedepth=stan_max_treedepth,
        mle_alternating=mle_alternating, mle_solver=mle_solver,
    )


def _estimate_prevalence(target_counts, calibration_counts=None, *, method="constrained_bootstrap",
                         population="matched", confidence_level=.95, interval="auto",
                         n_bootstrap=1500, n_draws=4000, rng=None, strength=20., anchor_epsilon=.05,
                         chains=4, iterations=6000, burn_in=2000, stan_directory=None,
                         stan_adapt_delta=None, stan_max_treedepth=10, mle_alternating=False,
                         bootstrap_samples=_paired_bootstrap_draws, mle_solver="slsqp"):
    """The simulation runner can share its paired bootstrap samples across methods."""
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
    if population not in ("matched", "label_shift"):
        raise ValueError("population must be 'matched' or 'label_shift'")
    if mle_solver not in ("slsqp", "newton"):
        raise ValueError("mle_solver must be slsqp or newton")
    if mle_solver == "newton":
        if (method, population, k) != ("mle", "label_shift", 20):
            raise ValueError("Newton requires a 20-class label-shift MLE")
        if mle_alternating:
            raise ValueError("Alternating starts require the SLSQP solver")
    if not isinstance(mle_alternating, bool):
        raise TypeError("mle_alternating must be bool")
    if mle_alternating and (method, population) != ("mle", "label_shift"):
        raise ValueError("Alternating starts require a label-shift MLE")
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
    settings = dict(population=population, n_target=int(target.sum()),
                    n_calibration=None if calibration is None else int(calibration.sum()))
    diag = dict(draws_requested=0, draws_usable=0)
    estimand, status, kind = "prevalence", "ok", "percentile"
    eta = None
    if method in ("shrinkage_bootstrap", "bayes_shrinkage"):
        eta = _shrinkage(k, strength, anchor_epsilon)
        settings.update(strength=float(strength), anchor_epsilon=float(anchor_epsilon))
    # Validate user options before entering the method's numerical failure boundary.
    if method == "moment_propagation":
        count = _positive_int(n_draws, "n_draws", minimum=2)
        settings["n_draws"] = count
    elif not is_bayes and method not in ("classify_count", "labels"):
        count = _positive_int(n_bootstrap, "n_bootstrap", minimum=2)
        settings["n_bootstrap"] = count
    if is_bayes:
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
            population, probs, seed, settings, stan_directory, source_label=_SOURCE[method])
    else:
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
                low, high = _count_interval(counts, probs) if interval is not None else (None, None)
            elif method == "moment_propagation":
                kind = "component"
                diag.update(draws_requested=count, minimum_usable=3 * count // 4 + 1)
                q = generator.dirichlet(target + 1., size=count)
                matrices = np.stack([generator.dirichlet(row + 1., size=count)
                                     for row in calibration], axis=1)
                draws = _draws_above_threshold(q, matrices, ccc_constrained_correction,
                                              diag, k, component=True)
                point = draws.mean(axis=0)
                low, high = np.quantile(draws, probs, axis=0) if interval is not None else (None, None)
            else:
                if method == "mle" and population == "label_shift":
                    settings.update(mle_alternating=mle_alternating, mle_solver=mle_solver)
                point, low, high, status = _bootstrap_fit(
                    target, calibration, method, eta, population, generator, count,
                    probs, interval is not None, diag, mle_alternating, bootstrap_samples,
                    mle_solver)
            if method in ("classify_count", "labels", "moment_propagation"):
                _validate_result_shape(point, low, high, k, interval)
        except Exception as exc:
            # The K=5 PPI runner propagates original-sample errors. Its
            # bootstrap errors are isolated in _bootstrap_fit after projection.
            if method == "ppi":
                raise
            prefix = ""
            if method == "mle":
                prefix = "Point MLE: "
            elif method in ("constrained_bootstrap", "shrinkage_bootstrap"):
                prefix = "Point correction: "
            diag["failure_reason"] = f"{prefix}{type(exc).__name__}: {exc}"
            status = "component_incomplete" if method == "moment_propagation" else "fit_failed"
            point = low = high = missing
    # Bootstrap methods assemble their final result outside the interval fit's
    # error handler. A malformed return vector is an error in the method itself.
    _validate_result_shape(point, low, high, k, interval)
    return MulticlassResult(estimate=tuple(map(float, point)),
                            ci_lower=None if interval is None else tuple(map(float, low)),
                            ci_upper=None if interval is None else tuple(map(float, high)),
                            method=method, source_label=_SOURCE[method], classes=tuple(range(k)),
                            estimand=estimand, confidence_level=float(confidence_level),
                            interval_kind="none" if interval is None else kind,
                            status=status, diagnostics=diag, settings=settings)
