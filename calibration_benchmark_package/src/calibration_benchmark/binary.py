"""Binary prevalence estimators for independent calibration and target samples.

`estimate_prevalence` is a public calculation function. Calibration rows index
true labels (0, 1), columns index predictions (0, 1). Random calibration has
common population prevalence; stratified calibration conditions on row quotas.
Both designs assume a fixed confusion matrix shared with the target sample.
See docs/methods.md for equations, provenance, and deliberate source differences.
"""
from __future__ import annotations

import numpy as np
from scipy.special import betaincinv
from scipy.stats import norm

from ._result import BinaryResult
from ._utils import _clip01, _counts, _interval_probs, _positive_int, _real, _rng

__all__ = ["estimate_prevalence", "METHODS"]

METHODS = (
    "classify_count", "corrected_count", "constrained_bootstrap", "shrinkage_bootstrap",
    "moment_propagation", "bayes_weak", "bayes_shrinkage", "mle", "ppi", "labels",
)
_SOURCE_LABELS = {
    "classify_count": "random E0; notebook E0",
    "corrected_count": "notebook E1/E2 (adapted random-row variance)",
    "constrained_bootstrap": "random E1; notebook E3",
    "shrinkage_bootstrap": "random E2; notebook E4",
    "moment_propagation": "random E3; notebook E5",
    "bayes_weak": "random E4; notebook E6 (matched likelihood)",
    "bayes_shrinkage": "random E5; notebook E7 (matched likelihood)",
    "mle": "random MLE; write-up matched-prevalence MLE",
    "ppi": "random PPI; write-up raw PPI",
    "labels": "random Labels; complete-case",
}
_STRATIFIED_SOURCE_LABELS = {
    "classify_count": "stratified notebook E0",
    "corrected_count": "stratified notebook E1/E2",
    "constrained_bootstrap": "stratified notebook E3",
    "shrinkage_bootstrap": "stratified notebook E4",
    "moment_propagation": "stratified notebook E5",
    "bayes_weak": "stratified notebook E6 (conditional likelihood, CIMH)",
    "bayes_shrinkage": "stratified notebook E7 (conditional likelihood, CIMH)",
}
_DEFAULT_INTERVAL = {
    "classify_count": "clopper_pearson", "labels": "clopper_pearson",
    "corrected_count": "wald", "mle": "wald", "ppi": "wald",
    "constrained_bootstrap": "percentile", "shrinkage_bootstrap": "percentile",
    "moment_propagation": "component", "bayes_weak": "credible",
    "bayes_shrinkage": "credible",
}


def _raw_corrected_count(q, f, t, *, tol=1e-12):
    """Preserve infeasible inverses; an uninformative classifier is undefined."""
    q, f, t = np.broadcast_arrays(q, f, t)
    gap = t - f
    return np.divide(q - f, gap, out=np.full(q.shape, np.nan), where=np.abs(gap) > tol)


def _rates(C, *, pseudocount=None):
    adjusted = C.astype(float) if pseudocount is None else C + pseudocount
    totals = adjusted.sum(axis=-1)
    positive = np.divide(adjusted[..., 1], totals,
                         out=np.full(totals.shape, np.nan), where=totals > 0)
    return positive[..., 0], positive[..., 1]


def _delta_wald_variance(q, f, t, raw, N, n0, n1):
    # Conditional calibration row rates have asymptotically zero covariance.
    # Random calibration uses the realized row totals, not a fixed quota ncal.
    return (q * (1 - q) / N + (1 - raw)**2 * f * (1 - f) / n0
            + raw**2 * t * (1 - t) / n1) / (t - f)**2


def _wald(point, variance, probs):
    if variance < -1e-12:
        raise ArithmeticError("estimated variance is negative beyond floating-point roundoff")
    # The upper probability can round to 1 for a valid level very close to 1.
    half_width = norm.isf(probs[0]) * np.sqrt(max(0., variance))
    return float(point - half_width), float(point + half_width)


def _clopper_pearson(successes, total, probs):
    lower = 0. if successes == 0 else betaincinv(successes, total - successes + 1, probs[0])
    upper = 1. if successes == total else 1 - betaincinv(total - successes, successes + 1, probs[0])
    return float(lower), float(upper)


def _binary_bootstrap_counts(V, C, *, n_bootstrap, rng, calibration_design="random"):
    """Resample counts under the actual calibration sampling design.

    Random calibration resamples the whole 2x2 table in row-major order. For
    stratified calibration, each row has a fixed quota and an independent
    binomial draw. The target is drawn first in either design. Preserve the
    random branch exactly because saved-run replay depends on its RNG order.
    """
    if calibration_design == "stratified":
        N = int(V.sum())
        positives = rng.binomial(N, V[1] / N, size=n_bootstrap)
        target = np.column_stack((N - positives, positives))
        calibration = np.empty((n_bootstrap, 2, 2), dtype=np.int64)
        for label in range(2):
            quota = int(C[label].sum())
            positives = rng.binomial(quota, C[label, 1] / quota, size=n_bootstrap)
            calibration[:, label, 0] = quota - positives
            calibration[:, label, 1] = positives
        return target, calibration
    target = rng.multinomial(int(V.sum()), V / V.sum(), size=n_bootstrap)
    calibration = rng.multinomial(int(C.sum()), (C / C.sum()).ravel(),
                                 size=n_bootstrap).reshape(-1, 2, 2)
    return target, calibration


def _bootstrap(V, C, *, pseudocount, n_bootstrap, rng, tol, probs,
               calibration_design, bootstrap_invalid):
    Vstar, Cstar = _binary_bootstrap_counts(
        V, C, n_bootstrap=n_bootstrap, rng=rng, calibration_design=calibration_design)
    f, t = _rates(Cstar, pseudocount=pseudocount)
    draws = _clip01(_raw_corrected_count(Vstar[:, 1] / V.sum(), f, t, tol=tol))
    usable = np.isfinite(draws)
    # The 80% rule permits at most one failed draw per five attempts. Integer
    # division rounds the allowed failures down for budgets such as six draws.
    minimum = {"fail": n_bootstrap, "min_80pct": n_bootstrap - n_bootstrap // 5,
               "omit": 1}[bootstrap_invalid]
    n_usable = int(usable.sum())
    diagnostics = {"draws_requested": n_bootstrap, "draws_usable": n_usable,
                   "minimum_usable": minimum,
                   "draws_invalid": int((~usable).sum()),
                   "bootstrap_invalid": bootstrap_invalid,
                   "empty_row_draws": int(np.any(Cstar.sum(axis=2) == 0, axis=1).sum()),
                   "nonidentifiable_draws": int((np.abs(t - f) <= tol).sum())}
    if n_usable < minimum:
        return (float("nan"), float("nan")), "bootstrap_incomplete", diagnostics
    bounds = tuple(float(x) for x in np.quantile(draws[usable], probs))
    status = "ok" if n_usable == n_bootstrap else "bootstrap_partial"
    return bounds, status, diagnostics


def _moment_propagation(V, C, *, component_prior, n_draws, rng, tol, probs,
                        calibration_design="random"):
    # Independent component posteriors do not impose the structural likelihood.
    # Dirichlet draws match the random-calibration source's RNG ordering.
    # API Beta(a,b) is success/failure, whereas Dirichlet rows are [0,1].
    a, b = component_prior
    if calibration_design == "stratified":
        # The historical notebook uses Beta draws; this keeps its single-row
        # RNG ordering as well as the conditional component distributions.
        q = rng.beta(V[1] + a, V[0] + b, size=n_draws)
        f = rng.beta(C[0, 1] + a, C[0, 0] + b, size=n_draws)
        t = rng.beta(C[1, 1] + a, C[1, 0] + b, size=n_draws)
    else:
        alpha = np.array([b, a])
        q = rng.dirichlet(V + alpha, size=n_draws)[:, 1]
        f = rng.dirichlet(C[0] + alpha, size=n_draws)[:, 1]
        t = rng.dirichlet(C[1] + alpha, size=n_draws)[:, 1]
    draws = _clip01(_raw_corrected_count(q, f, t, tol=tol))
    valid = np.isfinite(draws)
    diagnostics = {"draws_requested": n_draws, "draws_usable": int(valid.sum())}
    if not valid.all():
        return float("nan"), (float("nan"), float("nan")), "component_incomplete", diagnostics
    return float(draws.mean()), tuple(float(x) for x in np.quantile(draws, probs)), "ok", diagnostics


def _mle(V, C):
    N, m = int(V.sum()), int(C.sum())
    columns = C.sum(axis=0)
    if np.any((columns == 0) & (V > 0)):
        return float("nan"), float("nan"), "nonunique_empty_column"
    b = np.divide(C[1], columns, out=np.zeros(2), where=columns > 0)
    pooled = (V + columns) / (N + m)
    point = float(b @ pooled)
    A = float((b**2) @ pooled)
    variance = (A - point**2) / (N + m) + (point - A) / m
    return point, variance, "ok"


def _ppi(V, C):
    N, m = int(V.sum()), int(C.sum())
    q = V[1] / N
    residual = (C[1, 0] - C[0, 1]) / m
    variance = q * (1 - q) / N + ((C[1, 0] + C[0, 1]) / m - residual**2) / m
    return float(q + residual), float(variance)


def _shrinkage_parameters(strength, anchor_epsilon, *, proper):
    strength = _real(strength, "strength")
    epsilon = _real(anchor_epsilon, "anchor_epsilon")
    if strength < 0 or (proper and strength == 0):
        raise ValueError("strength must be positive for Bayes and nonnegative for bootstrap")
    if not 0 < epsilon < .5:
        raise ValueError("anchor_epsilon must lie strictly between 0 and 0.5")
    pseudo = strength * np.array([[1 - epsilon, epsilon], [epsilon, 1 - epsilon]])
    if proper and (not np.isfinite(pseudo).all() or (pseudo <= 0).any()):
        raise ValueError("strength and anchor_epsilon must give finite positive Beta parameters")
    return strength, epsilon, pseudo


def estimate_prevalence(
    target_counts, calibration_counts=None, *, method="constrained_bootstrap",
    calibration_design="random", confidence_level=.95, interval="auto",
    n_bootstrap=1500, n_draws=4000, strength=20., anchor_epsilon=.05,
    component_prior=(1., 1.), iterations=4000, burn_in=1000, thin=1,
    chains=None, rng=None, tol=1e-12, bayes_backend="auto", stan_directory=None,
    bootstrap_invalid="auto", stan_adapt_delta=None, stan_max_treedepth=None,
) -> BinaryResult:
    """Estimate positive-class prevalence using one selected method.

    Parameters
    ----------
    target_counts : array-like, shape (2,)
        Counts of predicted negatives/positives in the independent target sample.
    calibration_counts : array-like, shape (2, 2), optional
        [[TN, FP], [FN, TP]]. Random calibration has random row totals;
        stratified calibration fixes both row totals, which must be positive.
        Required except for ``classify_count``. Labels are error-free.
    method : str
        One of ``METHODS``; descriptive names avoid conflicting legacy E labels.
    calibration_design : str
        "random" assumes matched population prevalence, allowing unequal sample
        proportions. "stratified" conditions on fixed class quotas, so their
        ratio is not evidence about prevalence. Both designs share classifier
        false-positive and true-positive rates with the target population.
    interval : str or None
        "auto" chooses the method's interval. None disables reported bounds.
        ``constrained_bootstrap`` also supports "asymptotic", which projects
        the RAW delta-Wald endpoints. Explicit interval names appear in METHODS
        documentation. Component intervals are not full posterior intervals.
    rng : int, numpy.random.Generator, or None
        Integer seeds reproduce calls; a Generator is consumed in place. Global
        NumPy RNG state is untouched. Bootstrap sampling order is target then C.
    n_bootstrap, n_draws : int
        Bootstrap attempts and independent component draws, respectively.
    bootstrap_invalid : {"auto", "min_80pct", "fail", "omit"}
        For percentile intervals, "auto" selects "min_80pct". At least 80%
        of requested resamples must give finite estimates. "fail" requires
        every draw, as in the random-calibration archive. "omit" requires
        one usable draw, as in the original stratified CI notebook.
        Bounds use all usable draws. Partial success is reported as
        ``bootstrap_partial``. Below the policy minimum, the original estimate
        is retained with NaN bounds and status ``bootstrap_incomplete``.
    strength, anchor_epsilon : float
        Calibration row pseudocount strength and softened-identity error rate.
        Used only for shrinkage methods. Epsilon must be in (0, 0.5).
    component_prior : (float, float)
        Beta(success, failure) prior for each of q, f, t in moment propagation.
    iterations, burn_in, thin : int
        Bayesian iterations INCLUDE burn-in. Each independent chain retains
        iterations indexed range(burn_in, iterations, thin).
    chains : int or None
        None selects four chains for random calibration or one for stratified
        CIMH. Gibbs and Stan require at least two; CIMH requires exactly one.
    bayes_backend : {"auto", "gibbs", "stan", "cimh"}
        "auto" chooses Stan for random calibration and the original one-chain
        collapsed independence MH (CIMH) for stratified calibration. CIMH uses a
        uniform prevalence prior and descriptive one-chain diagnostics. Gibbs
        and Stan support only random calibration; CIMH supports only stratified.
        Stan runs the original repository's NUTS model
        and diagnostic thresholds, with cmdstanpy and arviz
        and an existing CmdStan installation. An integer rng seed is passed
        unchanged to Stan and must be in [0, 2**32 - 1]. All backends retain
        ceil((iterations-burn_in)/thin) draws per chain; trajectories differ.
    stan_directory : path-like, optional
        Supply a directory to retain model and per-fit CSV/diagnostic files.
        By default only the compiled model is cached and fit files are temporary.
        Valid only for Bayesian methods using the Stan backend.
    stan_adapt_delta : float, optional
        Stan target acceptance probability in (0, 1). The archive uses 0.9.
    stan_max_treedepth : int, optional
        Positive Stan tree-depth limit. Hits are counted against this limit.
        The archive uses 10.
    tol : float
        Absolute denominator tolerance in [0, 1). Near-singular inverse-based
        methods report nonidentifiability instead of choosing an arbitrary point.

    Returns
    -------
    BinaryResult
        Scalar estimate for class 1, interval, settings, status, and diagnostics.
        Input errors raise; statistical failures are explicit result statuses.
        ``classify_count`` estimates predicted prevalence q, not true prevalence.
        All remaining methods target true prevalence pi. Check status before use.
    """
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if not isinstance(calibration_design, str) or calibration_design not in ("random", "stratified"):
        raise ValueError("calibration_design must be 'random' or 'stratified'")
    if calibration_design == "stratified" and method in ("labels", "mle", "ppi"):
        raise ValueError(f"{method} requires random calibration; fixed quotas do not measure prevalence")
    if not isinstance(bayes_backend, str) or bayes_backend not in ("auto", "gibbs", "stan", "cimh"):
        raise ValueError("bayes_backend must be 'auto', 'gibbs', 'stan', or 'cimh'")
    is_bayes = method in ("bayes_weak", "bayes_shrinkage")
    if bayes_backend in ("stan", "cimh") and not is_bayes:
        raise ValueError(f"bayes_backend='{bayes_backend}' is only valid for Bayesian methods")
    if is_bayes:
        if bayes_backend == "auto":
            bayes_backend = "cimh" if calibration_design == "stratified" else "stan"
        if (bayes_backend == "cimh") != (calibration_design == "stratified"):
            raise ValueError("CIMH requires stratified calibration; Gibbs and Stan require random calibration")
    if stan_directory is not None and (not is_bayes or bayes_backend != "stan"):
        raise ValueError("stan_directory is only valid for Bayesian methods with bayes_backend='stan'")
    if (stan_adapt_delta is not None or stan_max_treedepth is not None) and bayes_backend != "stan":
        raise ValueError("stan_adapt_delta and stan_max_treedepth require the Stan backend")
    V = _counts(target_counts, (2,), "target_counts")
    C = None if calibration_counts is None else _counts(calibration_counts, (2, 2), "calibration_counts")
    if C is None and method != "classify_count":
        raise ValueError(f"calibration_counts is required for {method}")
    if (calibration_design == "stratified" and method != "classify_count"
            and np.any(C.sum(axis=1) == 0)):
        raise ValueError("stratified calibration requires a positive fixed quota in each row")
    probs = _interval_probs(confidence_level)
    confidence_level = float(confidence_level)
    tol = _real(tol, "tol")
    if not 0 <= tol < 1:
        raise ValueError("tol must lie in [0, 1)")
    generator = _rng(rng)
    selected_interval = _DEFAULT_INTERVAL[method] if interval == "auto" else interval
    allowed = {None, _DEFAULT_INTERVAL[method]}
    if method == "constrained_bootstrap":
        allowed.add("asymptotic")
    if not isinstance(selected_interval, (str, type(None))) or selected_interval not in allowed:
        raise ValueError(f"interval is incompatible with {method}; allowed: {list(allowed)}")
    if not isinstance(bootstrap_invalid, str) or bootstrap_invalid not in ("auto", "min_80pct", "fail", "omit"):
        raise ValueError("bootstrap_invalid must be 'auto', 'min_80pct', 'fail', or 'omit'")
    if bootstrap_invalid == "auto" and selected_interval == "percentile":
        bootstrap_invalid = "min_80pct"
    if bootstrap_invalid in ("min_80pct", "omit") and selected_interval != "percentile":
        raise ValueError(f"bootstrap_invalid={bootstrap_invalid!r} requires a percentile bootstrap interval")
    settings = {"calibration_design": calibration_design,
                "population_model": ("matched_prevalence" if calibration_design == "random"
                                     else "conditional_fixed_rows"),
                "tol": tol, "n_target": int(V.sum()),
                "n_calibration": None if C is None else int(C.sum())}
    if selected_interval == "percentile":
        settings["bootstrap_invalid"] = bootstrap_invalid
    if calibration_design == "stratified" and C is not None:
        settings["calibration_row_totals"] = tuple(int(n) for n in C.sum(axis=1))
    if isinstance(rng, (int, np.integer)):
        settings["seed"] = int(rng)
    status = "ok"
    diagnostics = {"draws_requested": 0, "draws_usable": 0}
    point, bounds = float("nan"), (float("nan"), float("nan"))
    N = int(V.sum())
    q = float(V[1] / N)

    if method == "classify_count":
        point = q
        if selected_interval:
            bounds = _clopper_pearson(int(V[1]), N, probs)
    elif method == "labels":
        n1, m = int(C[1].sum()), int(C.sum())
        point = n1 / m
        if selected_interval:
            bounds = _clopper_pearson(n1, m, probs)
    elif method in ("corrected_count", "constrained_bootstrap", "shrinkage_bootstrap"):
        pseudo = None
        if method == "shrinkage_bootstrap":
            strength, anchor_epsilon, pseudo = _shrinkage_parameters(strength, anchor_epsilon, proper=False)
            settings.update(strength=strength, anchor_epsilon=anchor_epsilon)
        if method != "corrected_count":
            n_bootstrap = _positive_int(n_bootstrap, "n_bootstrap", minimum=2)
            settings["n_bootstrap"] = n_bootstrap
        f, t = _rates(C, pseudocount=pseudo)
        diagnostics.update(f_hat=float(f), t_hat=float(t), q_hat=q)
        if not np.isfinite([f, t]).all():
            status = "empty_calibration_class"
        elif abs(t - f) <= tol:
            status = "nonidentifiable"
        else:
            raw = float(_raw_corrected_count(q, f, t, tol=tol))
            diagnostics["raw_estimate"] = raw
            point = raw if method == "corrected_count" else float(_clip01(raw))
            if selected_interval in ("wald", "asymptotic"):
                variance = float(_delta_wald_variance(q, f, t, raw, N, *C.sum(axis=1)))
                diagnostics["variance"] = variance
                bounds = _wald(raw, variance, probs)
                if selected_interval == "asymptotic":
                    bounds = tuple(float(x) for x in _clip01(bounds))
            elif selected_interval == "percentile":
                bounds, status, bootstrap_diagnostics = _bootstrap(
                    V, C, pseudocount=pseudo, n_bootstrap=n_bootstrap,
                    rng=generator, tol=tol, probs=probs, calibration_design=calibration_design,
                    bootstrap_invalid=bootstrap_invalid)
                diagnostics.update(bootstrap_diagnostics)
    elif method == "moment_propagation":
        n_draws = _positive_int(n_draws, "n_draws", minimum=2)
        prior = np.asarray(component_prior)
        if prior.shape != (2,):
            raise ValueError("component_prior must contain two positive Beta parameters")
        prior = tuple(_real(x, "component_prior parameter") for x in prior)
        if min(prior) <= 0:
            raise ValueError("component_prior parameters must be positive")
        settings.update(n_draws=n_draws, component_prior=prior)
        point, bounds, status, diagnostics = _moment_propagation(
            V, C, component_prior=prior, n_draws=n_draws, rng=generator, tol=tol,
            probs=probs, calibration_design=calibration_design)
    elif method in ("bayes_weak", "bayes_shrinkage"):
        iterations = _positive_int(iterations, "iterations", minimum=2)
        burn_in = _positive_int(burn_in, "burn_in", minimum=0)
        thin = _positive_int(thin, "thin")
        if chains is None:
            chains = 1 if bayes_backend == "cimh" else 4
        chains = _positive_int(chains, "chains", minimum=1 if bayes_backend == "cimh" else 2)
        if bayes_backend == "cimh" and chains != 1:
            raise ValueError("the original CIMH backend requires exactly one chain")
        if burn_in >= iterations or len(range(burn_in, iterations, thin)) < 4:
            raise ValueError("Bayesian settings must retain at least four draws per chain after burn_in")
        prior = (1., 1., 1., 1., 1., 1.)
        if method == "bayes_shrinkage":
            strength, anchor_epsilon, pseudo = _shrinkage_parameters(strength, anchor_epsilon, proper=True)
            prior = (1., 1., pseudo[0, 1], pseudo[0, 0], pseudo[1, 1], pseudo[1, 0])
            settings.update(strength=strength, anchor_epsilon=anchor_epsilon)
        settings.update(iterations=iterations, burn_in=burn_in, thin=thin, chains=chains,
                        prior=prior, bayes_backend=bayes_backend)
        if bayes_backend == "stan":
            from ._stan import _sample_stan_posterior

            adapt_delta = .9 if stan_adapt_delta is None else _real(stan_adapt_delta, "stan_adapt_delta")
            if not 0 < adapt_delta < 1:
                raise ValueError("stan_adapt_delta must lie strictly between zero and one")
            max_depth = 10 if stan_max_treedepth is None else _positive_int(stan_max_treedepth, "stan_max_treedepth")
            if isinstance(rng, (int, np.integer)):
                stan_seed = int(rng)
                if not 0 <= stan_seed <= np.iinfo(np.uint32).max:
                    raise ValueError("Stan rng seed must lie in [0, 2**32 - 1]")
            else:
                stan_seed = int(generator.integers(0, 2**32, dtype=np.uint64))
            draws, diagnostics = _sample_stan_posterior(
                V, C, prior=prior, iterations=iterations, burn_in=burn_in, thin=thin,
                chains=chains, seed=stan_seed, stan_directory=stan_directory, probs=probs,
                adapt_delta=adapt_delta, max_treedepth=max_depth)
            settings.update(stan_seed=stan_seed, stan_directory=None if stan_directory is None else str(stan_directory),
                            adapt_delta=adapt_delta, max_treedepth=max_depth, metric="diag_e", inits=2.,
                            sig_figs=18)
        elif bayes_backend == "cimh":
            from ._cimh import _sample_cimh

            draws, diagnostics = _sample_cimh(
                V, C, prior=prior, iterations=iterations, burn_in=burn_in,
                thin=thin, rng=generator, probs=probs)
        else:
            from ._bayes import _sample_posterior

            draws, diagnostics = _sample_posterior(
                V, C, prior=prior, iterations=iterations, burn_in=burn_in,
                thin=thin, chains=chains, rng=generator)
        point = float(draws.mean())
        bounds = tuple(float(x) for x in np.quantile(draws, probs))
        diagnostics.update(draws_requested=int(draws.size), draws_usable=int(np.isfinite(draws).sum()))
        if not diagnostics["diagnostics_ok"]:
            status = "sampler_diagnostic_flag"
    elif method == "mle":
        point, variance, status = _mle(V, C)
        diagnostics["variance"] = variance
        if selected_interval and status == "ok":
            bounds = _wald(point, variance, probs)
    elif method == "ppi":
        point, variance = _ppi(V, C)
        diagnostics["variance"] = variance
        if selected_interval:
            bounds = _wald(point, variance, probs)

    if selected_interval is None:
        bounds = (None, None)
    return BinaryResult(
        estimate=point, ci_lower=bounds[0], ci_upper=bounds[1],
        estimand="predicted_prevalence" if method == "classify_count" else "prevalence",
        method=method, source_label=(_SOURCE_LABELS if calibration_design == "random"
                                     else _STRATIFIED_SOURCE_LABELS)[method],
        interval_kind=selected_interval or "none", confidence_level=confidence_level,
        settings=settings, status=status, diagnostics=diagnostics,
    )
