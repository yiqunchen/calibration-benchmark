"""Original CmdStan backend for matched binary random calibration.

The model text matches the archived ``random_calibration.stan`` in the binary study.
The data specialize that model to K=2; posterior diagnostics follow
``binary-random-calibration/binary_core.py::sample_bayes``. Stan libraries
are loaded only when this backend is selected. CmdStan must already be installed.
"""
from __future__ import annotations

from contextlib import ExitStack
from functools import lru_cache
import hashlib
import importlib
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from filelock import FileLock
from platformdirs import user_cache_path


_STAN_CODE = r"""
data {
  int<lower=2> K;
  array[K] int<lower=0> V;
  array[K, K] int<lower=0> C;
  vector<lower=0>[K] alpha_p;
  array[K] vector<lower=0>[K] eta_M;
}
transformed data {
  array[K] int<lower=0> n;
  for (i in 1:K) {
    n[i] = sum(C[i]);
  }
}
parameters {
  simplex[K] p;
  array[K] simplex[K] M;
}
transformed parameters {
  simplex[K] q;
  q = rep_vector(0.0, K);
  for (i in 1:K) {
    q += p[i] * M[i];
  }
}
model {
  p ~ dirichlet(alpha_p);
  for (i in 1:K) {
    M[i] ~ dirichlet(eta_M[i]);
    C[i] ~ multinomial(M[i]);
  }
  n ~ multinomial(p);
  V ~ multinomial(q);
}
""".strip() + "\n"


def _optional_dependencies():
    try:
        return importlib.import_module("cmdstanpy"), importlib.import_module("arviz")
    except ImportError as exc:
        raise ImportError(
            "bayes_backend='stan' requires cmdstanpy and arviz; install the package or its compatible "
            "[stan] extra and configure an existing CmdStan installation. "
            "This function does not install CmdStan automatically."
        ) from exc


def _stan_data(V, C, prior):
    # Stan integers are signed 32-bit; its transformed row totals must fit too.
    maximum = np.iinfo(np.int32).max
    if int(V.sum()) > maximum or int(C.sum()) > maximum:
        raise ValueError("Stan requires target and calibration totals <= 2**31 - 1")
    a_pi, b_pi, a_f, b_f, a_t, b_t = prior
    return {"K": 2, "V": V.tolist(), "C": C.tolist(),
            "alpha_p": [b_pi, a_pi], "eta_M": [[b_f, a_f], [b_t, a_t]]}


@lru_cache(maxsize=8)
def _cached_model(source_path, cmdstan_path, version):
    # Include toolchain identity in the key so changing CMDSTAN does not reuse
    # a model from the previous toolchain in the same Python session.
    cmdstanpy, _ = _optional_dependencies()
    return cmdstanpy.CmdStanModel(stan_file=source_path)


def _prepare_model(directory, cmdstanpy):
    if not isinstance(directory, (str, os.PathLike)) or not os.fspath(directory):
        raise TypeError("stan_directory must be a nonempty directory path")
    directory = Path(directory).expanduser().resolve()
    if directory.exists() and not directory.is_dir():
        raise NotADirectoryError(f"stan_directory is not a directory: {directory}")
    try:
        cmdstan_path = str(Path(cmdstanpy.cmdstan_path()).resolve())
        version = cmdstanpy.cmdstan_version()
    except (ValueError, OSError) as exc:
        raise RuntimeError(
            "No usable CmdStan installation was found. Configure CMDSTAN before "
            "sampling, or install the archive toolchain with python -m cmdstanpy.install_cmdstan --version 2.35.0."
        ) from exc
    digest = hashlib.sha256(_STAN_CODE.encode("utf-8")).hexdigest()
    toolchain = hashlib.sha256((cmdstan_path + str(version)).encode()).hexdigest()[:12]
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / f"random_calibration_{digest}_{toolchain}.stan"
    # Never replace an arbitrary file, including a symlink at the reserved name.
    with FileLock(str(source) + ".lock"):
        return _load_model(source, cmdstan_path, version, digest)


def _load_model(source, cmdstan_path, version, digest):
    if source.is_symlink():
        raise FileExistsError(f"Refusing to use a symlink for Stan source: {source}")
    try:
        with source.open("x", encoding="utf-8") as stream:
            stream.write(_STAN_CODE)
    except FileExistsError:
        if source.read_text(encoding="utf-8") != _STAN_CODE:
            raise FileExistsError(f"Refusing to overwrite different Stan source: {source}") from None
    model = _cached_model(str(source), cmdstan_path, tuple(version) if version else None)
    return model, source.parent, digest, version


def _summarize_fit(fit, arviz, *, chains, retained, probs, directory, max_treedepth=10):
    draws = np.asarray(fit.stan_variable("p"), dtype=float)
    if (draws.shape != (chains * retained, 2) or not np.isfinite(draws).all()
            or (draws < 0).any()
            or not np.allclose(draws.sum(axis=1), 1., atol=1e-8, rtol=0)):
        raise RuntimeError("Stan returned invalid posterior prevalence draws")
    cube = np.asarray(fit.draws(), dtype=float)
    columns = list(fit.column_names)
    if cube.shape != (retained, chains, len(columns)):
        raise RuntimeError("Stan returned an unexpected draw cube shape")
    needed = {"pi": "p[2]", "f": "M[1,2]", "t": "M[2,2]", "q": "q[2]"}
    if not set(needed.values()).issubset(columns):
        raise RuntimeError("Stan output is missing model parameter columns")
    posterior = {name: cube[:, :, columns.index(column)].T.copy()
                 for name, column in needed.items()}
    if any(not np.isfinite(values).all() or ((values < 0) | (values > 1)).any()
           for values in posterior.values()):
        raise RuntimeError("Stan returned invalid parameter draws")
    summary = arviz.summary(posterior, kind="diagnostics", round_to="none")
    required = ["r_hat", "ess_bulk", "ess_tail", "mcse_mean"]
    if not set(required).issubset(summary.columns) or not set(needed).issubset(summary.index):
        raise RuntimeError("ArviZ output is missing required diagnostic columns or parameters")
    summary = summary.loc[list(needed)]
    summary.to_csv(directory / "parameter_summary.csv")
    methods = fit.method_variables()
    if any(name not in methods or np.shape(methods[name]) != (retained, chains)
           for name in ("energy__", "divergent__", "treedepth__")):
        raise RuntimeError("Stan output is missing correctly shaped sampler diagnostics")
    energies = np.asarray(methods["energy__"], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        bfmi = np.square(np.diff(energies, axis=0)).mean(0) / energies.var(0)
    max_rhat = float(summary.r_hat.max())
    min_bulk, min_tail = float(summary.ess_bulk.min()), float(summary.ess_tail.min())
    divergences = int(np.asarray(methods["divergent__"]).sum())
    treedepth = int((np.asarray(methods["treedepth__"]) >= max_treedepth).sum())
    finite = bool(np.isfinite(summary[required]).all().all()
                  and np.isfinite(bfmi).all())
    flags = [name for name, failed in (
        ("nonfinite_diagnostics", not finite), ("rhat", max_rhat >= 1.01),
        ("bulk_ess", min_bulk < 400), ("tail_ess", min_tail < 400),
        ("divergence", divergences > 0), ("treedepth", treedepth > 0),
        ("bfmi", bfmi.min() < .3)) if failed]
    parameters = {}
    for name, row in summary.iterrows():
        available = bool(np.isfinite(row[required]).all())
        parameters[name] = {
            "rhat": float(row.r_hat), "ess_bulk": float(row.ess_bulk),
            "ess_tail": float(row.ess_tail), "mcse_mean": float(row.mcse_mean),
            "available": available,
            "diagnostic_ok": bool(available and row.r_hat < 1.01
                                  and row.ess_bulk >= 400 and row.ess_tail >= 400),
        }
    pi = posterior["pi"]
    first = pi[0]
    lower, upper = np.quantile(pi, probs)
    first_low, first_high = np.quantile(first, probs)
    sd = float(pi.std(ddof=1))
    mean_diff = float(first.mean() - pi.mean())
    endpoint_diff = float(max(abs(first_low - lower), abs(first_high - upper)))
    diagnostics = {
        "sampler": "cmdstan_nuts", "diagnostics_ok": not flags,
        "diagnostic_status": "warning" if flags else "ok",
        "status": "flagged" if flags else "pass", "flags": flags,
        "warnings": tuple("Stan diagnostic failed: " + flag for flag in flags),
        "parameters": parameters, "max_rhat": max_rhat,
        "min_bulk_ess": min_bulk, "min_tail_ess": min_tail,
        "divergences": divergences, "max_treedepth_hits": treedepth,
        "min_bfmi": float(bfmi.min()), "bfmi": tuple(float(x) for x in bfmi),
        "chains": chains, "draws_per_chain": retained,
        "pi_mcse_mean": float(summary.loc["pi", "mcse_mean"]), "pi_posterior_sd": sd,
        "first_chain_mean": float(first.mean()), "first_chain_low": float(first_low),
        "first_chain_high": float(first_high), "first_chain_mean_difference": mean_diff,
        "first_chain_endpoint_max_difference": endpoint_diff,
        "first_chain_mean_difference_sd": abs(mean_diff) / sd if sd > 0 else float("nan"),
        "first_chain_endpoint_difference_sd": endpoint_diff / sd if sd > 0 else float("nan"),
        "output_dir": str(directory),
    }
    return pi, diagnostics


def _sample_stan_posterior(V, C, *, prior, iterations, burn_in, thin, chains,
                           seed, stan_directory, probs, adapt_delta, max_treedepth):
    """Run original NUTS settings, retaining ceil((iterations-burn_in)/thin).

    CmdStan and Gibbs both keep this number of draws, but the trajectories and
    thinning phases are sampler-specific; equal seeds do not imply equal draws.
    The caller validates general counts, priors, sampler settings, and seed.
    Each fit has an independent output directory. Explicit destinations retain CSVs.
    """
    data = _stan_data(V, C, prior)
    cmdstanpy, arviz = _optional_dependencies()
    started = time.monotonic()
    cache = (user_cache_path("calibration-benchmark") / "stan"
             if stan_directory is None else stan_directory)
    model, directory, digest, version = _prepare_model(cache, cmdstanpy)
    with ExitStack() as stack:
        if stan_directory is None:
            output = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="calibration-fit-")))
        else:
            output = Path(tempfile.mkdtemp(prefix="fit_", dir=directory))
        sampling_started = time.monotonic()
        fit = model.sample(
            data=data, chains=chains, parallel_chains=chains, threads_per_chain=1,
            chain_ids=list(range(1, chains + 1)), seed=int(seed), iter_warmup=burn_in,
            iter_sampling=iterations - burn_in, thin=thin, adapt_delta=adapt_delta,
            max_treedepth=max_treedepth, metric="diag_e", inits=2., save_warmup=False,
            sig_figs=18, show_progress=False, show_console=False, refresh=100,
            output_dir=str(output),
        )
        sampling_seconds = time.monotonic() - sampling_started
        retained = (iterations - burn_in + thin - 1) // thin
        draws, diagnostics = _summarize_fit(
            fit, arviz, chains=chains, retained=retained, probs=probs, directory=output,
            max_treedepth=max_treedepth)
    if stan_directory is None:
        diagnostics["output_dir"] = None
    diagnostics.update(
        iterations=iterations, burn_in=burn_in, thin=thin, stan_seed=int(seed),
        model_sha256=digest, cmdstan_version=version,
        sampling_seconds=sampling_seconds, total_seconds=time.monotonic() - started,
    )
    return draws, diagnostics
