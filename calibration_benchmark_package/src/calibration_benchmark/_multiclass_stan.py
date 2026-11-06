"""Stan sampling for the matched and label-shift K-class likelihoods."""
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
from filelock import FileLock
from platformdirs import user_cache_path

from . import _stan

SHIFT_CODE = r"""
data {
  int<lower=2> K;
  array[K] int<lower=0> V;
  array[K, K] int<lower=0> C;
  vector<lower=0>[K] alpha_p;
  array[K] vector<lower=0>[K] eta_M;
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
  V ~ multinomial(q);
}
""".strip() + "\n"


def _model(directory, population, cmdstanpy):
    if population == "matched":
        return _stan._prepare_model(directory, cmdstanpy)[0]
    try:
        toolchain = str(Path(cmdstanpy.cmdstan_path()).resolve())
        version = cmdstanpy.cmdstan_version()
    except (OSError, ValueError) as exc:
        raise RuntimeError("Configure CMDSTAN or install CmdStan 2.35.0 before sampling.") from exc
    digest = hashlib.sha256((SHIFT_CODE + toolchain + str(version)).encode()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / f"label_shift_{digest}.stan"
    with FileLock(str(source) + ".lock"):
        if source.is_symlink():
            raise FileExistsError(f"Refusing symlink at Stan source: {source}")
        try:
            with source.open("x", encoding="utf8") as stream:
                stream.write(SHIFT_CODE)
        except FileExistsError:
            if source.read_text() != SHIFT_CODE:
                raise FileExistsError(f"Refusing different Stan source: {source}") from None
        return _stan._cached_model(str(source), toolchain, tuple(version) if version else None)


def sample(target, calibration, eta, population, probs, seed, settings, directory):
    if directory is not None and (not isinstance(directory, (str, os.PathLike))
                                  or not os.fspath(directory)):
        raise TypeError("stan_directory must be a nonempty path")
    cmdstanpy, az = _stan._optional_dependencies()
    maximum = np.iinfo(np.int32).max
    if max(target.sum(), calibration.sum()) > maximum:
        raise ValueError("Stan requires target and calibration totals <= 2**31 - 1")
    cache = (user_cache_path("calibration-benchmark") / "stan" if directory is None
             else Path(directory).expanduser().resolve())
    model = _model(cache, population, cmdstanpy)
    k = len(target)
    chains, warmup = settings["chains"], settings["burn_in"]
    retained = settings["iterations"] - warmup
    data = dict(K=k, V=target.tolist(), C=calibration.tolist(),
                alpha_p=[1.] * k, eta_M=eta.tolist())
    diagnostics = dict(draws_requested=chains * retained, draws_usable=0, stan_seed=seed)
    missing = np.full(k, np.nan)
    with ExitStack() as stack:
        if directory is None:
            out = stack.enter_context(tempfile.TemporaryDirectory(prefix="multiclass_fit_"))
            diagnostics["output_dir"] = None
        else:
            out = tempfile.mkdtemp(prefix="multiclass_fit_", dir=cache)
            diagnostics["output_dir"] = out
        try:
            fit = model.sample(
                data=data, chains=chains, parallel_chains=1, threads_per_chain=1,
                chain_ids=list(range(1, chains + 1)), seed=seed, iter_warmup=warmup,
                iter_sampling=retained, thin=1, adapt_delta=settings["adapt_delta"],
                max_treedepth=settings["max_treedepth"], metric="diag_e", inits=2.,
                save_warmup=False, sig_figs=10, show_progress=False, show_console=False,
                refresh=100, output_dir=out)
            posterior = fit.draws_xr(vars="p")
            draws = posterior["p"].transpose("chain", "draw", ...).values
            if (draws.shape != (chains, retained, k) or not np.isfinite(draws).all()
                    or (draws < 0).any() or not np.allclose(draws.sum(-1), 1, rtol=0, atol=1e-8)):
                raise RuntimeError("Invalid prevalence draws")
            rhat = az.rhat(posterior, method="rank")["p"].values
            ess = az.ess(posterior, method="bulk")["p"].values
            diagnostics.update(rhat=rhat.tolist(), ess_bulk=ess.tolist(),
                               divergences=int(np.sum(fit.divergences)),
                               max_treedepth_hits=int(np.sum(fit.max_treedepths)))
        except (RuntimeError, ValueError, OSError) as exc:
            diagnostics["failure_reason"] = str(exc)
            return missing, missing, missing, "sampler_failed", diagnostics
    # Reject the entire method if any p component fails R-hat or bulk ESS.
    if not (rhat.shape == (k,) and ess.shape == (k,) and np.isfinite(rhat).all() and np.isfinite(ess).all()
            and np.all(rhat < 1.01) and np.all(ess >= 400)):
        diagnostics["failure_reason"] = "At least one prevalence component failed R-hat or bulk ESS"
        return missing, missing, missing, "sampler_diagnostic_flag", diagnostics
    draws = draws.reshape(-1, k)
    diagnostics["draws_usable"] = len(draws)
    low, high = np.quantile(draws, probs, axis=0)
    return draws.mean(axis=0), low, high, "ok", diagnostics
