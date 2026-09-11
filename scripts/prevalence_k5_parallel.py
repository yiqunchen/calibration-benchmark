"""K=5 simulation workers and resumable process-pool runner (Python 3.8+)."""
from pathlib import Path
from itertools import combinations, product
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import hashlib
import inspect
import json
import logging
import multiprocessing as mp
import os
import platform
import signal
import sys
import tempfile
import time
import traceback

import numpy as np
import pandas as pd
import scipy
from scipy.special import betaincinv
import cmdstanpy
from cmdstanpy import CmdStanModel, cmdstan_path, cmdstan_version, set_cmdstan_path

def generate_counts(N, m, rng):
    """IID population sampling, represented by sufficient count statistics."""
    V = rng.multinomial(N, Q_TRUE)
    C = rng.multinomial(m, (P_TRUE[:, None] * M_TRUE).ravel()).reshape(K, K)
    return V, C


def calibration_matrix(C, pseudocount=None):
    C = np.asarray(C, dtype=float)
    counts = C if pseudocount is None else C + pseudocount
    totals = counts.sum(axis=-1, keepdims=True)
    return np.divide(counts, totals, out=np.full_like(counts, np.nan),
                     where=totals > 0)


def clopper_pearson(counts, N):
    counts = np.asarray(counts, dtype=int)
    lower, upper = np.zeros(K), np.ones(K)
    positive, below_N = counts > 0, counts < N
    lower[positive] = betaincinv(counts[positive], N - counts[positive] + 1,
                                ALPHA / 2.0)
    upper[below_N] = betaincinv(counts[below_N] + 1, N - counts[below_N],
                               1.0 - ALPHA / 2.0)
    return lower, upper


def simplex_least_squares_single(q, M):
    """Solve min ||M.T @ p-q||^2 on the simplex; supports singular M.

    Enumerate the 31 nonempty supports for K=5. Within each support, eliminate
    the last coefficient to enforce sum(p)=1, then solve affine least squares.
    Boundary optima occur on one of these supports; this is not clip/renormalize.
    """
    A = np.asarray(M, dtype=float).T
    q = np.asarray(q, dtype=float)
    if not (np.isfinite(A).all() and np.isfinite(q).all()):
        return np.full(K, np.nan)
    best, best_loss = None, np.inf
    for size in range(1, K + 1):
        for support in combinations(range(K), size):
            indices = np.asarray(support, dtype=int)
            block = A[:, indices]
            if size == 1:
                weights = np.ones(1)
            else:
                design = block[:, :-1] - block[:, [-1]]
                z = np.linalg.lstsq(design, q - block[:, -1], rcond=None)[0]
                weights = np.r_[z, 1.0 - z.sum()]
            if np.min(weights) < -SOLVER_TOL:
                continue
            # Remove roundoff only after a feasible affine minimizer is found.
            weights = np.maximum(weights, 0.0)
            weights /= weights.sum()
            candidate = np.zeros(K)
            candidate[indices] = weights
            loss = float(np.sum((A @ candidate - q) ** 2))
            if loss < best_loss:
                best, best_loss = candidate, loss
    if best is None:
        raise RuntimeError("No feasible simplex least-squares solution.")
    return best


def constrained_correction(q, M):
    """Batched exact feasible inversions; enumerate faces for remaining draws."""
    q, M = np.asarray(q, dtype=float), np.asarray(M, dtype=float)
    batch_shape = np.broadcast_shapes(q.shape[:-1], M.shape[:-2])
    q_batch = np.broadcast_to(q, batch_shape + (K,)).reshape(-1, K)
    M_batch = np.broadcast_to(M, batch_shape + (K, K)).reshape(-1, K, K)
    answer = np.full_like(q_batch, np.nan)
    finite = np.isfinite(q_batch).all(axis=1) & np.isfinite(M_batch).all(axis=(1, 2))
    pending = finite.copy()
    positions = np.flatnonzero(finite)
    if positions.size:
        singular_values = np.linalg.svd(M_batch[positions], compute_uv=False)
        invertible = singular_values[:, -1] > RAW_RANK_TOL * singular_values[:, 0]
        regular = positions[invertible]
        if regular.size:
            # Explicit trailing axis is compatible with both NumPy 1.x and 2.x.
            raw = np.linalg.solve(M_batch[regular].transpose(0, 2, 1),
                                  q_batch[regular, :, None])[..., 0]
            feasible = (np.isfinite(raw).all(axis=1)
                        & (raw.min(axis=1) >= -SOLVER_TOL)
                        & (np.abs(raw.sum(axis=1) - 1.0) <= SOLVER_TOL))
            accepted = regular[feasible]
            clean = np.maximum(raw[feasible], 0.0)
            answer[accepted] = clean / clean.sum(axis=1, keepdims=True)
            pending[accepted] = False
    for position in np.flatnonzero(pending):
        answer[position] = simplex_least_squares_single(q_batch[position],
                                                       M_batch[position])
    return answer.reshape(batch_shape + (K,))


def raw_corrected_count(q, M):
    """Retain unprojected intermediate; singular/empty rows give NaN."""
    if not np.isfinite(M).all():
        return np.full(K, np.nan)
    singular_values = np.linalg.svd(M, compute_uv=False)
    if singular_values[-1] <= RAW_RANK_TOL * singular_values[0]:
        return np.full(K, np.nan)
    return np.linalg.solve(M.T, q)


def draw_interval(draws):
    """No silent deletion of failed bootstrap/component draws."""
    draws = np.asarray(draws, dtype=float)
    usable = np.isfinite(draws).all(axis=1)
    count = int(usable.sum())
    if not usable.all():
        return np.full(K, np.nan), np.full(K, np.nan), count
    lower, upper = np.quantile(draws, INTERVAL_PROBS, axis=0)
    return lower, upper, count


def estimate_e0_e3(V, C, bootstrap_rng, component_rng):
    N, m = int(V.sum()), int(C.sum())
    qhat = V / N
    Mhat = calibration_matrix(C)
    Mshrink = calibration_matrix(C, ETA_SHRINK)
    raw = raw_corrected_count(qhat, Mhat)
    e0_low, e0_high = clopper_pearson(V, N)

    Vstar = bootstrap_rng.multinomial(N, qhat, size=BOOTSTRAP_DRAWS)
    Cstar = bootstrap_rng.multinomial(m, (C / m).ravel(),
                                     size=BOOTSTRAP_DRAWS).reshape(-1, K, K)
    e1_draws = constrained_correction(Vstar / N, calibration_matrix(Cstar))
    e2_draws = constrained_correction(Vstar / N,
                                      calibration_matrix(Cstar, ETA_SHRINK))
    e1_low, e1_high, e1_used = draw_interval(e1_draws)
    e2_low, e2_high, e2_used = draw_interval(e2_draws)
    e1_estimate = constrained_correction(qhat, Mhat)
    e2_estimate = constrained_correction(qhat, Mshrink)

    q_draws = component_rng.dirichlet(V + ALPHA_COMPONENT,
                                     size=E3_COMPONENT_DRAWS)
    M_draws = np.stack([
        component_rng.dirichlet(C[i] + ALPHA_COMPONENT, size=E3_COMPONENT_DRAWS)
        for i in range(K)
    ], axis=1)
    e3_draws = constrained_correction(q_draws, M_draws)
    e3_low, e3_high, e3_used = draw_interval(e3_draws)
    if e3_used != E3_COMPONENT_DRAWS:
        raise RuntimeError("A Dirichlet component draw failed constrained correction.")

    e1_status = ("empty_calibration_class" if not np.isfinite(e1_estimate).all()
                 else "bootstrap_incomplete" if e1_used != BOOTSTRAP_DRAWS else "ok")
    return {
        "E0": dict(estimate=qhat, ci_low=e0_low, ci_high=e0_high, status="ok",
                   interval_target="q", interval_method="marginal Clopper-Pearson",
                   draws_requested=0, draws_usable=0, raw_corrected_count=raw),
        "E1": dict(estimate=e1_estimate, ci_low=e1_low, ci_high=e1_high,
                   status=e1_status, interval_target="p",
                   interval_method="random-calibration percentile bootstrap",
                   draws_requested=BOOTSTRAP_DRAWS, draws_usable=e1_used,
                   raw_corrected_count=raw),
        "E2": dict(estimate=e2_estimate, ci_low=e2_low, ci_high=e2_high,
                   status="ok" if e2_used == BOOTSTRAP_DRAWS else "bootstrap_incomplete",
                   interval_target="p", interval_method="random-calibration percentile bootstrap",
                   draws_requested=BOOTSTRAP_DRAWS, draws_usable=e2_used,
                   raw_corrected_count=raw_corrected_count(qhat, Mshrink)),
        "E3": dict(estimate=e3_draws.mean(axis=0), ci_low=e3_low, ci_high=e3_high,
                   status="ok", interval_target="p", interval_method="component equal-tailed",
                   draws_requested=E3_COMPONENT_DRAWS, draws_usable=e3_used,
                   raw_corrected_count=np.full(K, np.nan)),
    }

STAN_CODE = r"""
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


def configure_cmdstan():
    # Use the selected conda environment, or an explicitly configured CMDSTAN.
    if not os.environ.get("CMDSTAN"):
        for candidate in (Path(sys.prefix) / "Library/bin/cmdstan",
                          Path(sys.prefix) / "bin/cmdstan"):
            if candidate.is_dir():
                set_cmdstan_path(str(candidate))
                break
    if os.name == "nt":
        directories = [Path(sys.prefix) / part for part in
                       ("Library/mingw-w64/bin", "Library/usr/bin", "Library/bin", "Scripts")]
        os.environ["PATH"] = os.pathsep.join(
            [str(path) for path in directories if path.is_dir()]
            + [os.environ.get("PATH", "")])
    return Path(cmdstan_path()).resolve(), cmdstan_version()


def compile_model(output_dir, cmdstan_dir, version):
    model_hash = hashlib.sha256(STAN_CODE.encode("utf-8")).hexdigest()
    build_hash = hashlib.sha256(
        (model_hash + str(cmdstan_dir) + str(version)).encode("utf-8")
    ).hexdigest()[:16]
    model_dir = PROJECT_ROOT / "tmp/stan_models" / VERSION / build_hash
    model_dir.mkdir(parents=True, exist_ok=True)
    stan_file = model_dir / "k5_random_calibration.stan"
    if not stan_file.exists() or stan_file.read_text(encoding="utf-8") != STAN_CODE:
        stan_file.write_text(STAN_CODE, encoding="utf-8")
    (output_dir / "k5_random_calibration.stan").write_text(STAN_CODE, encoding="utf-8")
    return CmdStanModel(stan_file=str(stan_file))


def fit_stan_method(model, method, V, C, seed, output_dir, sample_id):
    """Return only a replicate's posterior mean and marginal interval endpoints."""
    eta = ETA_WEAK if method == "E4" else ETA_SHRINK
    data = {"K": K, "V": V.astype(int).tolist(), "C": C.astype(int).tolist(),
            "alpha_p": ALPHA_P.tolist(), "eta_M": eta.tolist()}

    def sample_in(directory):
        fit = model.sample(
            data=data, chains=STAN_CHAINS, parallel_chains=1, threads_per_chain=1,
            chain_ids=[1], seed=int(seed), iter_warmup=STAN_WARMUP,
            iter_sampling=STAN_SAMPLING, thin=STAN_THIN,
            adapt_delta=STAN_ADAPT_DELTA, max_treedepth=STAN_MAX_TREEDEPTH,
            metric=STAN_METRIC, inits=STAN_INIT_RADIUS, adapt_engaged=True,
            save_warmup=False, sig_figs=STAN_SIG_FIGS,
            show_progress=False, show_console=False, refresh=100,
            output_dir=str(directory),
        )
        draws = np.asarray(fit.stan_variable("p"), dtype=float)
        expected_shape = (STAN_SAMPLING * STAN_CHAINS, K)
        if draws.shape != expected_shape:
            raise RuntimeError(f"Unexpected Stan draw shape: {draws.shape} != {expected_shape}")
        if (not np.isfinite(draws).all() or np.any(draws < 0.0)
                or not np.allclose(draws.sum(axis=1), 1.0, atol=1e-8, rtol=0.0)):
            raise RuntimeError("Stan returned invalid prevalence draws.")
        lower, upper = np.quantile(draws, INTERVAL_PROBS, axis=0)
        return dict(estimate=draws.mean(axis=0), ci_low=lower, ci_high=upper,
                    status="ok", interval_target="p", interval_method="Stan posterior equal-tailed",
                    draws_requested=STAN_SAMPLING, draws_usable=len(draws),
                    raw_corrected_count=np.full(K, np.nan), stan_seed=int(seed))

    if KEEP_STAN_DRAWS:
        directory = output_dir / "stan_draws" / sample_id / method
        directory.mkdir(parents=True, exist_ok=False)
        return sample_in(directory)
    # Generated fit files only; no recursive cleanup of arbitrary user directories.
    # Python 3.8 supports prefix/dir, but not ignore_cleanup_errors.
    with tempfile.TemporaryDirectory(prefix=f"{method}_",
                                     dir=output_dir / "stan_work") as directory:
        return sample_in(directory)



CONFIG_KEYS = ('PROJECT_ROOT', 'VERSION', 'RUN_MODE', 'QUICK_MODE', 'SEED', 'K', 'P_TRUE', 'M_TRUE', 'Q_TRUE', 'SCENARIO', 'N_GRID', 'NCAL_GRID', 'CALIBRATION_TOTAL_MULTIPLIER', 'N_REPS', 'BOOTSTRAP_DRAWS', 'E3_COMPONENT_DRAWS', 'CONFIDENCE_LEVEL', 'ALPHA', 'INTERVAL_PROBS', 'ANCHOR_EPSILON', 'ANCHOR_STRENGTH', 'H_ANCHOR', 'ALPHA_P', 'ALPHA_COMPONENT', 'ETA_WEAK', 'ETA_SHRINK', 'STAN_CHAINS', 'STAN_WARMUP', 'STAN_SAMPLING', 'STAN_THIN', 'STAN_ADAPT_DELTA', 'STAN_MAX_TREEDEPTH', 'STAN_METRIC', 'STAN_INIT_RADIUS', 'STAN_SIG_FIGS', 'KEEP_STAN_DRAWS', 'CHECKPOINT_REPS', 'SOLVER_TOL', 'RAW_RANK_TOL', 'METHOD_LABELS', 'OLD_METHOD_LABELS')

def atomic_json(payload, destination):
    destination = Path(destination)
    temporary = destination.with_name(f".{destination.name}.{time.time_ns()}.tmp")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                        allow_nan=False), encoding="utf-8")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)

def atomic_csv(frame, destination):
    destination = Path(destination)
    temporary = destination.with_name(f".{destination.name}.{time.time_ns()}.tmp")
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)

def count_record(sample_id, setting_index, N, ncal, rep, V, C, seeds):
    result = {"sample_id": sample_id, "scenario": SCENARIO,
              "setting_index": setting_index, "N": N, "ncal": ncal,
              "m_calibration": int(C.sum()), "rep": rep}
    result.update({f"seed_{name}": int(seed) for name, seed in seeds.items()})
    for i in range(K):
        result[f"V_{i+1}"] = int(V[i])
        result[f"n_{i+1}"] = int(C[i].sum())
        for j in range(K):
            result[f"C_{i+1}_{j+1}"] = int(C[i, j])
    return result

def result_records(sample_id, N, ncal, rep, V, C, method, result):
    rows = []
    for i in range(K):
        rows.append({
            "sample_id": sample_id, "scenario": SCENARIO, "N": N,
            "ncal": ncal, "m_calibration": int(C.sum()), "rep": rep,
            "method": method, "class": i + 1, "p_true": float(P_TRUE[i]),
            "q_true": float(Q_TRUE[i]), "qhat": float(V[i] / N),
            "n_class": int(C[i].sum()),
            "estimate": float(result["estimate"][i]),
            "ci_low": float(result["ci_low"][i]), "ci_high": float(result["ci_high"][i]),
            "interval_target": result["interval_target"],
            "interval_method": result["interval_method"], "status": result["status"],
            "draws_requested": result["draws_requested"],
            "draws_usable": result["draws_usable"],
            "raw_corrected_count": float(result["raw_corrected_count"][i]),
            "stan_seed": result.get("stan_seed", ""),
        })
    return rows

def source_notebook_hashes():
    paths = ["notebooks/prevalence_binary_e0_e7_cimh_v2.ipynb",
             "notebooks/prevalence_binary_e4_e5_stan_v1.ipynb"]
    return {path: hashlib.sha256((PROJECT_ROOT / path).read_bytes()).hexdigest()
            if (PROJECT_ROOT / path).is_file() else None for path in paths}

def build_run_config(cmdstan_dir, stan_version):
    settings = list(product(N_GRID, NCAL_GRID))
    expected_datasets = len(settings) * N_REPS
    run_id = None
    config = {
            "version": VERSION, "run_id": run_id, "run_mode": RUN_MODE,
            "status": "configured", "seed": SEED, "K": K,
            "p_true": P_TRUE.tolist(), "M_true": M_TRUE.tolist(), "q_true": Q_TRUE.tolist(),
            "N_grid": N_GRID, "ncal_grid": NCAL_GRID,
            "calibration_total_multiplier": CALIBRATION_TOTAL_MULTIPLIER,
            "calibration_totals": [CALIBRATION_TOTAL_MULTIPLIER * n for n in NCAL_GRID],
            "calibration_design": "independent IID sample from the same population as target",
            "ncal_definition": "nominal level; total m=multiplier*ncal; rows are random",
            "target_calibration_overlap": False, "calibration_p_likelihood_included": True,
            "n_reps": N_REPS, "expected_datasets": expected_datasets,
            "expected_result_rows": expected_datasets * len(METHOD_LABELS) * K,
            "confidence_level": CONFIDENCE_LEVEL, "intervals": "classwise marginal",
            "methods": METHOD_LABELS, "old_method_labels": OLD_METHOD_LABELS,
            "bootstrap_draws": BOOTSTRAP_DRAWS, "e3_component_draws": E3_COMPONENT_DRAWS,
            "bootstrap_model": "independent Mult(N,V/N) and Mult(m,vec(C/m)); random row totals",
            "bootstrap_missing_draw_policy": "retain replicate; unavailable interval if any draw fails",
            "constraint": "minimize unweighted squared residual over the simplex",
            "solver_tolerance": SOLVER_TOL, "raw_rank_tolerance": RAW_RANK_TOL,
            "priors": {"alpha_p": ALPHA_P.tolist(), "component": ALPHA_COMPONENT.tolist(),
                       "E4_eta_M": ETA_WEAK.tolist(), "E5_eta_M": ETA_SHRINK.tolist()},
            "anchor": {"epsilon": ANCHOR_EPSILON, "lambda": ANCHOR_STRENGTH,
                       "H": H_ANCHOR.tolist()},
            "stan": {"sampler": "NUTS", "chains": STAN_CHAINS,
                     "iter_warmup": STAN_WARMUP, "iter_sampling": STAN_SAMPLING,
                     "thin": STAN_THIN, "parallel_chains": 1, "threads_per_chain": 1,
                     "adapt_delta": STAN_ADAPT_DELTA, "max_treedepth": STAN_MAX_TREEDEPTH,
                     "metric": STAN_METRIC, "init_radius": STAN_INIT_RADIUS,
                     "sig_figs": STAN_SIG_FIGS, "save_warmup": False, "refresh": 100,
                     "keep_raw_draws": KEEP_STAN_DRAWS, "cmdstan_path": str(cmdstan_dir),
                     "model_sha256": hashlib.sha256(STAN_CODE.encode("utf-8")).hexdigest()},
            "software": {"python": platform.python_version(), "numpy": np.__version__,
                         "scipy": scipy.__version__, "pandas": pd.__version__,
                         "cmdstanpy": cmdstanpy.__version__,
                         "cmdstan": list(stan_version) if stan_version is not None else None},
            "source_notebooks_at_run": source_notebook_hashes(),
            "performance_metrics_computed": False,
            "seed_scheme": "SeedSequence([2026,N,m,rep]).spawn(5), in data/bootstrap/E3/E4/E5 order",
            "checkpoint_reps": CHECKPOINT_REPS, "completed_datasets": 0,
            "generated_datasets": 0, "result_rows": 0,
        }
    return config


IMPLEMENTATION = "process_pool_v1"
_WORKER_MODEL = None
_WORKER_OUTPUT = None
_BLAS_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
_CONTRACT_KEYS = (
    "version", "run_mode", "seed", "K", "p_true", "M_true", "q_true",
    "N_grid", "ncal_grid", "calibration_total_multiplier", "calibration_totals",
    "calibration_design", "target_calibration_overlap", "calibration_p_likelihood_included",
    "n_reps", "confidence_level", "intervals", "methods", "old_method_labels",
    "bootstrap_draws", "e3_component_draws", "bootstrap_model",
    "bootstrap_missing_draw_policy", "constraint", "solver_tolerance",
    "raw_rank_tolerance", "priors", "anchor", "seed_scheme", "software",
)
_STAN_CONTRACT_KEYS = (
    "sampler", "chains", "iter_warmup", "iter_sampling", "thin", "parallel_chains",
    "threads_per_chain", "adapt_delta", "max_treedepth", "metric", "init_radius",
    "sig_figs", "save_warmup", "model_sha256",
)


def set_config(parameters):
    """Install the notebook's explicit, allowlisted configuration in this process."""
    missing = set(CONFIG_KEYS) - set(parameters)
    unknown = set(parameters) - set(CONFIG_KEYS)
    if missing or unknown:
        raise ValueError("Configuration mismatch: missing={}, unknown={}".format(missing, unknown))
    globals().update({key: parameters[key] for key in CONFIG_KEYS})
    globals()["PROJECT_ROOT"] = Path(parameters["PROJECT_ROOT"]).resolve()
    if STAN_CHAINS != 1 or STAN_THIN != 1:
        raise ValueError("Preserve chains=1 and thin=1; WORKERS controls replicate concurrency.")
    if CHECKPOINT_REPS < 1:
        raise ValueError("CHECKPOINT_REPS must be positive.")


def _scientific_code_hash():
    names = (generate_counts, calibration_matrix, clopper_pearson,
             simplex_least_squares_single, constrained_correction, raw_corrected_count,
             draw_interval, estimate_e0_e3, fit_stan_method, replicate_seeds)
    return hashlib.sha256("\n".join(inspect.getsource(fn) for fn in names).encode("utf-8")).hexdigest()


def replicate_seeds(N, m, rep):
    """Exactly the serial notebook's streams; independent of completion order."""
    streams = np.random.SeedSequence([SEED, N, m, rep]).spawn(5)
    return {name: int(stream.generate_state(1, dtype=np.uint32)[0]) or 1
            for name, stream in zip(("data", "bootstrap", "E3", "E4", "E5"), streams)}


def sample_id_for(N, m, rep):
    return "N{}_m{}_r{:04d}".format(N, m, rep)


def pending_tasks(completed):
    for setting_index, (N, ncal) in enumerate(product(N_GRID, NCAL_GRID)):
        m = CALIBRATION_TOTAL_MULTIPLIER * ncal
        for rep in range(N_REPS):
            if sample_id_for(N, m, rep) not in completed:
                yield setting_index, N, ncal, rep


def initialize_worker(parameters, executable, output_dir):
    global _WORKER_MODEL, _WORKER_OUTPUT
    set_config(parameters)
    # Let the parent handle a notebook interrupt and drain the bounded work queue.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    configure_cmdstan()
    _WORKER_MODEL = CmdStanModel(exe_file=executable)
    _WORKER_OUTPUT = Path(output_dir)


def run_replicate(task):
    """One worker returns all six methods; only the parent writes checkpoints."""
    setting_index, N, ncal, rep = task
    m = CALIBRATION_TOTAL_MULTIPLIER * ncal
    sample_id = sample_id_for(N, m, rep)
    seeds = replicate_seeds(N, m, rep)
    phase = "data"
    try:
        V, C = generate_counts(N, m, np.random.default_rng(seeds["data"]))
        if int(V.sum()) != N or int(C.sum()) != m:
            raise RuntimeError("Invalid simulated count totals.")
        count = count_record(sample_id, setting_index, N, ncal, rep, V, C, seeds)
        phase = "E0-E3"
        results = estimate_e0_e3(V, C, np.random.default_rng(seeds["bootstrap"]),
                                  np.random.default_rng(seeds["E3"]))
        rows = []
        for method, result in results.items():
            rows.extend(result_records(sample_id, N, ncal, rep, V, C, method, result))
        for method in ("E4", "E5"):
            phase = method
            result = fit_stan_method(_WORKER_MODEL, method, V, C, seeds[method],
                                     _WORKER_OUTPUT, sample_id)
            rows.extend(result_records(sample_id, N, ncal, rep, V, C, method, result))
        return count, rows
    except Exception as exc:
        raise RuntimeError("{} failed during {}: {}".format(sample_id, phase, exc)) from exc


@contextmanager
def single_threaded_worker_libraries():
    """Spawned processes import BLAS with one thread; restore parent environment."""
    previous = {key: os.environ.get(key) for key in _BLAS_ENV}
    try:
        os.environ.update({key: "1" for key in _BLAS_ENV})
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_compatible(source, expected):
    differences = [key for key in _CONTRACT_KEYS if source.get(key) != expected.get(key)]
    differences += ["stan." + key for key in _STAN_CONTRACT_KEYS
                    if source.get("stan", {}).get(key) != expected.get("stan", {}).get(key)]
    if ("scientific_code_sha256" in source
            and source["scientific_code_sha256"] != _scientific_code_hash()):
        differences.append("scientific_code_sha256")
    if differences:
        raise ValueError("Resume configuration differs: " + ", ".join(differences))


def _integer_columns(frame, columns):
    values = frame[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise ValueError("Checkpoint has non-integer values in " + ", ".join(columns))
    return values.astype(np.int64)


def validate_saved_rows(counts, results):
    """Select structurally complete replicates, never by diagnostics or estimates."""
    if counts.empty and results.empty:
        return counts, results, []
    count_columns = (["sample_id", "scenario", "setting_index", "N", "ncal", "m_calibration", "rep"]
                     + ["seed_" + name for name in ("data", "bootstrap", "E3", "E4", "E5")]
                     + ["V_{}".format(i) for i in range(1, K + 1)]
                     + ["n_{}".format(i) for i in range(1, K + 1)]
                     + ["C_{}_{}".format(i, j) for i in range(1, K + 1) for j in range(1, K + 1)])
    result_columns = ["sample_id", "scenario", "N", "ncal", "m_calibration", "rep", "method", "class",
                      "p_true", "q_true", "qhat", "n_class", "estimate", "ci_low", "ci_high",
                      "interval_target", "interval_method", "status", "draws_requested", "draws_usable",
                      "raw_corrected_count", "stan_seed"]
    for frame, required in ((counts, count_columns), (results, result_columns)):
        missing = set(required) - set(frame.columns)
        if missing:
            raise ValueError("Checkpoint is missing columns: " + ", ".join(sorted(missing)))
    if counts["sample_id"].duplicated().any():
        raise ValueError("Duplicate dataset counts in checkpoints.")
    if results.duplicated(["sample_id", "method", "class"]).any():
        raise ValueError("Duplicate dataset/method/class rows in checkpoints.")
    if not set(results["sample_id"]).issubset(set(counts["sample_id"])):
        raise ValueError("Results have no matching saved counts.")
    if not set(results["method"]).issubset(METHOD_LABELS):
        raise ValueError("Unknown estimator label in checkpoints.")
    classes = _integer_columns(results, ["class"]).ravel()
    if not np.isin(classes, np.arange(1, K + 1)).all():
        raise ValueError("Invalid class index in checkpoints.")
    if not (counts["scenario"].eq(SCENARIO).all() and results["scenario"].eq(SCENARIO).all()):
        raise ValueError("Checkpoint scenario differs from current configuration.")
    integers = [name for name in count_columns if name not in ("sample_id", "scenario")]
    _integer_columns(counts, integers)
    row_lookup = counts.set_index("sample_id")
    settings = list(product(N_GRID, NCAL_GRID))
    for row in counts.to_dict("records"):
        N, ncal, m, rep = (int(row[key]) for key in ("N", "ncal", "m_calibration", "rep"))
        index = int(row["setting_index"])
        if (not 0 <= index < len(settings) or settings[index] != (N, ncal)
                or m != CALIBRATION_TOTAL_MULTIPLIER * ncal or not 0 <= rep < N_REPS
                or row["sample_id"] != sample_id_for(N, m, rep)):
            raise ValueError("Checkpoint dataset ID or design cell is inconsistent.")
        V = np.array([row["V_{}".format(i)] for i in range(1, K + 1)], dtype=int)
        C = np.array([[row["C_{}_{}".format(i, j)] for j in range(1, K + 1)]
                      for i in range(1, K + 1)], dtype=int)
        n = np.array([row["n_{}".format(i)] for i in range(1, K + 1)], dtype=int)
        if np.any(V < 0) or np.any(C < 0) or V.sum() != N or C.sum() != m or not np.array_equal(C.sum(1), n):
            raise ValueError("Invalid calibration or target counts for " + row["sample_id"])
        for name, seed in replicate_seeds(N, m, rep).items():
            if int(row["seed_" + name]) != seed:
                raise ValueError("Saved random seed mismatch for " + row["sample_id"])
    attached = results.join(row_lookup, on="sample_id", rsuffix="_saved")
    for key in ("N", "ncal", "m_calibration", "rep"):
        if not attached[key].eq(attached[key + "_saved"]).all():
            raise ValueError("Results and counts disagree on " + key)
    class_indices = classes - 1
    row_indices = np.arange(len(results))
    V_matrix = attached[["V_{}".format(i) for i in range(1, K + 1)]].to_numpy()
    n_matrix = attached[["n_{}".format(i) for i in range(1, K + 1)]].to_numpy()
    for actual, expected_values in (
        (results["p_true"], P_TRUE[class_indices]),
        (results["q_true"], Q_TRUE[class_indices]),
        (results["qhat"], V_matrix[row_indices, class_indices] / attached["N"]),
        (results["n_class"], n_matrix[row_indices, class_indices]),
    ):
        if not np.allclose(np.asarray(actual, dtype=float), expected_values, atol=1e-12, rtol=0):
            raise ValueError("Saved results disagree with their data or truth.")
    budgets = {"E0": 0, "E1": BOOTSTRAP_DRAWS, "E2": BOOTSTRAP_DRAWS,
               "E3": E3_COMPONENT_DRAWS, "E4": STAN_SAMPLING, "E5": STAN_SAMPLING}
    requested = results["method"].map(budgets).to_numpy()
    draw_counts = _integer_columns(results, ["draws_requested", "draws_usable"])
    if (not np.array_equal(draw_counts[:, 0], requested)
            or np.any(draw_counts[:, 1] < 0) or np.any(draw_counts[:, 1] > requested)):
        raise ValueError("Saved sampling budgets do not match this run.")
    targets = np.where(results["method"].eq("E0"), "q", "p")
    if not np.array_equal(results["interval_target"].to_numpy(), targets):
        raise ValueError("Saved interval targets differ.")
    for method in ("E4", "E5"):
        block = attached.loc[attached["method"].eq(method)]
        seeds = pd.to_numeric(block["stan_seed"], errors="raise").to_numpy()
        if not np.array_equal(seeds, block["seed_" + method].to_numpy()):
            raise ValueError("Saved Stan seeds differ for " + method)
    sizes = results.groupby("sample_id").size()
    complete = set(sizes.index[sizes.eq(len(METHOD_LABELS) * K)])
    incomplete = sorted(set(counts["sample_id"]) - complete)
    return (counts.loc[counts["sample_id"].isin(complete)].copy(),
            results.loc[results["sample_id"].isin(complete)].copy(), incomplete)


def load_resume(source_dir, expected):
    """Read committed checkpoint pairs, validate, and leave the source untouched."""
    source_dir = Path(source_dir).resolve()
    config_path = source_dir / "run_config.json"
    config_bytes = config_path.read_bytes()
    source = json.loads(config_bytes)
    if source.get("status") == "running":
        raise ValueError("Resume source is still marked running. Interrupt its notebook and wait for it to save first.")
    if source.get("status") not in ("complete", "interrupted", "failed"):
        raise ValueError("Resume source is not a completed/interrupted/failed run.")
    validate_compatible(source, expected)
    folder = source_dir / "checkpoints"
    pairs = []
    manifests = sorted(folder.glob("chunk_*.json"))
    if source.get("checkpoint_schema") == 1:
        for manifest_path in manifests:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            pair = []
            for key in ("counts", "results"):
                name = manifest[key]["file"]
                if Path(name).name != name:
                    raise ValueError("Checkpoint manifest must contain plain filenames.")
                path = folder / name
                if _sha256(path) != manifest[key]["sha256"]:
                    raise ValueError("Checkpoint checksum mismatch: " + str(path))
                pair.append(path)
            pairs.append(pair)
    else:
        # Legacy serial checkpoints have no commit manifest. Orphan files are not reused.
        for counts_path in sorted(folder.glob("counts_*.csv")):
            results_path = folder / counts_path.name.replace("counts_", "results_", 1)
            if results_path.is_file():
                pairs.append((counts_path, results_path))
    paths = [path for pair in pairs for path in pair]
    before = {str(path): (path.stat().st_size, path.stat().st_mtime_ns) for path in paths}
    if pairs:
        counts = pd.concat([pd.read_csv(pair[0], float_precision="round_trip") for pair in pairs], ignore_index=True)
        results = pd.concat([pd.read_csv(pair[1], float_precision="round_trip") for pair in pairs], ignore_index=True)
        counts, results, incomplete = validate_saved_rows(counts, results)
    else:
        counts, results, incomplete = pd.DataFrame(), pd.DataFrame(), []
    after = {str(path): (path.stat().st_size, path.stat().st_mtime_ns) for path in paths}
    if before != after or config_path.read_bytes() != config_bytes:
        raise RuntimeError("Resume source changed while reading; no results were reused.")
    return counts, results, {"source_dir": str(source_dir), "source_run_id": source["run_id"],
                             "reused_datasets": len(counts), "incomplete_datasets_to_rerun": incomplete,
                             "source_config_sha256": hashlib.sha256(config_bytes).hexdigest()}


class CheckpointWriter:
    """Only the parent writes; a manifest commits each counts/results pair."""

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.folder = self.output_dir / "checkpoints"
        self.folder.mkdir(exist_ok=True)
        self.count_buffer, self.result_buffer = [], []
        self.completed = set()
        self.chunk = 0
        self.count_paths, self.result_paths = [], []

    def seed_from_resume(self, counts, results):
        if not counts.empty:
            self.count_buffer.extend(counts.to_dict("records"))
            self.result_buffer.extend(results.to_dict("records"))
            self.completed.update(counts["sample_id"])
            self.flush()

    def add(self, payload):
        count, rows = payload
        sample_id = count["sample_id"]
        expected = {(method, i) for method in METHOD_LABELS for i in range(1, K + 1)}
        if (sample_id in self.completed or len(rows) != len(expected)
                or {(row["method"], row["class"]) for row in rows} != expected
                or any(row["sample_id"] != sample_id for row in rows)):
            raise ValueError("Incomplete or duplicate worker result: " + sample_id)
        self.count_buffer.append(count)
        self.result_buffer.extend(rows)
        self.completed.add(sample_id)
        if len(self.count_buffer) >= CHECKPOINT_REPS:
            self.flush()

    def flush(self):
        if not self.count_buffer:
            return
        self.chunk += 1
        counts_path = self.folder / "counts_{:06d}.csv".format(self.chunk)
        results_path = self.folder / "results_{:06d}.csv".format(self.chunk)
        atomic_csv(pd.DataFrame(self.count_buffer), counts_path)
        atomic_csv(pd.DataFrame(self.result_buffer), results_path)
        atomic_json({"datasets": len(self.count_buffer), "rows": len(self.result_buffer),
                     "counts": {"file": counts_path.name, "sha256": _sha256(counts_path)},
                     "results": {"file": results_path.name, "sha256": _sha256(results_path)}},
                    self.folder / "chunk_{:06d}.json".format(self.chunk))
        self.count_paths.append(counts_path)
        self.result_paths.append(results_path)
        self.count_buffer.clear()
        self.result_buffer.clear()

    def consolidate(self):
        self.flush()
        for paths, name, sort_keys in (
            (self.count_paths, "simulated_counts.csv", ["setting_index", "rep"]),
            (self.result_paths, "replicate_results.csv", ["N", "ncal", "rep", "method", "class"]),
        ):
            if paths:
                frame = pd.concat([pd.read_csv(path, float_precision="round_trip") for path in paths], ignore_index=True)
                frame = frame.sort_values(sort_keys, kind="mergesort").reset_index(drop=True)
                atomic_csv(frame, self.output_dir / name)


def execute_bounded(pool, worker, tasks, consume, max_in_flight):
    """Bound memory/interrupt latency; drain completed work on failure or interrupt."""
    tasks = iter(tasks)
    futures = set()
    failure = None

    def submit_one():
        task = next(tasks, None)
        if task is not None:
            futures.add(pool.submit(worker, task))
            return True
        return False

    try:
        for _ in range(max_in_flight):
            if not submit_one():
                break
        while futures:
            done, _ = wait(futures, timeout=0.5, return_when=FIRST_COMPLETED)
            for future in done:
                futures.remove(future)
                consume(future.result())
                submit_one()
    except BaseException as exc:
        failure = exc
    finally:
        for future in futures:
            future.cancel()
        # Python 3.8 has no shutdown(cancel_futures=...).
        pool.shutdown(wait=True)
        for future in futures:
            if not future.cancelled():
                try:
                    consume(future.result())
                except BaseException as exc:
                    if failure is None:
                        failure = exc
    if failure is not None:
        raise failure


def _results_base():
    base = PROJECT_ROOT / "results"
    if QUICK_MODE:
        base /= "quick"
    return base / VERSION


def resolve_resume_source(resume_from):
    if resume_from is None:
        return None
    if str(resume_from) == "latest":
        candidates = sorted(path.parent for path in _results_base().glob("*/run_config.json"))
        return candidates[-1] if candidates else None
    path = Path(resume_from)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def preview_resume(parameters, resume_from="latest"):
    """Read-only plan; no model compilation, datasets, fits, or output directories."""
    set_config(parameters)
    cmdstan_dir, stan_version = configure_cmdstan()
    expected = build_run_config(cmdstan_dir, stan_version)
    source = resolve_resume_source(resume_from)
    if source is None:
        info = {"source_dir": None, "reused_datasets": 0, "incomplete_datasets_to_rerun": []}
    else:
        _, _, info = load_resume(source, expected)
    info["remaining_datasets"] = expected["expected_datasets"] - info["reused_datasets"]
    return info


def run_simulation(parameters, workers=4, resume_from="latest"):
    """Resume a verified snapshot in a new directory, then dispatch independent fits."""
    if not isinstance(workers, int) or isinstance(workers, bool) or not 1 <= workers <= 61:
        raise ValueError("WORKERS must be an integer from 1 to 61.")
    set_config(parameters)
    cmdstan_dir, stan_version = configure_cmdstan()
    config = build_run_config(cmdstan_dir, stan_version)
    source = resolve_resume_source(resume_from)
    resume_info = {"source_dir": None, "reused_datasets": 0, "incomplete_datasets_to_rerun": []}
    counts, results = pd.DataFrame(), pd.DataFrame()
    if source is not None:
        counts, results, resume_info = load_resume(source, config)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_dir = _results_base() / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "stan_work").mkdir()
    config.update({"run_id": run_id, "implementation": IMPLEMENTATION, "checkpoint_schema": 1,
                   "workers": workers, "max_in_flight": 2 * workers,
                   "worker_start_method": "spawn", "blas_threads_per_worker": 1,
                   "scientific_code_sha256": _scientific_code_hash(), "resume": resume_info,
                   "module_sha256": _sha256(__file__), "status": "configured"})
    atomic_json(config, output_dir / "run_config.json")
    writer = CheckpointWriter(output_dir)
    started = time.monotonic()
    initial_count = 0

    def save_progress():
        done = len(writer.completed)
        config.update({"completed_datasets": done, "generated_datasets": done,
                       "result_rows": done * len(METHOD_LABELS) * K,
                       "elapsed_seconds": time.monotonic() - started})
        atomic_json(config, output_dir / "run_config.json")

    def consume(payload):
        writer.add(payload)
        new_count = len(writer.completed) - initial_count
        if new_count and new_count % CHECKPOINT_REPS == 0:
            writer.flush()
            save_progress()
            elapsed = time.monotonic() - started
            remaining = config["expected_datasets"] - len(writer.completed)
            eta_hours = elapsed / new_count * remaining / 3600.0
            print("{}/{} saved ({} reused); elapsed {:.1f} min; ETA {:.2f} h".format(
                len(writer.completed), config["expected_datasets"], initial_count, elapsed / 60.0, eta_hours), flush=True)

    try:
        writer.seed_from_resume(counts, results)
        initial_count = len(writer.completed)
        del counts, results
        config["status"] = "running"
        save_progress()
        print("Workers: {}; reused: {}; remaining: {}; output: {}".format(
            workers, initial_count, config["expected_datasets"] - initial_count, output_dir), flush=True)
        (output_dir / "k5_random_calibration.stan").write_text(STAN_CODE, encoding="utf-8")
        if initial_count < config["expected_datasets"]:
            model = compile_model(output_dir, cmdstan_dir, stan_version)
            with single_threaded_worker_libraries():
                pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                           initializer=initialize_worker,
                                           initargs=(parameters, model.exe_file, str(output_dir)))
                execute_bounded(pool, run_replicate, pending_tasks(writer.completed), consume, 2 * workers)
        if len(writer.completed) != config["expected_datasets"]:
            raise RuntimeError("Not all expected datasets were completed.")
        config["status"] = "complete"
    except BaseException as exc:
        config["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        config["exception"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
        raise
    finally:
        try:
            writer.consolidate()
        except BaseException as exc:
            config["status"] = "failed"
            config["save_exception"] = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            save_progress()
            print("Run status: {}; files: {}".format(config["status"], output_dir), flush=True)
    return output_dir
