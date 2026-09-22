"""K=2 adapter: existing estimators/Stan likelihood, with binary correction fast path."""
from pathlib import Path
import os
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

HERE = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(HERE/'.mplconfig'))
sys.path.insert(0, str(HERE.parent/'multiclass-added-estimators'))
import run_experiment as added
import numpy as np

original = added.original
GENERIC_CORRECTION = original.constrained_correction
METHODS = ['E0', 'E1', 'E2', 'E3', 'E4', 'E5', 'MLE', 'PPI', 'Labels']
SCENARIOS = {
    'R1': dict(label='balanced/good', pi=.50, accuracy=.85),
    'R2': dict(label='skewed/good', pi=.20, accuracy=.85),
    'R3': dict(label='strongly skewed/good', pi=.10, accuracy=.85),
    'R4': dict(label='skewed/moderate', pi=.20, accuracy=.65),
}
# n_writeup remains the K=5 budget index; it is not a binary per-class count.
SETTINGS = [('Sufficient', 5000, 200, 1000), ('Cal.-limited', 5000, 100, 500),
            ('Target-limited', 500, 200, 1000), ('Limited', 500, 100, 500)]


def binary_correction(q, M):
    """Exact binary least-squares solution for regular stochastic inputs.

    Clipping the scalar inverse is the K=2 simplex least-squares optimum.
    Near-singular/non-stochastic inputs use the unchanged generic solver, which
    also preserves its tie-breaking when the minimizer is nonunique.
    """
    q, M = np.asarray(q, float), np.asarray(M, float)
    shape = np.broadcast_shapes(q.shape[:-1], M.shape[:-2])
    qb = np.broadcast_to(q, shape+(2,)).reshape(-1, 2)
    mb = np.broadcast_to(M, shape+(2, 2)).reshape(-1, 2, 2)
    answer = np.full_like(qb, np.nan)
    finite = np.isfinite(qb).all(1)&np.isfinite(mb).all((1, 2))
    gap = mb[:, 1, 1]-mb[:, 0, 1]
    regular = (finite & (np.abs(gap) > 1e-8)
               & (np.abs(qb.sum(1)-1) < 1e-14)
               & (np.abs(mb.sum(2)-1) < 1e-14).all(1)
               & (qb >= 0).all(1) & (mb >= 0).all((1, 2)))
    pos = np.clip((qb[regular, 1]-mb[regular, 0, 1])/gap[regular], 0, 1)
    answer[regular] = np.column_stack([1-pos, pos])
    other = finite & ~regular
    if other.any():
        answer[other] = GENERIC_CORRECTION(qb[other], mb[other])
    return answer.reshape(shape+(2,))


def configure(scenario, fast=True):
    spec = SCENARIOS[scenario]
    a, pi = spec['accuracy'], spec['pi']
    original.K = 2
    original.P_TRUE = np.array([1-pi, pi])
    original.M_TRUE = np.array([[a, 1-a], [1-a, a]])
    original.Q_TRUE = original.M_TRUE.T @ original.P_TRUE
    original.SEED = 2026
    original.ALPHA = .05
    original.INTERVAL_PROBS = (.025, .975)
    original.BOOTSTRAP_DRAWS = 1500
    original.E3_COMPONENT_DRAWS = 4000
    original.ALPHA_COMPONENT = np.ones(2)
    original.ETA_SHRINK = np.array([[19., 1.], [1., 19.]])
    original.SOLVER_TOL = 1e-10
    original.RAW_RANK_TOL = 1e-12
    original.constrained_correction = binary_correction if fast else GENERIC_CORRECTION


def non_bayesian(V, C, seeds):
    estimates = original.estimate_e0_e3(V, C, np.random.default_rng(seeds['bootstrap']),
                                       np.random.default_rng(seeds['E3']))
    estimates['MLE'] = added.wald_result(added.mle_estimate(V, C))
    estimates['PPI'] = added.wald_result(added.ppi_estimate(V, C))
    low, high = original.clopper_pearson(C.sum(1), int(C.sum()))
    estimates['Labels'] = dict(estimate=C.sum(1)/C.sum(), ci_low=low, ci_high=high,
                              status='ok', interval_target='p', interval_method='Clopper-Pearson',
                              draws_requested=0, draws_usable=0)
    return estimates


def sample_bayes(model, method, V, C, seed, directory, sampling):
    """Same Stan source and priors as multiclass; save four-chain diagnostics."""
    directory.mkdir(parents=True, exist_ok=False)
    eta = np.ones((2, 2)) if method == 'E4' else original.ETA_SHRINK
    data = dict(K=2, V=V.tolist(), C=C.tolist(), alpha_p=[1., 1.], eta_M=eta.tolist())
    started = time.monotonic()
    chains = sampling['chains']
    fit = model.sample(data=data, chains=chains, parallel_chains=chains,
                       threads_per_chain=1, chain_ids=list(range(1, chains+1)),
                       seed=int(seed), iter_warmup=sampling['warmup'],
                       iter_sampling=sampling['draws'], thin=1,
                       adapt_delta=sampling['adapt_delta'], max_treedepth=10,
                       metric='diag_e', inits=2., save_warmup=False, sig_figs=18,
                       show_progress=False, show_console=False, refresh=100,
                       output_dir=str(directory))
    elapsed_sampling = time.monotonic()-started
    draws = fit.stan_variable('p')
    if (draws.shape != (chains*sampling['draws'], 2) or not np.isfinite(draws).all()
            or (draws < 0).any() or not np.allclose(draws.sum(1), 1, atol=1e-8, rtol=0)):
        raise RuntimeError('Invalid posterior prevalence draws')
    # CmdStan 2.35 stansummary exposes legacy N_Eff; use ArviZ for rank-normalized
    # R-hat and bulk/tail ESS. Complementary simplex coordinates are redundant.
    import arviz as az
    cube = fit.draws()
    columns = list(fit.column_names)
    posterior = {name: cube[:, :, columns.index(column)].T for name, column in
                 [('pi', 'p[2]'), ('f', 'M[1,2]'), ('t', 'M[2,2]'), ('q', 'q[2]')]}
    summary = az.summary(posterior, kind='diagnostics', round_to='none')
    summary.to_csv(directory/'parameter_summary.csv')
    parameters = summary
    required = ['r_hat', 'ess_bulk', 'ess_tail']
    if not set(required).issubset(parameters.columns):
        raise RuntimeError(f'Missing diagnostic columns: {summary.columns.tolist()}')
    methods = fit.method_variables()
    energies = methods['energy__']
    bfmi = np.square(np.diff(energies, axis=0)).mean(0)/energies.var(0)
    max_rhat = float(parameters.r_hat.max())
    min_bulk, min_tail = float(parameters.ess_bulk.min()), float(parameters.ess_tail.min())
    divergences = int(methods['divergent__'].sum())
    treedepth = int((methods['treedepth__'] >= 10).sum())
    diag_finite = bool(np.isfinite(parameters[required]).all().all() and np.isfinite(bfmi).all())
    flags = []
    for flag, failed in [('nonfinite_diagnostics', not diag_finite), ('rhat', max_rhat >= 1.01),
                         ('bulk_ess', min_bulk < 400), ('tail_ess', min_tail < 400),
                         ('divergence', divergences > 0), ('treedepth', treedepth > 0),
                         ('bfmi', bfmi.min() < .3)]:
        if failed: flags.append(flag)
    low, high = np.quantile(draws, [.025, .975], axis=0)
    # This is a within-fit budget comparison, not an independent validation run.
    first = fit.draws()[:, 0, list(fit.column_names).index('p[2]')]
    one_low, one_high = np.quantile(first, [.025, .975])
    pooled_sd = float(draws[:, 1].std(ddof=1))
    diag = dict(status='flagged' if flags else 'pass', flags=flags,
                sampling_seconds=elapsed_sampling, total_seconds=time.monotonic()-started,
                max_rhat=max_rhat, min_bulk_ess=min_bulk, min_tail_ess=min_tail,
                divergences=divergences, max_treedepth_hits=treedepth,
                min_bfmi=float(bfmi.min()), chains=chains, draws_per_chain=sampling['draws'],
                pi_mcse_mean=float(summary.loc['pi', 'mcse_mean']),
                pi_posterior_sd=pooled_sd, first_chain_mean=float(first.mean()),
                first_chain_low=float(one_low), first_chain_high=float(one_high),
                first_chain_mean_difference=float(first.mean()-draws[:, 1].mean()),
                first_chain_endpoint_max_difference=float(max(abs(one_low-low[1]), abs(one_high-high[1]))),
                first_chain_mean_difference_sd=float(abs(first.mean()-draws[:, 1].mean())/pooled_sd),
                first_chain_endpoint_difference_sd=float(max(abs(one_low-low[1]), abs(one_high-high[1]))/pooled_sd),
                output_dir=str(directory))
    result = dict(estimate=draws.mean(0), ci_low=low, ci_high=high,
                  status='ok' if not flags else 'sampler_diagnostic_flag', interval_target='p',
                  interval_method='Stan posterior equal-tailed', draws_requested=len(draws), draws_usable=len(draws))
    return result, diag
