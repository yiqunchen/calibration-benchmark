"""Guarded Bayesian feasibility pilot; no production simulation entry point."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import logging
import multiprocessing as mp
import os
import platform
import time

import binary_core as core
import arviz as az
import cmdstanpy
import numpy as np
import pandas as pd
import scipy

HERE = Path(__file__).resolve().parent
def configure_cmdstan():
    """Honor CMDSTAN or CmdStanPy's installed toolchain; no machine-specific paths."""
    if os.environ.get('CMDSTAN'):
        cmdstanpy.set_cmdstan_path(os.environ['CMDSTAN'])
    else:
        cmdstanpy.cmdstan_path()  # A helpful error if CmdStan is not installed.


def stan_source():
    build = HERE/'build'
    build.mkdir(exist_ok=True)
    path = build/'random_calibration.stan'
    if not path.exists() or path.read_text() != core.original.STAN_CODE:
        path.write_text(core.original.STAN_CODE)
    # Some macOS command-line-tool installations need their SDK C++ headers.
    sdk = Path('/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk')
    if platform.system() == 'Darwin' and sdk.exists():
        os.environ.setdefault('SDKROOT', str(sdk))
        headers = sdk/'usr/include/c++/v1'
        if headers.is_dir(): os.environ.setdefault('CPLUS_INCLUDE_PATH', str(headers))
    return path

SAMPLING = dict(chains=4, warmup=1000, draws=3000, adapt_delta=.9)


def clean(value):
    if isinstance(value, dict): return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def write_json(value, path):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(clean(value), indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def one_dataset(task, exe, output, sampling):
    scenario, condition, N, n, m, rep = task
    configure_cmdstan()
    logging.getLogger('cmdstanpy').setLevel(logging.WARNING)
    core.configure(scenario)
    sample_id = f'{scenario}_N{N}_m{m}_r{rep:04d}'
    started = time.monotonic()
    seeds = core.original.replicate_seeds(N, m, rep)
    V, C = core.original.generate_counts(N, m, np.random.default_rng(seeds['data']))
    assert V.sum() == N and C.sum() == m
    estimates = core.non_bayesian(V, C, seeds)
    non_bayes_seconds = time.monotonic()-started
    model = cmdstanpy.CmdStanModel(exe_file=exe)
    diagnostics = []
    for method in ['E4', 'E5']:
        try:
            result, diag = core.sample_bayes(model, method, V, C, seeds[method],
                                             Path(output)/'stan_draws'/sample_id/method, sampling)
        except Exception as error:
            result = dict(estimate=[np.nan]*2, ci_low=[np.nan]*2, ci_high=[np.nan]*2,
                          status='fit_failed', interval_target='p', interval_method='Stan posterior equal-tailed',
                          draws_requested=sampling['chains']*sampling['draws'], draws_usable=0)
            diag = dict(status='fit_failed', error=f'{type(error).__name__}: {error}')
        estimates[method] = result
        diagnostics.append(dict(sample_id=sample_id, scenario=scenario, condition=condition,
                                N=N, n_writeup=n, m_calibration=m, rep=rep, method=method, **diag))
    common = dict(sample_id=sample_id, scenario=scenario, condition=condition,
                  N=N, n_writeup=n, m_calibration=m, rep=rep)
    count = dict(**common, seeds=seeds, V=V.tolist(), C=C.tolist(), n_class=C.sum(1).tolist(),
                 non_bayes_seconds=non_bayes_seconds, elapsed_seconds=time.monotonic()-started)
    rows = []
    for method in core.METHODS:
        result = estimates[method]
        for j in range(2):
            rows.append(dict(**common, method=method, class_id=j+1, class_label=j,
                             p_true=core.original.P_TRUE[j], q_true=core.original.Q_TRUE[j],
                             estimate=result['estimate'][j], ci_low=result['ci_low'][j], ci_high=result['ci_high'][j],
                             status=result['status'], interval_target=result['interval_target'],
                             interval_method=result['interval_method'], draws_requested=result['draws_requested'],
                             draws_usable=result['draws_usable']))
    return dict(count=count, results=rows, diagnostics=diagnostics)


def consolidate(output):
    payloads = [json.loads(p.read_text()) for p in sorted((output/'checkpoints').glob('*.json'))]
    if not payloads: return
    pd.DataFrame([p['count'] for p in payloads]).to_csv(output/'simulated_counts.csv', index=False)
    for key, name in [('results', 'replicate_results.csv'), ('diagnostics', 'stan_diagnostics.csv')]:
        pd.DataFrame([row for p in payloads for row in p[key]]).to_csv(output/name, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-pilot', action='store_true')
    parser.add_argument('--reps', type=int, default=2)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output', type=Path, default=HERE/'pilot-results/initial')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.reps <= 10: parser.error('Pilot replications must be between 1 and 10.')
    if not 1 <= args.workers <= 2: parser.error('Use 1–2 workers; each launches four Stan chains.')
    config = dict(scenarios=core.SCENARIOS, settings=core.SETTINGS, replications=args.reps,
                  methods=core.METHODS, sampling=SAMPLING, bootstrap_draws=1500,
                  component_draws=4000, seed=2026, calibration='independent same-population random sample',
                  budget_definition='n_writeup is the original K=5 index; m=5*n_writeup, even for K=2',
                  fast_binary_correction=True, workers=args.workers,
                  source_sha256={str(p.relative_to(HERE.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in [Path(__file__), HERE/'binary_core.py', HERE.parent/'multiclass-added-estimators/run_experiment.py',
                                HERE.parent/'scripts/prevalence_k5_parallel.py']},
                  software=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                pandas=pd.__version__, cmdstanpy=cmdstanpy.__version__, arviz=az.__version__))
    if not args.execute_pilot:
        print(json.dumps(config, indent=2)); print('Configuration only. Add --execute-pilot to run.'); return
    configure_cmdstan()
    config['software']['cmdstan'] = list(cmdstanpy.cmdstan_version())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()) and not args.resume: parser.error('Output exists; choose a fresh directory or --resume.')
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if args.resume:
        old = json.loads((output/'run_config.json').read_text())
        assert old['fingerprint'] == fingerprint, 'Resume design/code/environment mismatch'
    (output/'checkpoints').mkdir(exist_ok=True)
    config.update(fingerprint=fingerprint, status='compiling', started_utc=datetime.now(timezone.utc).isoformat())
    write_json(config, output/'run_config.json')
    stan = stan_source()
    (output/'random_calibration.stan').write_text(core.original.STAN_CODE)
    started = time.monotonic()
    model = cmdstanpy.CmdStanModel(stan_file=str(stan))
    config['compile_seconds'] = time.monotonic()-started
    config['status'] = 'running'
    write_json(config, output/'run_config.json')
    tasks = [(s, c, N, n, m, r) for s in core.SCENARIOS for c, N, n, m in core.SETTINGS for r in range(args.reps)]
    completed = {p.stem for p in (output/'checkpoints').glob('*.json')}
    pending = [t for t in tasks if f'{t[0]}_N{t[2]}_m{t[4]}_r{t[5]:04d}' not in completed]
    config['reused_datasets'] = len(completed)
    started = time.monotonic()
    def consume(payload):
        sample_id = payload['count']['sample_id']
        write_json(payload, output/'checkpoints'/f'{sample_id}.json')
        completed.add(sample_id)
        config.update(completed_datasets=len(completed), elapsed_seconds=time.monotonic()-started)
        write_json(config, output/'run_config.json')
        states = ', '.join(d['method']+':'+d['status'] for d in payload['diagnostics'])
        print(f'{len(completed)}/{len(tasks)} {sample_id} {states}; elapsed {config["elapsed_seconds"]:.1f}s', flush=True)
    try:
        if pending:
            # Check the complete sampling/diagnostic interface before dispatching the grid.
            first = one_dataset(pending.pop(0), model.exe_file, str(output), SAMPLING)
            consume(first)
            if any(d['status'] == 'fit_failed' for d in first['diagnostics']):
                raise RuntimeError('Pilot preflight failed: '+str(first['diagnostics']))
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
            futures = [pool.submit(one_dataset, task, model.exe_file, str(output), SAMPLING) for task in pending]
            for future in as_completed(futures):
                consume(future.result())
        config['status'] = 'complete'
    except BaseException:
        config['status'] = 'interrupted_or_failed'; raise
    finally:
        consolidate(output)
        diagnostics_file = output/'stan_diagnostics.csv'
        if diagnostics_file.exists():
            diagnostics = pd.read_csv(diagnostics_file)
            config['bayesian_fits_failed'] = int(diagnostics.status.eq('fit_failed').sum())
            config['bayesian_fits_flagged'] = int(diagnostics.status.eq('flagged').sum())
            if config['status'] == 'complete' and config['bayesian_fits_failed']:
                config['status'] = 'complete_with_fit_failures'
        config.update(completed_datasets=len(completed), elapsed_seconds=time.monotonic()-started)
        write_json(config, output/'run_config.json')
    print('Pilot complete:', output)


if __name__ == '__main__': main()
