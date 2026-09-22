"""Durable, bounded full experiment; scientific calculations reuse the tested pilot."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import logging
import multiprocessing as mp
import os
import shutil
import sqlite3
import time
import traceback
import uuid

import run_pilot as pilot
import binary_core as core
import arviz
import cmdstanpy
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def digest(data): return hashlib.sha256(data).hexdigest()


def connect(output):
    db = sqlite3.connect(output/'checkpoints.sqlite')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=FULL')
    db.execute('CREATE TABLE IF NOT EXISTS datasets (sample_id TEXT PRIMARY KEY, payload TEXT NOT NULL, sha256 TEXT NOT NULL)')
    return db


def validate_checkpoint(payload):
    count = payload['count']; rows = payload['results']
    sid = count['sample_id']
    assert len(rows) == 18 and len(payload['diagnostics']) == 2
    assert {(r['method'],r['class_id']) for r in rows} == {(m,k) for m in core.METHODS for k in [1,2]}
    assert all(r['sample_id'] == sid for r in rows+payload['diagnostics'])
    V, C = np.asarray(count['V']), np.asarray(count['C'])
    assert V.shape == (2,) and C.shape == (2,2)
    assert V.sum() == count['N'] and C.sum() == count['m_calibration']
    assert (V >= 0).all() and (C >= 0).all()
    assert count['m_calibration'] == 5*count['n_writeup']


def work(task, exe, output):
    sid = f'{task[0]}_N{task[2]}_m{task[4]}_r{task[5]:04d}'
    attempt = Path(output)/'attempts'/sid/uuid.uuid4().hex
    payload = pilot.one_dataset(task, exe, str(attempt), pilot.SAMPLING)
    payload['attempt_dir'] = str(attempt)
    for diag in payload['diagnostics']:
        method_dir = attempt/'stan_draws'/sid/diag['method']
        summary = method_dir/'parameter_summary.csv'
        if summary.exists():
            diag['parameter_diagnostics'] = pd.read_csv(summary,index_col=0).reset_index().rename(columns={'index':'parameter'}).to_dict('records')
        diag['raw_draws_retained'] = payload['count']['rep'] in [0,1999] or diag['status'] != 'pass'
        diag['output_dir'] = str(method_dir) if diag['raw_draws_retained'] else None
    validate_checkpoint(payload)
    return payload


def commit(db, payload):
    validate_checkpoint(payload)
    encoded = json.dumps(pilot.clean(payload), sort_keys=True, separators=(',',':'), allow_nan=False)
    with db:
        db.execute('INSERT INTO datasets VALUES (?,?,?)',
                   (payload['count']['sample_id'], encoded, digest(encoded.encode())))


def cleanup(payload, output):
    # Delete only our UUID-named Stan output after the full record is durable.
    attempt = Path(payload['attempt_dir']).resolve()
    attempt.relative_to((output/'attempts').resolve())
    assert len(attempt.name) == 32 and all(c in '0123456789abcdef' for c in attempt.name)
    sid = payload['count']['sample_id']
    for diag in payload['diagnostics']:
        if not diag['raw_draws_retained']:
            directory = attempt/'stan_draws'/sid/diag['method']
            if directory.exists(): shutil.rmtree(directory)
    for directory in [attempt/'stan_draws'/sid, attempt/'stan_draws', attempt, attempt.parent]:
        if directory.exists() and not any(directory.iterdir()): directory.rmdir()


def export(db, output):
    import csv
    paths = [output/name for name in ['simulated_counts.csv','replicate_results.csv','stan_diagnostics.csv']]
    streams = [p.with_suffix('.tmp').open('w',newline='') for p in paths]
    writers = [None]*3
    # Diagnostics have a fixed export schema even when a fit fails.
    diagnostic_fields = ['sample_id','scenario','condition','N','n_writeup','m_calibration','rep','method',
        'status','flags','error','sampling_seconds','total_seconds','max_rhat','min_bulk_ess','min_tail_ess',
        'divergences','max_treedepth_hits','min_bfmi','chains','draws_per_chain','pi_mcse_mean',
        'pi_posterior_sd','raw_draws_retained','output_dir','parameter_diagnostics']
    try:
        for sid, encoded, checksum in db.execute('SELECT sample_id,payload,sha256 FROM datasets ORDER BY sample_id'):
            assert digest(encoded.encode()) == checksum, f'Checkpoint checksum mismatch: {sid}'
            payload = json.loads(encoded); validate_checkpoint(payload)
            c = payload['count'].copy()
            V,C,n,seeds = (c.pop(k) for k in ['V','C','n_class','seeds'])
            for j in range(2):
                c[f'V_{j}']=V[j];c[f'n_{j}']=n[j]
                for k in range(2): c[f'C_{j}_{k}']=C[j][k]
            c.update({'seed_'+k:v for k,v in seeds.items()})
            for i, records in enumerate([[c],payload['results'],payload['diagnostics']]):
                if writers[i] is None:
                    writers[i] = csv.DictWriter(streams[i],fieldnames=diagnostic_fields if i==2 else list(records[0]),extrasaction='ignore')
                    writers[i].writeheader()
                for record in records:
                    writers[i].writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in record.items()})
    finally:
        for stream in streams: stream.close()
    for path in paths: path.with_suffix('.tmp').replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--reps',type=int,default=2000)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.reps<1 or args.workers not in [1,2]: parser.error('Positive replications and 1–2 workers required.')
    sources=[Path(__file__),HERE/'production_report.py',HERE/'run_pilot.py',HERE/'binary_core.py',
             HERE.parent/'run_experiment.py',HERE.parent.parent/'scripts/prevalence_k5_parallel.py']
    contract=dict(scenarios=core.SCENARIOS,settings=core.SETTINGS,replications=args.reps,methods=core.METHODS,
                  sampling=pilot.SAMPLING,seed=2026,bootstrap_draws=1500,component_draws=4000,
                  source_sha256={str(p.relative_to(HERE.parent.parent)):digest(p.read_bytes()) for p in sources},
                  software=dict(python=pilot.platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                                scipy=pilot.scipy.__version__,arviz=arviz.__version__,cmdstanpy=cmdstanpy.__version__),
                  raw_draw_policy='Retain rep=0 and 1999 in every cell, plus all flagged/failed fits.',
                  failure_policy='Save first attempt; no data replacement or automatic selective refitting.')
    fingerprint=digest(json.dumps(contract,sort_keys=True).encode())
    if not args.execute:
        print(json.dumps(contract,indent=2));print('Not started. Add --execute.');return
    output=args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.resume: parser.error('Use a fresh output directory or --resume.')
    output.mkdir(parents=True,exist_ok=True)
    lock=(output/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    old=json.loads((output/'run_config.json').read_text()) if args.resume else None
    if old: assert old['fingerprint']==fingerprint, 'Resume code/design/environment differs.'
    db=connect(output)
    completed=set();failed=flagged=0
    for sid,encoded,checksum in db.execute('SELECT sample_id,payload,sha256 FROM datasets'):
        assert digest(encoded.encode())==checksum, f'Corrupt checkpoint: {sid}'
        payload=json.loads(encoded);validate_checkpoint(payload);completed.add(sid)
        failed+=sum(d['status']=='fit_failed' for d in payload['diagnostics'])
        flagged+=sum(d['status']=='flagged' for d in payload['diagnostics'])
        cleanup(payload,output)
    total=len(core.SCENARIOS)*len(core.SETTINGS)*args.reps
    start=time.monotonic();initial=len(completed)
    config=dict(**contract,fingerprint=fingerprint,status='starting',pid=os.getpid(),workers=args.workers,
                expected_datasets=total,reused_datasets=initial,started_utc=datetime.now(timezone.utc).isoformat(),
                attempts_history=(old.get('attempts_history',[])+[dict(started_utc=old['started_utc'],status=old['status'],
                    elapsed_seconds=old.get('elapsed_seconds',0))]) if old else [])
    def save():
        elapsed=time.monotonic()-start
        config.update(completed_datasets=len(completed),elapsed_seconds=elapsed,
                      updated_utc=datetime.now(timezone.utc).isoformat(),bayesian_fits_failed=failed,bayesian_fits_flagged=flagged,
                      estimated_remaining_hours=((total-len(completed))*elapsed/(len(completed)-initial)/3600) if len(completed)>initial else None)
        pilot.write_json(config,output/'run_config.json')
    save()
    cmdstanpy.set_cmdstan_path(str(pilot.CMDSTAN))
    config['cmdstan_version']=list(cmdstanpy.cmdstan_version())
    stan=HERE/'build/random_calibration.stan'
    assert stan.read_text()==core.original.STAN_CODE
    model=cmdstanpy.CmdStanModel(stan_file=str(stan))
    config['executable_sha256']=digest(Path(model.exe_file).read_bytes())
    if old: assert old['executable_sha256']==config['executable_sha256'], 'Compiled executable changed.'
    (output/'random_calibration.stan').write_text(core.original.STAN_CODE)
    snapshot=output/'source_snapshot';snapshot.mkdir(exist_ok=True)
    for source in sources:
        target=snapshot/source.name
        if not target.exists(): shutil.copy2(source,target)
    tasks=iter((s,c,N,n,m,r) for r in range(args.reps) for s in core.SCENARIOS for c,N,n,m in core.SETTINGS
               if f'{s}_N{N}_m{m}_r{r:04d}' not in completed)
    consecutive_failures=0
    def consume(payload):
        nonlocal failed,flagged,consecutive_failures
        commit(db,payload);completed.add(payload['count']['sample_id'])
        failure_count=sum(d['status']=='fit_failed' for d in payload['diagnostics'])
        failed+=failure_count;flagged+=sum(d['status']=='flagged' for d in payload['diagnostics'])
        consecutive_failures=consecutive_failures+1 if failure_count==2 else 0
        cleanup(payload,output)
        if len(completed)%50==0 or len(completed)==total:
            save();print(f'{len(completed)}/{total} saved; failed fits={failed}, flagged fits={flagged}; ETA={config["estimated_remaining_hours"]:.2f}h',flush=True)
        if len(completed)%1000==0: export(db,output)
    pool=None;futures=set()
    try:
        config['status']='running';save()
        pool=ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'))
        def submit():
            task=next(tasks,None)
            if task is not None: futures.add(pool.submit(work,task,model.exe_file,str(output)))
        for _ in range(2*args.workers):submit()
        while futures:
            done,_=wait(futures,return_when=FIRST_COMPLETED,timeout=1)
            for future in done:
                futures.remove(future);consume(future.result())
                if consecutive_failures>=5: raise RuntimeError('Five consecutive datasets had both Bayesian fits fail; investigate saved errors.')
                submit()
        assert len(completed)==total
        config['status']='complete_with_fit_failures' if failed else 'complete'
    except BaseException as error:
        config['status']='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed'
        config['error']=traceback.format_exc()
        raise
    finally:
        if pool:
            for future in futures:future.cancel()
            pool.shutdown(wait=True)
            for future in futures:
                if not future.cancelled():
                    try:consume(future.result())
                    except Exception:config['drain_error']=traceback.format_exc()
        export(db,output);save();db.close()
    from production_report import build_report
    build_report(output)
    print('Run and result report saved:',output,flush=True)


if __name__=='__main__':main()
