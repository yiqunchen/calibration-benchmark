"""Four-setting K=5 comparison of repository E0-E3 with MLE, raw PPI and labels.

Run from a fresh directory; no manuscript, extracted tables or old runs required.
"""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import time
import run_experiment as sim
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SETTINGS = [('Sufficient',5000,200), ('Cal.-limited',5000,100),
            ('Target-limited',500,200), ('Limited',500,100)]


def aggregate(frame):
    """Aggregate within replicate before estimating coverage Monte Carlo error."""
    rows=[]
    for (scenario,condition,method),g in frame.groupby(['scenario','condition','method']):
        assert not g.duplicated(['rep','class_id']).any()
        assert set(g.class_id)==set(range(1,6))
        def wide(column):
            return g.pivot(index='rep',columns='class_id',values=column).sort_index()
        est,truth,low,high=[wide(c).to_numpy() for c in ['estimate','p_true','ci_low','ci_high']]
        assert np.isfinite(est).all(), 'Point-estimate failures need an explicit reporting policy.'
        error=est-truth
        l1=np.abs(error).sum(axis=1)
        squared=np.square(error).sum(axis=1)
        valid=(np.isfinite(low)&np.isfinite(high)&(low<=high)).all(axis=1)
        nr,nv=len(est),int(valid.sum())
        coverage=((low[valid]<=truth[valid])&(truth[valid]<=high[valid])).mean(axis=1)
        width=(high[valid]-low[valid]).mean(axis=1)
        c=float(coverage.mean()) if nv else np.nan
        mcse=float(coverage.std(ddof=1)/np.sqrt(nv)) if nv>1 else np.nan
        flag='L' if c<.95-1.96*mcse else 'H' if c>.95+1.96*mcse else ''
        rows.append(dict(scenario=scenario,condition=condition,method=method,
                         N=int(g.N.iloc[0]),ncal=int(g.ncal.iloc[0]),m_calibration=int(g.m_calibration.iloc[0]),
                         replications=nr,valid_intervals=nv,interval_failure_rate=1-nv/nr,
                         l1_error=l1.mean(),vector_rmse=np.sqrt(squared.mean()),
                         coverage=c,mean_width=width.mean() if nv else np.nan,
                         coverage_mcse=mcse,coverage_flag=flag,
                         l1_mcse=l1.std(ddof=1)/np.sqrt(nr),source='Random-calibration simulation'))
    return pd.DataFrame(rows)



def run_one(task):
    scenario,condition,N,ncal,rep=task
    sim.N,sim.NCAL,sim.M_CAL=N,ncal,5*ncal
    count,rows=sim.run_one((scenario,rep))
    count['condition']=condition
    for row in rows: row['condition']=condition
    return count,rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--reps',type=int,default=2000)
    args=parser.parse_args()
    if args.workers<1 or args.reps<2: parser.error('Require workers >= 1 and reps >= 2.')
    output=args.output.resolve();output.mkdir(exist_ok=True,parents=True)
    if any(output.iterdir()): parser.error('Choose an empty output directory.')
    sources=[Path(__file__),HERE/'run_experiment.py',sim.ROOT/'scripts/prevalence_k5_parallel.py']
    config=dict(status='running',started_utc=datetime.now(timezone.utc).isoformat(),
                scenarios=sim.SCENARIOS,settings=[dict(condition=c,N=N,ncal=n,m_calibration=5*n) for c,N,n in SETTINGS],
                replications_per_setting=args.reps,K=5,M_diagonal=.85,M_off_diagonal=.0375,
                seed=2026,bootstrap_draws=1500,component_draws=4000,confidence_level=.95,
                methods=sim.METHODS,completed_datasets=0,
                source_sha256={str(p.relative_to(sim.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                software=dict(python=sim.platform.python_version(),numpy=np.__version__,
                              scipy=sim.scipy.__version__,pandas=pd.__version__),
                aggregation='L1=mean(sum(abs(error))); vector RMSE=sqrt(mean(sum(error^2))); '
                            'C/W=mean of within-replicate class averages over all-five-valid replicates; '
                            'MCSE(C)=sample SD(within-replicate coverage)/sqrt(R_valid)',
                calibration='independent same-population random sample with total m=5*ncal',
                omitted_methods='E4/E5 remain in the existing repository Stan workflow')
    started=time.monotonic();counts=[];results=[]
    def save():
        config['elapsed_seconds']=time.monotonic()-started
        (output/'run_config.json').write_text(json.dumps(config,indent=2)+'\n')
    def flush():
        if counts:
            for records,name in [(counts,'simulated_counts.csv'),(results,'replicate_results.csv')]:
                path=output/name
                pd.DataFrame(records).to_csv(path,index=False,mode='a',header=not path.exists())
            counts.clear();results.clear()
    tasks=[(s,c,N,n,r) for s in sim.SCENARIOS for c,N,n in SETTINGS for r in range(args.reps)]
    save()
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for count,rows in pool.map(run_one,tasks,chunksize=1):
                counts.append(count);results.extend(rows);config['completed_datasets']+=1
                if config['completed_datasets']%250==0:
                    flush();save();print(f"{config['completed_datasets']}/{len(tasks)} saved",flush=True)
        flush()
        frame=pd.read_csv(output/'replicate_results.csv',float_precision='round_trip')
        assert len(frame)==len(tasks)*len(sim.METHODS)*5
        assert not frame.duplicated(['sample_id','method','class_id']).any()
        aggregate(frame).to_csv(output/'aggregate_summary.csv',index=False)
        config['status']='complete'
    except BaseException:
        flush();config['status']='failed_or_interrupted';raise
    finally:save()


if __name__=='__main__':main()
