"""Summarize all saved production results, retaining failure denominators."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import binary_core as core
from saved_results import read_csv


def build_report(output):
    output=Path(output)
    config=json.loads((output/'run_config.json').read_text())
    frame=read_csv(output,'replicate_results.csv',float_precision='round_trip')
    diag=read_csv(output,'stan_diagnostics.csv')
    assert not frame.duplicated(['sample_id','method','class_id']).any()
    assert frame.groupby('sample_id').size().eq(18).all()
    if config['status'].startswith('complete'):
        assert frame.sample_id.nunique()==config['expected_datasets']
    rows=[]
    for (scenario,condition,method),g in frame[frame.class_label==1].groupby(['scenario','condition','method']):
        vp=np.isfinite(g.estimate);vi=np.isfinite(g.ci_low)&np.isfinite(g.ci_high)&g.ci_low.le(g.ci_high)
        errors=(g.estimate-g.p_true)[vp];covered=(g.ci_low.le(g.p_true)&g.ci_high.ge(g.p_true))[vi]
        rows.append(dict(scenario=scenario,condition=condition,method=method,replications=len(g),
                         valid_points=int(vp.sum()),valid_intervals=int(vi.sum()),
                         bias=errors.mean(),mae=errors.abs().mean(),rmse=np.sqrt((errors**2).mean()),
                         l1_error=2*errors.abs().mean(),vector_rmse=np.sqrt(2*(errors**2).mean()),
                         coverage=covered.mean(),coverage_mcse=covered.std(ddof=1)/np.sqrt(vi.sum()) if vi.sum()>1 else np.nan,
                         mean_width=(g.ci_high-g.ci_low)[vi].mean(),
                         point_failure_rate=1-vp.mean(),interval_failure_rate=1-vi.mean(),
                         covering_interval_fraction=covered.sum()/len(g),
                         out_of_range_rate=((g.estimate<0)|(g.estimate>1))[vp].mean()))
    summary=pd.DataFrame(rows);summary.to_csv(output/'summary.csv',index=False)
    diagnostics=diag.groupby(['scenario','method']).agg(fits=('status','size'),
        failed=('status',lambda s:s.eq('fit_failed').sum()),flagged=('status',lambda s:s.eq('flagged').sum()))
    diagnostics.to_csv(output/'diagnostic_summary.csv')
    report=f'''# Binary random-calibration results

Status: **{config['status']}**. Saved **{frame.sample_id.nunique():,} datasets** and
**{len(frame):,} method/class rows**, with {config['replications']} planned replications
per scenario/setting. All nine methods share the same data within each replication.

Scenarios: R1 balanced/good; R2 skewed/good; R3 strongly skewed/good;
R4 skewed/moderate. Positive prevalences: .50, .20, .10, .20. Symmetric classifier
accuracies: .85, .85, .85, .65.

Settings (N, actual m): Sufficient (5000,1000), Cal.-limited (5000,500),
Target-limited (500,1000), Limited (500,500). The PDF budget index is n=m/5.

E4/E5 use four chains, 1,000 warmup + 3,000 retained iterations per chain,
adapt_delta=.9. Failed Bayesian fits: **{diag.status.eq('fit_failed').sum()}**;
diagnostically flagged fits: **{diag.status.eq('flagged').sum()}**.
Finite flagged results are retained in the tables; flags require review before
interpreting the comparison as a final validated performance study.

Below, point error is positive-class RMSE; coverage is a proportion conditional
on a valid interval. The saved summary also includes bias, MAE, whole-vector
errors, widths, failure rates, and Monte Carlo errors. Missing estimates are
excluded from error averages, with their denominator recorded explicitly.
'''
    for scenario in core.SCENARIOS:
        report+=f'\n## {scenario}: {core.SCENARIOS[scenario]["label"]}\n\n'
        for metrics,label in [(['rmse'],'Positive-class RMSE'),(['coverage'],'Coverage'),(['mean_width'],'Mean interval width')]:
            report+=f'### {label}\n\n| Method | '+' | '.join(s[0] for s in core.SETTINGS)+' |\n|---|---:|---:|---:|---:|\n'
            for method in core.METHODS:
                values=[]
                for condition,*_ in core.SETTINGS:
                    found=summary[(summary.scenario==scenario)&(summary.condition==condition)&(summary.method==method)]
                    values.append(f'{found.iloc[0][metrics[0]]:.4f}' if len(found) else 'pending')
                report+='| '+method+' | '+' | '.join(values)+' |\n'
    report+='''
## Saved records

- `checkpoints.sqlite`: transactional, SHA-256-verified per-dataset records, including counts,
  all estimates, and parameter-level Bayesian diagnostics.
- `simulated_counts.csv`, `replicate_results.csv`, `stan_diagnostics.csv`: exported raw records.
- `summary.csv`, `diagnostic_summary.csv`: aggregate performance and diagnostic counts.
- `run_config.json`, `random_calibration.stan`, `source_snapshot/`: exact design and source provenance.
- `attempts/`: raw draws for the fixed audit subset (rep 0/1999) and flagged/failed fits.

No datasets were replaced, and no failed or flagged fits were silently retried.
'''
    (output/'RESULTS.md').write_text(report)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);build_report(p.parse_args().output)
