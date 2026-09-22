"""Postprocess saved binary results; no resampling or changes to the main report."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
from saved_results import selected_run, read_csv
run = selected_run()
frame = read_csv(run,'replicate_results.csv', float_precision='round_trip')
frame = frame[frame.method.isin(['MLE','PPI']) & frame.class_label.eq(1)].copy()
config=json.loads((run/'run_config.json').read_text())
assert len(frame) == 2*config['completed_datasets']
assert np.isfinite(frame[['estimate','ci_low','ci_high','p_true']]).all().all()
rows=[]
for (scenario,condition,method),g in frame.groupby(['scenario','condition','method']):
    estimate=g.estimate.to_numpy(); truth=g.p_true.to_numpy()
    clipped=np.clip(estimate,0,1)
    original_error=estimate-truth; clipped_error=clipped-truth
    # Projection onto [0,1] cannot increase squared/absolute error for truth in [0,1].
    assert np.all(clipped_error**2 <= original_error**2 + 1e-15)
    low=g.ci_low.to_numpy(); high=g.ci_high.to_numpy()
    bounded_low=np.clip(low,0,1); bounded_high=np.clip(high,0,1)
    coverage=(low<=truth)&(truth<=high)
    bounded_coverage=(bounded_low<=truth)&(truth<=bounded_high)
    assert np.array_equal(coverage,bounded_coverage)
    row=dict(scenario=scenario,condition=condition,method=method,replications=len(g),
             estimates_changed=int(np.sum(clipped!=estimate)),minimum_estimate=estimate.min(),
             maximum_estimate=estimate.max(),intervals_changed=int(np.sum((low<0)|(high>1))),
             coverage=coverage.mean(),coverage_interval_clipped=bounded_coverage.mean(),
             mean_width=np.mean(high-low),mean_width_interval_clipped=np.mean(bounded_high-bounded_low))
    for tag,error in [('original',original_error),('clipped',clipped_error)]:
        row.update({f'bias_{tag}':error.mean(),f'mae_{tag}':np.abs(error).mean(),
                    f'rmse_{tag}':np.sqrt(np.mean(error**2))})
    rows.append(row)
summary=pd.DataFrame(rows)
summary.to_csv(run/'clipping_check.csv',index=False)
print('POINT ESTIMATES (positive class, per method):')
print(summary.groupby('method').agg(replications=('replications','sum'),changed=('estimates_changed','sum'),minimum=('minimum_estimate','min'),maximum=('maximum_estimate','max')).to_string())
print('\nLargest absolute change across cells:')
for metric in ['bias','mae','rmse']:
    print(metric, (summary[f'{metric}_clipped']-summary[f'{metric}_original']).abs().max())
print('\nOPTIONAL INTERVAL ENDPOINT CLIPPING (separate from point-estimate clipping):')
print(summary.groupby('method').agg(intervals_changed=('intervals_changed','sum')).to_string())
changed=summary[summary.intervals_changed.gt(0)]
print(changed[['scenario','condition','method','intervals_changed','coverage','mean_width','mean_width_interval_clipped']].to_string(index=False))
print('\nSaved:',run/'clipping_check.csv')
