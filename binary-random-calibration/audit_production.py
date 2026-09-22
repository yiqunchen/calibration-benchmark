"""Read-only audit of a completed run; writes audit results, never resamples fits."""
from pathlib import Path
import hashlib
import json
import sqlite3
import numpy as np
import pandas as pd
import binary_core as core

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
from saved_results import selected_run, read_csv
out = selected_run()
config = json.loads((out/'run_config.json').read_text())
assert config['status'] == 'complete'
reps=config['replications']
expected=len(config['scenarios'])*len(config['settings'])*reps
for name, sha in config['source_sha256'].items():
    source = out/'source_snapshot'/Path(name).name
    assert hashlib.sha256(source.read_bytes()).hexdigest() == sha, name
counts = read_csv(out,'simulated_counts.csv', float_precision='round_trip')
r = read_csv(out,'replicate_results.csv', float_precision='round_trip')
d = read_csv(out,'stan_diagnostics.csv', float_precision='round_trip')
s = read_csv(out,'summary.csv', float_precision='round_trip')
assert len(counts) == expected and not counts.sample_id.duplicated().any()
assert len(r) == expected*18 and not r.duplicated(['sample_id','method','class_id']).any()
assert r.groupby('sample_id').size().eq(18).all()
assert len(d) == expected*2 and not d.duplicated(['sample_id','method']).any()
assert set(counts.sample_id) == set(r.sample_id) == set(d.sample_id)
assert counts.groupby(['scenario','condition']).size().eq(reps).all()
assert (counts[['V_0','V_1']].sum(axis=1) == counts.N).all()
assert (counts[['C_0_0','C_0_1','C_1_0','C_1_1']].sum(axis=1) == counts.m_calibration).all()
for j in range(2):
    assert counts[f'n_{j}'].eq(counts[f'C_{j}_0']+counts[f'C_{j}_1']).all()
assert np.isfinite(r[['estimate','ci_low','ci_high']]).all().all()
assert r.ci_low.le(r.ci_high).all() and r.status.eq('ok').all()
assert r.draws_requested.eq(r.draws_usable).all()
# Verify all packaged artifact hashes and decompressed export hashes. The original
# SQLite checksum audit is preserved in audit_results.json; SQLite is restart state
# and is deliberately not duplicated in the published result bundle.
import gzip
manifest_path=out/'artifact_manifest.json'
if manifest_path.exists():
    manifest=json.loads(manifest_path.read_text())
    for name,record in manifest['files'].items():
        path=out/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256'], name
        if 'uncompressed_sha256' in record:
            with gzip.open(path,'rb') as stream:
                assert hashlib.file_digest(stream,'sha256').hexdigest()==record['uncompressed_sha256'], name
if (out/'checkpoints.sqlite').exists():
    with sqlite3.connect(f'file:{out / "checkpoints.sqlite"}?mode=ro', uri=True) as db:
        n=0
        for sample_id,payload,sha in db.execute('SELECT sample_id,payload,sha256 FROM datasets'):
            assert hashlib.sha256(payload.encode()).hexdigest()==sha
            assert json.loads(payload)['count']['sample_id']==sample_id
            n+=1
    assert n==len(counts)
# Replay every random count draw, without rerunning any estimator or Stan fit.
for scenario, g in counts.groupby('scenario'):
    core.configure(scenario)
    for row in g.itertuples():
        seeds = core.original.replicate_seeds(row.N, row.m_calibration, row.rep)
        assert all(seeds[k] == getattr(row, 'seed_'+k) for k in seeds)
        V, C = core.original.generate_counts(row.N,row.m_calibration,np.random.default_rng(seeds['data']))
        assert np.array_equal(V, [row.V_0,row.V_1])
        assert np.array_equal(C, [[row.C_0_0,row.C_0_1],[row.C_1_0,row.C_1_1]])
    rr = r[r.scenario.eq(scenario)]
    for j in range(2):
        assert np.allclose(rr[rr.class_label.eq(j)].p_true, core.original.P_TRUE[j])
        assert np.allclose(rr[rr.class_label.eq(j)].q_true, core.original.Q_TRUE[j])
for condition,N,n,m in core.SETTINGS:
    g=counts[counts.condition.eq(condition)]
    assert g.N.eq(N).all() and g.n_writeup.eq(n).all() and g.m_calibration.eq(m).all()
# Independently recompute the reported performance statistics from positive-class rows.
pos = r[r.class_label.eq(1)].copy()
for row in s.itertuples():
    g=pos[pos.scenario.eq(row.scenario)&pos.condition.eq(row.condition)&pos.method.eq(row.method)]
    e=g.estimate.to_numpy()-g.p_true.to_numpy()
    hit=(g.ci_low.to_numpy()<=g.p_true.to_numpy())&(g.ci_high.to_numpy()>=g.p_true.to_numpy())
    metrics=dict(bias=e.mean(),mae=np.abs(e).mean(),rmse=np.sqrt(np.mean(e*e)),
                 coverage=hit.mean(),coverage_mcse=hit.std(ddof=1)/np.sqrt(len(hit)),
                 mean_width=np.mean(g.ci_high.to_numpy()-g.ci_low.to_numpy()),
                 l1_error=2*np.abs(e).mean(),vector_rmse=np.sqrt(2*np.mean(e*e)))
    assert len(g)==row.replications==row.valid_points==row.valid_intervals==reps
    for key,value in metrics.items():
        assert np.isclose(value,getattr(row,key),atol=1e-12,rtol=0), (row.scenario,row.method,key)
# Closed-form baseline identities and complementarity.
wide=r.pivot(index=['sample_id','method'],columns='class_label',values=['estimate','ci_low','ci_high'])
assert np.allclose(wide['estimate'].sum(axis=1),1,atol=1e-12,rtol=0)
assert np.allclose(wide['ci_low'][0]+wide['ci_high'][1],1,atol=1e-12,rtol=0)
c=counts.set_index('sample_id')
for method,expected in [('Labels',c.n_1/c.m_calibration),('E0',c.V_1/c.N),('PPI',c.V_1/c.N+(c.C_1_0-c.C_0_1)/c.m_calibration)]:
    actual=pos[pos.method.eq(method)].set_index('sample_id').estimate
    assert np.allclose(actual,expected.loc[actual.index],atol=1e-12,rtol=0)
assert d.status.eq('pass').all() and d.max_rhat.lt(1.01).all()
assert d.min_bulk_ess.ge(400).all() and d.min_tail_ess.ge(400).all()
assert d.divergences.eq(0).all() and d.max_treedepth_hits.eq(0).all() and d.min_bfmi.ge(.3).all()
# Paired differences: every method used the same counts within a replication.
paired=[]
for (scenario,condition),g in pos.groupby(['scenario','condition']):
    g=g.copy();g['sq_error']=(g.estimate-g.p_true)**2
    losses=g.pivot(index='sample_id',columns='method',values='sq_error')
    for method in ['E1','E2','E3','E4','E5','PPI','Labels']:
        diff=losses.MLE-losses[method]
        paired.append(dict(scenario=scenario,condition=condition,comparison='MLE minus '+method,
                           mse_difference=diff.mean(),paired_mcse=diff.std(ddof=1)/np.sqrt(len(diff))))
pd.DataFrame(paired).to_csv(out/'verified_paired_mse_comparisons.csv',index=False)
report=dict(status='pass',datasets=len(counts),method_class_rows=len(r),bayesian_fits=len(d),
            checks=['original source snapshot hashes','packaged artifact hashes (when manifest present)',
                    'checkpoint checksums (when database present)','all count draws replayed from seeds',
                    'sample sizes and true parameters','complete unique results','summaries independently recomputed',
                    'baseline formulas and class complementarity','Bayesian diagnostic thresholds'],
            max_rhat=float(d.max_rhat.max()),min_bulk_ess=float(d.min_bulk_ess.min()),
            min_tail_ess=float(d.min_tail_ess.min()),min_bfmi=float(d.min_bfmi.min()),
            divergences=int(d.divergences.sum()),treedepth_hits=int(d.max_treedepth_hits.sum()),
            minimum_calibration_class_size=int(counts[['n_0','n_1']].min().min()),
            coverage_range_excluding_E0=[float(s[s.method.ne('E0')].coverage.min()),float(s[s.method.ne('E0')].coverage.max())])
(out/'publication_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
piv=s.pivot(index=['scenario','condition'],columns='method',values='rmse')
print('PPI improves on Labels in',int((piv.PPI<piv.Labels).sum()),'of 16 cells')
print('MLE RMSE reduction vs PPI:',(1-piv.MLE/piv.PPI).min(),(1-piv.MLE/piv.PPI).max())
print('MLE RMSE / E4 range:',(piv.MLE/piv.E4).min(),(piv.MLE/piv.E4).max())
