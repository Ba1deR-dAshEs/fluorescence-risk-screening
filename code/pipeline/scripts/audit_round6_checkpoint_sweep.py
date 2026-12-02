#!/usr/bin/env python3
"""Read-only audit: checkpoint controls cannot alter validation selection."""
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_round6_checkpoint_sweep as cp
from scripts import run_round6_uq_sweep as uq


def main():
    frozen_obj=json.loads(cp.FROZEN.read_text())
    frozen=frozen_obj['content']
    plan=json.loads((cp.OUT/'checkpoint_sweep_plan.json').read_text())
    state=json.loads((cp.OUT/'checkpoint_sweep_status.json').read_text())
    assert state.get('finished') and len(state['jobs'])==24
    assert plan['frozen_selection_sha256']==uq.digest(cp.FROZEN)
    assert plan['runner_sha256']==uq.digest(ROOT/'scripts/run_round6_checkpoint_sweep.py')
    assert plan['validation_runner_sha256']==uq.digest(ROOT/'scripts/run_round6_uq_sweep.py')
    assert frozen['validation_summary_sha256']==uq.digest(cp.VAL/'all_candidate_summary.csv')
    cp.validate_provenance()
    total=valid=na=degenerate=0
    keys=set()
    for task,model,lr in uq.JOBS:
        job=f'{task}/{uq.job_name(task,model,lr)}'
        status=state['jobs'][job]
        assert status['status']=='completed'
        assert status['started_unix']>=frozen_obj['frozen_unix']
        metadata={r['sample_id']:r for r in cp.read_csv(ROOT/f'data/splits/round6/{task}/role_manifest_seed6.csv')}
        ds=cp.dataset(task)
        ids={r['sample_id'] for r in ds.rows}
        assert len(ids)==len(ds)
        assert all(metadata[s]['role']==cp.ROLE for s in ids)
        assert not ids & {r['sample_id'] for r in uq.dataset(task).rows}
        cache=cp.OUT/'checkpoint_predictions'/job
        assert {p.stem for p in cache.glob('*.npz')}==ids
        summaries=cp.read_csv(cp.OUT/'checkpoint_uq'/job/'candidate_summary.csv')
        assert len(summaries)==len(uq.MODES[task][0])*len(uq.MODES[task][1])
        probe_id=sorted(ids)[0]
        with np.load(cache/f'{probe_id}.npz') as obj:
            pred,gt=obj['pred'],obj['gt']
            assert pred.shape==gt.shape==obj['input'].shape
            assert np.isfinite(pred).all() and pred.min()>=0 and pred.max()<=1
            if task=='segmentation':
                assert obj['gt_instances'].shape==pred.shape
                mask=pred>=.5
                error=1-(2*(mask*(gt>0)).sum()+1e-6)/(mask.sum()+(gt>0).sum()+1e-6)
            else:
                error=float(np.abs(pred-gt).mean())
        for row in summaries:
            total+=1
            key=cp.candidate_key(row)
            keys.add(key)
            assert (row['is_frozen_primary']=='True')==(key in frozen['primary_pairings'])
            assert row['validation_status']==frozen['candidates'][key]['status']
            if row['status']=='n/a':
                na+=1
                assert row['uncertainty_mode']=='mc_dropout_variance' and not status['dropout_active']
                continue
            valid+=row['valid_ranking']=='True'
            degenerate+=row['status']=='degenerate'
            path=cp.OUT/'checkpoint_uq'/job/f'{row["uncertainty_mode"]}__{row["risk_mode"]}'
            table=cp.read_csv(path/'per_sample_metrics.csv')
            groups=cp.read_csv(path/'per_group_metrics.csv')
            assert {r['sample_id'] for r in table}==ids and len(table)==len(ids)
            assert abs(float(next(r for r in table if r['sample_id']==probe_id)['error'])-error)<1e-6
            assert all(r['group_id']==metadata[r['sample_id']]['group_id'] for r in table)
            for g in groups:
                members=[r for r in table if r['group_id']==g['group_id']]
                assert len(members)==int(g['member_count'])
                for field in ('risk_score','error','quality'):
                    assert abs(float(g[field])-np.mean([float(r[field]) for r in members]))<1e-8
            risk=np.asarray([float(g['risk_score']) for g in groups])
            for coverage in (50,70,90):
                threshold=frozen['candidates'][key]['validation_thresholds'][str(coverage)]
                assert float(row[f'validation_threshold_{coverage}'])==threshold
                assert int(row[f'transferred_count_{coverage}'])==int((risk<=threshold).sum())
        print(f'[AUDIT OK] {job} checkpoint_images={len(ids)} candidates={len(summaries)}')
    assert keys==set(frozen['candidates']) and total==560
    assert len(cp.read_csv(cp.OUT/'all_checkpoint_candidate_summary.csv'))==560
    primary=cp.read_csv(cp.OUT/'frozen_primary_checkpoint_results.csv')
    assert {cp.candidate_key(r) for r in primary}==set(frozen['primary_pairings'])
    print(f'[AUDIT OK] total={total} valid={valid} n/a={na} degenerate={degenerate}; selection remains frozen')


if __name__=='__main__':
    main()
