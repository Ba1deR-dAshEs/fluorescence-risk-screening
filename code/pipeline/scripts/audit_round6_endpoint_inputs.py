#!/usr/bin/env python3
"""Independently check stage membership, group folds and canonical risk rows."""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import prepare_round6_endpoint_stage as stage
from scripts import run_round6_uq_sweep as uq
from scripts import run_round6_checkpoint_sweep as cp


def main():
    plan=json.loads((stage.OUT/'endpoint_input_plan.json').read_text())['content']
    frozen=json.loads(cp.FROZEN.read_text())['content']
    assert uq.digest(cp.FROZEN)==plan['frozen_selection_sha256']
    assert uq.digest(ROOT/'scripts/prepare_round6_endpoint_stage.py')==plan['runner_sha256']
    assert uq.digest(stage.OUT/'calibration_inner_fold_assignments.csv')==plan['assignment_sha256']
    assert plan['primary_pairings']==frozen['primary_pairings']
    status=json.loads((stage.OUT/'calibration_prediction_status.json').read_text())
    assert status['finished'] and len(status['jobs'])==3
    master=cp.read_csv(stage.OUT/'unified_sample_master.csv')
    assert len({r['row_id'] for r in master})==len(master)
    assignment=cp.read_csv(stage.OUT/'calibration_inner_fold_assignments.csv')
    folds={(r['task'],r['sample_id']):int(r['inner_validation_fold']) for r in assignment}
    results=[]
    for task in uq.MODES:
        assert uq.digest(ROOT/f'data/splits/round6/{task}/role_manifest_seed6.csv')==plan['manifest_sha256'][task]==frozen['role_manifest_sha256'][task]
        assert uq.digest(ROOT/f'risk_defs/{task}_risk_defs.py')==frozen['validation_plan']['definitions_sha256'][task]
        source=cp.read_csv(ROOT/f'data/splits/round6/{task}/role_manifest_seed6.csv')
        rows=[r for r in master if r['task']==task]
        assert {(r['sample_id'],r['group_id'],r['domain_id'],r['role']) for r in rows}=={(r['sample_id'],r['group_id'],r['domain_id'],r['role']) for r in source}
        pair=next(k for k in plan['primary_pairings'] if k.startswith(task+'|'))
        assert {cp.candidate_key(dict(r,risk_mode=r['aggregation'])) for r in rows}=={pair}
        config=pair.split('|')[1]
        assert uq.digest(ROOT/'round6结果/training'/task/config/'best_model.pt')==frozen['validation_plan']['checkpoint_sha256'][f'{task}/{config}']
        cal=[r for r in rows if r['role']==stage.ROLE]
        group_fold={}
        for row in rows:
            assert row['endpoint_status']=='not_measured'
            assert row['adapter_fit_allowed']==str(row['role']==stage.ROLE)
            if row['role'] in ('locked_test','train'):
                assert all(row[k]=='' for k in ('risk_score','task_error','task_quality','prediction_relpath'))
            if row['role']=='locked_test': assert row['prediction_status']=='sealed_not_loaded'
        for row in cal:
            sid=row['sample_id']; fold=folds[(task,sid)]
            assert int(row['inner_validation_fold'])==fold
            assert group_fold.setdefault(row['group_id'],fold)==fold
            path=ROOT/row['prediction_relpath']
            assert path.parent==stage.OUT/'calibration_predictions'/task/config
            with np.load(path) as data:
                pred,gt=data['pred'],data['gt']
                assert pred.shape==gt.shape==data['input'].shape
                if task=='segmentation':
                    assert data['gt_instances'].shape==gt.shape
                    assert np.array_equal(data['gt_instances']>0,gt>0)
                score=uq.aggregate(uq.MODULES[task],row['aggregation'],data[f'u__{row["uncertainty_mode"]}'],pred,task)
                quality=uq.dice_np(pred>=.5,gt>0) if task=='segmentation' else uq.psnr_np(pred,gt)
                error=1-quality if task=='segmentation' else uq.l1_np(pred,gt)
                assert np.allclose([score,error,quality],[float(row[k]) for k in ('risk_score','task_error','task_quality')],rtol=0,atol=1e-12)
        cached=list((stage.OUT/'calibration_predictions'/task/config).glob('*.npz'))
        assert {p.stem for p in cached}=={r['sample_id'] for r in cal}
        assert set(group_fold.values())=={1,2,3}
        counts=Counter(group_fold.values())
        results.append(dict(task=task,images=len(cal),groups=len(group_fold),fold_groups={str(i):counts[i] for i in (1,2,3)},native_fov=True))
        print(f'[AUDIT OK] {task}: {len(cal)} images, {len(group_fold)} groups, folds={dict(counts)}')
    uq.save_json(stage.OUT/'independent_input_audit.json',dict(all_checks_passed=True,results=results,
                 frozen_selection_unchanged=True,locked_test_images_labels_loaded=False,
                 endpoint_error_extraction_pending=True,adapter_fit_pending=True))


if __name__=='__main__':main()
