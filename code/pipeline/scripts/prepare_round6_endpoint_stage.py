#!/usr/bin/env python3
"""Prepare frozen-risk calibration inputs; never load locked-test images/labels.

Manifest-only three-fold assignments precede calibration inference. Endpoint
measurements and adapter fitting are deliberately a subsequent stage.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_round6_uq_sweep as uq
from scripts import run_round6_checkpoint_sweep as cp
from datasets.processed_datasets import CTCProcessedDataset, FMDProcessedDataset, BioSRProcessedDataset
from model_factory import build_model

OUT = ROOT / 'round6结果/endpoint_stage'
ROLE = 'endpoint_calibration'
SEED = 20260928


def group_folds(rows, task):
    """Domain-stratified whole-group allocation, without reading outcome values."""
    grouped = {}
    for row in rows:
        key = row['group_id']
        if key in grouped:
            assert grouped[key]['domain'] == row['domain_id']
            grouped[key]['n'] += 1
        else:
            grouped[key] = dict(domain=row['domain_id'], n=1)
    totals, counts, assignment = [0]*3, [0]*3, {}
    for domain in sorted({g['domain'] for g in grouped.values()}):
        local = [0]*3
        keys = [k for k, g in grouped.items() if g['domain']==domain]
        keys.sort(key=lambda k: (-grouped[k]['n'], hashlib.sha256(f'{SEED}|{task}|{k}'.encode()).hexdigest()))
        for key in keys:
            fold = min(range(3), key=lambda i: (local[i], counts[i], totals[i], i))
            assignment[key] = fold+1
            local[fold] += 1
            counts[fold] += 1
            totals[fold] += grouped[key]['n']
    assert set(assignment.values()) == {1,2,3}
    return assignment


def prepare():
    cp.validate_provenance()
    checkpoint = json.loads((cp.OUT/'checkpoint_sweep_status.json').read_text())
    assert checkpoint['finished'] and all(j['status']=='completed' for j in checkpoint['jobs'].values())
    frozen = json.loads(cp.FROZEN.read_text())['content']
    all_rows, assignments, inventory = [], [], []
    for task in uq.MODES:
        rows = cp.read_csv(ROOT/f'data/splits/round6/{task}/role_manifest_seed6.csv')
        assert len({r['sample_id'] for r in rows}) == len(rows)
        roles = ['train','val','task_risk_checkpoint',ROLE,'locked_test']
        for i,a in enumerate(roles):
            for b in roles[i+1:]:
                assert not {r['group_id'] for r in rows if r['role']==a} & {r['group_id'] for r in rows if r['role']==b}
        pair = next(k for k in frozen['primary_pairings'] if k.startswith(task+'|'))
        _, config, unc, agg = pair.split('|')
        fold_map = group_folds([r for r in rows if r['role']==ROLE], task)
        for row in rows:
            item = dict(task=task, **row, row_id=f'{task}|{row["role"]}|{row["sample_id"]}',
                        model_config=config, uncertainty_mode=unc, aggregation=agg,
                        frozen_selection_sha256=uq.digest(cp.FROZEN),
                        adapter_fit_allowed=row['role']==ROLE,
                        inner_validation_fold=fold_map[row['group_id']] if row['role']==ROLE else '',
                        risk_score='', task_error='', task_quality='', prediction_relpath='',
                        prediction_status='not_requested' if row['role']=='train' else 'pending',
                        endpoint_status='not_measured', endpoint_error_used_for_risk_selection=False)
            if row['role']=='locked_test':
                item['prediction_status']='sealed_not_loaded'
            all_rows.append(item)
            if row['role']==ROLE:
                assignments.append(dict(task=task, sample_id=row['sample_id'],group_id=row['group_id'],
                                        domain_id=row['domain_id'],inner_validation_fold=fold_map[row['group_id']],
                                        rule='validate on assigned fold; fit on the other two folds'))
        for role in roles:
            part = [r for r in rows if r['role']==role]
            inventory.append(dict(task=task,role=role,num_images=len(part),num_groups=len({r['group_id'] for r in part}),
                                  num_domains=len({r['domain_id'] for r in part})))
    plan = dict(version='round6-endpoint-inputs-v1', frozen_selection_sha256=uq.digest(cp.FROZEN),
                primary_pairings=frozen['primary_pairings'], split_seed=SEED,inner_folds=3,
                split_uses_outcome_values=False, risk_reselection_allowed=False,
                permitted_image_role=ROLE, locked_test_images_labels_loaded=False,
                runner_sha256=uq.digest(Path(__file__)),
                manifest_sha256={t:uq.digest(ROOT/f'data/splits/round6/{t}/role_manifest_seed6.csv') for t in uq.MODES},
                assignment_sha256=None, endpoint_extraction_status='pending separate measurement-rule audit',
                coverages=[50,70,90])
    uq.save_csv(OUT/'calibration_inner_fold_assignments.csv', assignments)
    plan['assignment_sha256']=uq.digest(OUT/'calibration_inner_fold_assignments.csv')
    path=OUT/'endpoint_input_plan.json'
    if path.exists():
        assert json.loads(path.read_text())['content']==plan, 'Refusing changed endpoint-input plan'
    else:
        uq.save_json(path,dict(prepared_unix=time.time(),content=plan))
    uq.save_csv(OUT/'role_inventory.csv',inventory)
    return frozen, all_rows


def dataset(task):
    common=dict(split_json=ROOT/f'data/splits/round6/{task}/five_role_seed6.json',split=ROLE,patch_size=None,training=False)
    if task=='segmentation':
        return CTCProcessedDataset(data_root=ROOT/'data/processed/segmentation/bbbc039_v1',**common)
    if task=='denoising':
        return FMDProcessedDataset(data_root=ROOT/'data/processed/denoising/fmd',input_level='raw',**common)
    return BioSRProcessedDataset(data_root=ROOT,index_csv=ROOT/'data/splits/round6/super_resolution/combined_sample_index.csv',**common)


def existing_rows(master):
    """Join previously evaluated validation/checkpoint, never locked-test caches."""
    for task in uq.MODES:
        exemplar=next(r for r in master if r['task']==task)
        config=exemplar['model_config']; pair=f'{exemplar["uncertainty_mode"]}__{exemplar["aggregation"]}'
        for role,root,sub,cache in [('val',cp.VAL,'validation_uq','validation_predictions'),
                                    ('task_risk_checkpoint',cp.OUT,'checkpoint_uq','checkpoint_predictions')]:
            values={r['sample_id']:r for r in cp.read_csv(root/sub/task/config/pair/'per_sample_metrics.csv')}
            for item in master:
                if item['task']==task and item['role']==role:
                    value=values[item['sample_id']]
                    assert (value['group_id'],value['domain_id'])==(item['group_id'],item['domain_id'])
                    item.update(risk_score=float(value['risk_score']), task_error=float(value['error']),
                                task_quality=float(value['quality']),prediction_status='available',
                                prediction_relpath=str((root/cache/task/config/f'{item["sample_id"]}.npz').relative_to(ROOT)))


def run(device,master,frozen):
    state=dict(started_unix=time.time(),finished=False,jobs={})
    for task in uq.MODES:
        items={r['sample_id']:r for r in master if r['task']==task and r['role']==ROLE}
        exemplar=next(iter(items.values())); config=exemplar['model_config']
        job=next(j for j in uq.JOBS if j[0]==task and uq.job_name(*j)==config)
        model=build_model(job[1],in_channels=1,out_channels=1,base_channels=32,depth=4,img_size=256).to(device)
        weight=ROOT/'round6结果/training'/task/config/'best_model.pt'
        assert uq.digest(weight)==frozen['validation_plan']['checkpoint_sha256'][f'{task}/{config}']
        model.load_state_dict(torch.load(weight,map_location=device,weights_only=True)); model.eval()
        ds=dataset(task); assert len(ds)==len(items)
        state['jobs'][task]=dict(status='running',completed_samples=0,total_samples=len(ds))
        uq.save_json(OUT/'calibration_prediction_status.json',state)
        metrics=[]
        for i in range(len(ds)):
            sample=ds[i]; sid=sample['id']; row=items[sid]
            path=OUT/'calibration_predictions'/task/config/f'{sid}.npz'
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():
                torch.manual_seed(10000+i)
                payload=uq.maps_for_sample(model,sample,task,device,False)
                temp=path.with_suffix('.tmp.npz'); np.savez_compressed(temp,**payload);temp.replace(path)
            with np.load(path) as data:
                pred,gt=data['pred'],data['gt']
                assert pred.shape==gt.shape==tuple(sample['inputs']['image'].shape[-2:])
                score=uq.aggregate(uq.MODULES[task],row['aggregation'],data[f'u__{row["uncertainty_mode"]}'],pred,task)
                quality=uq.dice_np(pred>=.5,gt>0) if task=='segmentation' else uq.psnr_np(pred,gt)
                error=1-quality if task=='segmentation' else uq.l1_np(pred,gt)
                assert np.isfinite([score,quality,error]).all()
            row.update(risk_score=score,task_error=error,task_quality=quality,prediction_status='available',prediction_relpath=str(path.relative_to(ROOT)))
            metrics.append(dict(sample_id=sid,group_id=row['group_id'],domain_id=row['domain_id'],risk_score=score,error=error,quality=quality))
            state['jobs'][task]['completed_samples']=i+1
            uq.save_json(OUT/'calibration_prediction_status.json',state)
            print(f'[CALIBRATION] {task} {i+1}/{len(ds)} {sid}',flush=True)
        uq.save_csv(OUT/'calibration_metrics'/task/'per_sample_metrics.csv',metrics)
        uq.save_csv(OUT/'calibration_metrics'/task/'per_group_metrics.csv',uq.grouped(metrics,'group_id'))
        state['jobs'][task]['status']='completed'
        uq.save_json(OUT/'calibration_prediction_status.json',state)
        del model
        if device=='mps': torch.mps.empty_cache()
    state.update(finished=True,finished_unix=time.time())
    uq.save_json(OUT/'calibration_prediction_status.json',state)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--device',default='cpu');parser.add_argument('--threads',type=int,default=8)
    args=parser.parse_args();torch.set_num_threads(args.threads)
    frozen,master=prepare();existing_rows(master)
    if not args.prepare_only: run(args.device,master,frozen)
    assert uq.digest(cp.FROZEN)==master[0]['frozen_selection_sha256']
    assert all(r['prediction_status']=='sealed_not_loaded' and r['risk_score']=='' for r in master if r['role']=='locked_test')
    uq.save_csv(OUT/'unified_sample_master.csv',master)
    uq.save_json(OUT/'input_audit.json',dict(rows=len(master),unique_rows=len({r['row_id'] for r in master}),
                 frozen_risk_unchanged=True,roles_group_disjoint=True,folds_group_disjoint=True,
                 calibration_predictions_complete=all(r['prediction_status']=='available' for r in master if r['role']==ROLE),
                 endpoint_labels_extracted=False,adapter_fitted=False,locked_test_images_labels_loaded=False))
    print('[DONE] endpoint inputs prepared; locked-test untouched',flush=True)


if __name__=='__main__': main()
