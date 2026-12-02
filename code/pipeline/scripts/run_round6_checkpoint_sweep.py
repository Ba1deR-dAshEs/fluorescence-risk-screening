#!/usr/bin/env python3
"""Freeze validation-selected pipelines, then evaluate ALL checkpoint controls.

Expanded definitions use separate output directories. Historical frozen results
are not overwritten. Only task_risk_checkpoint is read during evaluation.
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
import time
from itertools import product
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_round6_uq_sweep as uq
from datasets.processed_datasets import CTCProcessedDataset, FMDProcessedDataset, BioSRProcessedDataset
from model_factory import build_model

VAL = ROOT / 'round6结果/uq_sweep_den_expanded'
OUT = ROOT / 'round6结果/task_risk_checkpoint_sweep_den_expanded'
FROZEN = OUT / 'validation_frozen_selection.json'
ROLE = 'task_risk_checkpoint'


def planned_jobs(plan):
    return [j for j in uq.JOBS if f'{j[0]}/{uq.job_name(*j)}' in plan['checkpoint_sha256']]


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def candidate_key(r):
    return '|'.join(str(r[k]) for k in ('task', 'model_config', 'uncertainty_mode', 'risk_mode'))


def select(pool):
    top = max(float(r['quality_at_70']) for r in pool)
    tied = [r for r in pool if abs(float(r['quality_at_70'])-top) <= 1e-9]
    winner = min(tied, key=lambda r: (float(r['normalized_aurc_20_100']), -float(r['spearman']), candidate_key(r)))
    if winner['task'] == 'segmentation':
        equivalent = [r for r in tied if r['model_config']==winner['model_config'] and r['risk_mode']==winner['risk_mode'] and r['uncertainty_mode']=='prob_var' and abs(float(r['normalized_aurc_20_100'])-float(winner['normalized_aurc_20_100'])) <= 1e-9 and abs(float(r['spearman'])-float(winner['spearman'])) <= 1e-9]
        if equivalent:
            winner = equivalent[0]
    return winner


def validate_provenance():
    plan = json.loads((VAL / 'uq_sweep_plan.json').read_text())
    state = json.loads((VAL / 'uq_sweep_status.json').read_text())
    if not state.get('finished') or len(state['jobs']) != plan['job_count']:
        raise RuntimeError('Validation sweep incomplete')
    assert uq.digest(ROOT / 'scripts/run_round6_uq_sweep.py') == plan['runner_sha256']
    for task in uq.MODES:
        assert uq.digest(ROOT / f'risk_defs/{task}_risk_defs.py') == plan['definitions_sha256'][task]
        split_path = ROOT / f'data/splits/round6/{task}/five_role_seed6.json'
        assert uq.digest(split_path) == plan['split_sha256'][task]
        split = json.loads(split_path.read_text())
        roles = ('train', 'val', ROLE, 'endpoint_calibration', 'locked_test')
        for i, a in enumerate(roles):
            for b in roles[i+1:]:
                assert not set(split[a]) & set(split[b]), (task, a, b)
        metadata = read_csv(ROOT / f'data/splits/round6/{task}/role_manifest_seed6.csv')
        for i,a in enumerate(roles):
            groups_a = {r['group_id'] for r in metadata if r['role']==a}
            for b in roles[i+1:]:
                assert not groups_a & {r['group_id'] for r in metadata if r['role']==b}, (task, a, b, 'group leakage')
    for task, model, lr in planned_jobs(plan):
        key = f'{task}/{uq.job_name(task,model,lr)}'
        assert uq.digest(uq.TRAINING_ROOT / key / 'best_model.pt') == plan['checkpoint_sha256'][key]
    return plan


def freeze():
    plan = validate_provenance()
    rows = read_csv(VAL / 'all_candidate_summary.csv')
    eligible = [r for r in rows if r['valid_ranking']=='True']
    primary = [select([r for r in eligible if r['task']==task]) for task in sorted({r['task'] for r in eligible})]
    candidates = {}
    per_model = []
    for task, model, lr in planned_jobs(plan):
        config = uq.job_name(task,model,lr)
        pool = [r for r in eligible if r['task']==task and r['model_config']==config]
        if pool:
            per_model.append(select(pool))
    for r in rows:
        item = dict(r)
        item['validation_thresholds'] = {}
        if r['status'] != 'n/a':
            table = read_csv(VAL / 'validation_uq' / r['task'] / r['model_config'] / f'{r["uncertainty_mode"]}__{r["risk_mode"]}' / 'per_group_metrics.csv')
            risk = np.asarray([float(v['risk_score']) for v in table])
            error = np.asarray([float(v['error']) for v in table])
            for coverage in (50,70,90):
                count = max(1, int(round(len(risk)*coverage/100)))
                accepted = np.argsort(risk, kind='stable')[:count]
                item['validation_thresholds'][str(coverage)] = float(risk[accepted].max())
            item['validation_error_q75'] = float(np.quantile(error, .75))
            item['validation_group_table_sha256'] = uq.digest(VAL / 'validation_uq' / r['task'] / r['model_config'] / f'{r["uncertainty_mode"]}__{r["risk_mode"]}' / 'per_group_metrics.csv')
        candidates[candidate_key(r)] = item
    content = dict(protocol='round6-checkpoint-all-controls-v1', selection_data='val only', joint_selection=True, selection_primary='maximum grouped validation accepted Dice/PSNR at nominal 70% coverage', tie_policy='quality tolerance 1e-9, then minimum nAURC 20-100%, then maximum Spearman; exactly equivalent SEG entropy/prob_var retains prob_var', primary_pairings=[candidate_key(r) for r in primary], per_model_validation_winners=[candidate_key(r) for r in per_model], candidates=candidates, validation_summary_sha256=uq.digest(VAL / 'all_candidate_summary.csv'), validation_plan_sha256=uq.digest(VAL / 'uq_sweep_plan.json'), validation_plan=plan, role_manifest_sha256={t:uq.digest(ROOT/f'data/splits/round6/{t}/role_manifest_seed6.csv') for t in uq.MODES}, forbidden_roles=['endpoint_calibration','locked_test'], checkpoint_reselection_allowed=False, primary_coverage=70, sensitivity_coverages=[50,90], bootstrap_repetitions=2000, bootstrap_seed=6001)
    if FROZEN.exists():
        existing = json.loads(FROZEN.read_text())
        assert existing['content'] == content, 'Existing freeze differs; will not overwrite'
    else:
        uq.save_json(FROZEN, dict(frozen_unix=time.time(), content=content))
        uq.save_csv(OUT / 'validation_frozen_primary_pairings.csv', primary)
    for r in primary:
        print(f'[FROZEN] {candidate_key(r)} quality70={r["quality_at_70"]}', flush=True)


def dataset(task):
    common = dict(split_json=ROOT / f'data/splits/round6/{task}/five_role_seed6.json', split=ROLE, patch_size=None, training=False)
    if task == 'segmentation':
        return CTCProcessedDataset(data_root=ROOT/'data/processed/segmentation/bbbc039_v1', **common)
    if task == 'denoising':
        return FMDProcessedDataset(data_root=ROOT/'data/processed/denoising/fmd', input_level='raw', **common)
    return BioSRProcessedDataset(data_root=ROOT, index_csv=ROOT/'data/splits/round6/super_resolution/combined_sample_index.csv', **common)


def transferred_metrics(groups, validation):
    risk = np.asarray([r['risk_score'] for r in groups])
    error = np.asarray([r['error'] for r in groups])
    quality = np.asarray([r['quality'] for r in groups])
    result = {}
    for coverage in (50,70,90):
        threshold = validation['validation_thresholds'][str(coverage)]
        accepted = risk <= threshold
        n = int(accepted.sum())
        selective_error = float(error[accepted].mean()) if n else None
        result.update({f'validation_threshold_{coverage}':threshold, f'transferred_count_{coverage}':n, f'transferred_coverage_{coverage}':float(accepted.mean()), f'transferred_quality_{coverage}':float(quality[accepted].mean()) if n else None, f'transferred_error_{coverage}':selective_error, f'transferred_error_reduction_{coverage}':1-selective_error/float(error.mean()) if n and error.mean()>0 else None, f'transferred_false_confidence_rate_{coverage}':float(np.mean(error[accepted]>=validation['validation_error_q75'])) if n else None})
    return result


def process(task, model_name, lr, device, state, frozen, roles):
    config = uq.job_name(task,model_name,lr)
    job = f'{task}/{config}'
    ds = dataset(task)
    model = build_model(model_name,in_channels=1,out_channels=1,base_channels=32,depth=4,img_size=256).to(device)
    model.load_state_dict(torch.load(uq.TRAINING_ROOT/job/'best_model.pt',map_location=device,weights_only=True))
    model.eval()
    active = any(isinstance(m,(torch.nn.Dropout,torch.nn.Dropout2d,torch.nn.Dropout3d)) and m.p>0 for m in model.modules())
    cache = OUT / 'checkpoint_predictions' / job
    cache.mkdir(parents=True,exist_ok=True)
    tables = {p:[] for p in product(*uq.MODES[task])}
    state['jobs'][job]=dict(status='running',total_samples=len(ds),completed_samples=0,dropout_active=active,started_unix=time.time())
    uq.save_json(OUT/'checkpoint_sweep_status.json',state)
    for i in range(len(ds)):
        sample = ds[i]
        sid = sample['id']
        role = roles[sid]
        assert role['role']==ROLE, f'Wrong role blocked: {sid}'
        path = cache / f'{sid}.npz'
        if path.exists():
            with np.load(path) as obj:
                payload={k:obj[k] for k in obj.files}
            uq.validate_cache(payload, task)
        else:
            torch.manual_seed(10000+i)
            payload=uq.maps_for_sample(model,sample,task,device,active)
            tmp=path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,**payload)
            tmp.replace(path)
        pred,gt=payload['pred'],payload['gt']
        quality=uq.dice_np(pred>=.5,gt>0) if task=='segmentation' else uq.psnr_np(pred,gt)
        error=1-quality if task=='segmentation' else uq.l1_np(pred,gt)
        for (u,risk),table in tables.items():
            if f'u__{u}' not in payload:
                continue
            score=uq.aggregate(uq.MODULES[task],risk,payload[f'u__{u}'],pred,task)
            assert np.isfinite(score)
            table.append(dict(sample_id=sid,group_id=role['group_id'],domain_id=role['domain_id'],risk_score=score,error=error,quality=quality))
        state['jobs'][job].update(completed_samples=i+1,last_update_unix=time.time())
        uq.save_json(OUT/'checkpoint_sweep_status.json',state)
        print(f'[SAMPLE] {job} {i+1}/{len(ds)} {sid}',flush=True)
    summaries,domains=[],[]
    for (u,risk),rows in tables.items():
        common=dict(task=task,model_config=config,uncertainty_mode=u,risk_mode=risk)
        key=candidate_key(common)
        val=frozen['candidates'][key]
        result=OUT/'checkpoint_uq'/job/f'{u}__{risk}'
        flags=dict(is_frozen_primary=key in frozen['primary_pairings'],is_validation_model_winner=key in frozen['per_model_validation_winners'],validation_status=val['status'],validation_quality_at_70=val.get('quality_at_70'),validation_normalized_aurc_20_100=val.get('normalized_aurc_20_100'))
        if not rows:
            entry=dict(common,**flags,status='n/a',reason='no active Dropout',valid_ranking=False)
        else:
            groups=uq.grouped(rows,'group_id')
            metrics=uq.statistics(groups)
            entry=dict(common,**flags,status='completed' if metrics['valid_ranking'] else 'degenerate',num_images=len(rows),**metrics,**transferred_metrics(groups,val))
            dmetrics=[]
            for domain in sorted({r['domain_id'] for r in groups}):
                dg=[r for r in groups if r['domain_id']==domain]
                dm=uq.statistics(dg)
                domains.append(dict(common,domain_id=domain,**flags,**dm,**transferred_metrics(dg,val)))
                if dm['valid_ranking']:
                    dmetrics.append(dm)
            entry['valid_domains']=len(dmetrics)
            entry['macro_domain_normalized_aurc_20_100']=float(np.mean([m['normalized_aurc_20_100'] for m in dmetrics])) if dmetrics else None
            entry['worst_domain_normalized_aurc_20_100']=float(max(m['normalized_aurc_20_100'] for m in dmetrics)) if dmetrics else None
            uq.save_csv(result/'per_sample_metrics.csv',rows)
            uq.save_csv(result/'per_group_metrics.csv',groups)
        uq.save_json(result/'summary.json',entry)
        summaries.append(entry)
    uq.save_csv(OUT/'checkpoint_uq'/job/'candidate_summary.csv',summaries)
    uq.save_csv(OUT/'checkpoint_uq'/job/'domain_summary.csv',domains)
    state['jobs'][job].update(status='completed',candidate_count=len(tables),finished_unix=time.time())
    uq.save_json(OUT/'checkpoint_sweep_status.json',state)
    del model
    if device=='mps':
        torch.mps.empty_cache()
    print(f'[DONE] {job} combinations={len(tables)}',flush=True)


def bootstrap_primary(row,frozen):
    table=read_csv(OUT/'checkpoint_uq'/row['task']/row['model_config']/f'{row["uncertainty_mode"]}__{row["risk_mode"]}'/'per_group_metrics.csv')
    risk=np.asarray([float(r['risk_score']) for r in table])
    error=np.asarray([float(r['error']) for r in table])
    quality=np.asarray([float(r['quality']) for r in table])
    rng=np.random.default_rng(frozen['bootstrap_seed'])
    gains,reductions=[],[]
    count=max(1,int(round(.7*len(table))))
    for _ in range(frozen['bootstrap_repetitions']):
        ids=rng.integers(0,len(table),len(table))
        selected=np.argsort(risk[ids],kind='stable')[:count]
        gains.append(float(quality[ids][selected].mean()-quality[ids].mean()))
        if error[ids].mean()>0:
            reductions.append(float(1-error[ids][selected].mean()/error[ids].mean()))
    return dict(quality_gain_at_70=float(row['quality_at_70'])-float(row['full_quality']),quality_gain_at_70_ci_low=float(np.quantile(gains,.025)),quality_gain_at_70_ci_high=float(np.quantile(gains,.975)),error_reduction_at_70_ci_low=float(np.quantile(reductions,.025)) if reductions else None,error_reduction_at_70_ci_high=float(np.quantile(reductions,.975)) if reductions else None)


def finalize(state,frozen):
    rows=[]
    domains=[]
    for path in sorted((OUT/'checkpoint_uq').glob('*/*/candidate_summary.csv')):
        rows.extend(read_csv(path))
    for path in sorted((OUT/'checkpoint_uq').glob('*/*/domain_summary.csv')):
        domains.extend(read_csv(path))
    uq.save_csv(OUT/'all_checkpoint_candidate_summary.csv',rows)
    uq.save_csv(OUT/'all_checkpoint_domain_summary.csv',domains)
    primary=[]
    for r in rows:
        if candidate_key(r) in frozen['primary_pairings'] and r['status']!='n/a':
            primary.append(dict(r,**bootstrap_primary(r,frozen)))
    uq.save_csv(OUT/'frozen_primary_checkpoint_results.csv',primary)
    uq.save_csv(OUT/'validation_model_winners_checkpoint_results.csv',[r for r in rows if candidate_key(r) in frozen['per_model_validation_winners']])
    uq.save_csv(OUT/'frozen_primary_checkpoint_domains.csv',[r for r in domains if candidate_key(r) in frozen['primary_pairings']])
    expected = frozen['validation_plan']
    state['finished']=len(state['jobs'])==expected['job_count'] and all(v['status']=='completed' for v in state['jobs'].values()) and len(rows)==expected['candidate_count']
    state['finished_unix']=time.time()
    uq.save_json(OUT/'checkpoint_sweep_status.json',state)
    print(f'[CHECKPOINT SWEEP FINISHED] complete={state["finished"]} candidates={len(rows)}',flush=True)
    if not state['finished']:
        raise SystemExit(1)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--freeze-only',action='store_true')
    parser.add_argument('--device',default='mps',choices=['cpu','mps','cuda'])
    parser.add_argument('--threads',type=int,default=8)
    args=parser.parse_args()
    if args.freeze_only:
        freeze()
        return
    if not FROZEN.exists():
        raise RuntimeError('Freeze validation selection before checkpoint inference')
    validation_plan = validate_provenance()
    frozen=json.loads(FROZEN.read_text())['content']
    assert uq.digest(VAL/'all_candidate_summary.csv')==frozen['validation_summary_sha256']
    torch.set_num_threads(args.threads)
    if args.device=='mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable; request GPU permission')
    roles={}
    for task in uq.MODES:
        path=ROOT/f'data/splits/round6/{task}/role_manifest_seed6.csv'
        assert uq.digest(path)==frozen['role_manifest_sha256'][task]
        for r in read_csv(path):
            if r['role']==ROLE:
                roles[r['sample_id']]=r
    plan=dict(role=ROLE,job_count=24,candidate_count=560,frozen_selection_sha256=uq.digest(FROZEN),runner_sha256=uq.digest(Path(__file__)),validation_runner_sha256=uq.digest(ROOT/'scripts/run_round6_uq_sweep.py'),checkpoint_reselection_allowed=False,params=uq.PARAMS,forbidden_roles=['endpoint_calibration','locked_test'],inference='same as validation: canonical identity, full FOV tiling, TTA 8/MC 8, derived map cache',comparison='all 560 controls; mark validation-selected primary separately; retrospective fixed coverage vs transferred validation thresholds separately')
    plan['job_count'] = validation_plan['job_count']
    plan['candidate_count'] = validation_plan['candidate_count']
    plan['comparison'] = 'all current validation candidates; selected primary remains frozen'
    path=OUT/'checkpoint_sweep_plan.json'
    if path.exists():
        assert json.loads(path.read_text())==plan,'Checkpoint plan changed'
    else:
        uq.save_json(path,plan)
    path=OUT/'checkpoint_sweep_status.json'
    state=json.loads(path.read_text()) if path.exists() else dict(jobs={})
    for task,model,lr in planned_jobs(validation_plan):
        key=f'{task}/{uq.job_name(task,model,lr)}'
        if state['jobs'].get(key,{}).get('status')=='completed':
            print(f'[SKIP] {key}',flush=True)
            continue
        try:
            process(task,model,lr,args.device,state,frozen,roles)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            state['jobs'][key]=dict(status='failed',reason=str(exc),finished_unix=time.time())
            uq.save_json(path,state)
    finalize(state,frozen)


if __name__=='__main__':
    main()
