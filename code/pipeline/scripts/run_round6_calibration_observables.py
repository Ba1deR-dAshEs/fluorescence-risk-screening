#!/usr/bin/env python3
"""Re-infer TTA on calibration inputs only, derive target-free observables."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_round6_uq_sweep as uq
from scripts import run_round6_checkpoint_sweep as cp
from scripts import prepare_round6_endpoint_stage as stage
from model_factory import build_model
from analysis.blind_external.seg_local_observables import extract_local_observables as seg_features
from analysis.blind_external.den_local_observables import extract_local_observables as den_features
from analysis.blind_external.sr_local_observables import extract_local_observables as sr_features

OUT=stage.OUT/'adapter_learning'
FEATURES={
 'segmentation':['boundary_uncertainty_mean','outside_probability_q99','outside_probability_top10',
                 'outside_blob_top10','threshold_area_cv','threshold_component_cv','local_unc_patch_q90','predicted_foreground_fraction'],
 'denoising':['roi_uncertainty_mean','strong_region_uncertainty_mean','local_residual_patch_q90',
              'local_gradient_residual_q90','tta_roi_mean_cv','tta_strong_area_cv','tta_integrated_cv','predicted_roi_background_contrast'],
 'super_resolution':['local_edge_unc_patch_q90','local_hf_tta_patch_q90','tta_skeleton_length_cv',
                     'tta_continuity_std','tta_foreground_disagreement','endpoint_local_uncertainty',
                     'predicted_local_gap_fraction','local_gradient_tta_patch_q90']}


def extract(task,payload):
    """Whitelist of model/input quantities; no target-derived field is accepted."""
    permitted={'input','prob','pred','uncertainty_map','tta_samples','pred_tta_mean'}
    assert set(payload)<=permitted
    if task=='segmentation':return seg_features(payload)
    if task=='denoising':return den_features(payload)
    return sr_features(payload)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',default='cpu');args=parser.parse_args()
    torch.set_num_threads(8)
    master=cp.read_csv(stage.OUT/'unified_sample_master.csv')
    rows=[r for r in master if r['role']==stage.ROLE]
    plan=dict(runner_sha256=uq.digest(Path(__file__)),frozen_risk_sha256=uq.digest(cp.FROZEN),features=FEATURES,
              role=stage.ROLE,gt_read=False,canonical_predictions_unchanged=True,
              tta_modes={t:uq.get_tta_modes(t) for t in ('denoising','super_resolution')},
              source_cache_sha256={r['row_id']:uq.digest(ROOT/r['prediction_relpath']) for r in rows})
    path=OUT/'observable_freeze.json'
    if path.exists():assert json.loads(path.read_text())==plan
    else:uq.save_json(path,plan)
    records=[];state=dict(finished=False,jobs={})
    for task in uq.MODES:
        part=[r for r in rows if r['task']==task];config=part[0]['model_config']
        model=None
        if task!='segmentation':
            job=next(j for j in uq.JOBS if j[0]==task and uq.job_name(*j)==config)
            model=build_model(job[1],in_channels=1,out_channels=1,base_channels=32,depth=4,img_size=256).to(args.device)
            model.load_state_dict(torch.load(ROOT/'round6结果/training'/task/config/'best_model.pt',map_location=args.device,weights_only=True));model.eval()
        state['jobs'][task]=dict(total=len(part),completed=0)
        for i,row in enumerate(part):
            # NPZ is lazy: read only these three arrays; never access gt/gt_instances.
            with np.load(ROOT/row['prediction_relpath']) as data:
                image=data['input'];pred=data['pred'];unc=data[f'u__{row["uncertainty_mode"]}']
            payload=dict(input=image,pred=(pred>=.5).astype(np.uint8) if task=='segmentation' else pred,
                         prob=pred,uncertainty_map=unc)
            if task!='segmentation':
                cache=OUT/'label_free_tta'/task/f'{row["sample_id"]}.npz'
                if cache.exists():
                    with np.load(cache) as data:tta=data['tta_samples']
                else:
                    tensor=torch.from_numpy(image.copy()).float().unsqueeze(0)
                    modes=uq.get_tta_modes(task)
                    identity=uq.stitched(model,tensor,args.device)
                    assert np.allclose(identity,pred,atol=1e-6,rtol=0),'Canonical prediction changed'
                    tta=np.stack([pred if i==0 else uq.stitched(model,tensor,args.device,mode) for i,mode in enumerate(modes)])
                    cache.parent.mkdir(parents=True,exist_ok=True)
                    tmp=cache.with_suffix('.tmp.npz');np.savez_compressed(tmp,tta_samples=tta);tmp.replace(cache)
                payload['tta_samples']=tta
                # Legacy key spelling only: use identity prediction, not TTA average.
                payload['pred_tta_mean']=pred
            values=extract(task,payload)
            selected={f:float(values[f]) for f in FEATURES[task]}
            assert np.isfinite(list(selected.values())).all()
            records.append(dict(task=task,row_id=row['row_id'],sample_id=row['sample_id'],group_id=row['group_id'],
                                domain_id=row['domain_id'],inner_validation_fold=row['inner_validation_fold'],
                                risk_score=row['risk_score'],**selected))
            state['jobs'][task]['completed']=i+1;uq.save_json(OUT/'observable_status.json',state)
            print(f'[OBSERVABLE] {task} {i+1}/{len(part)}',flush=True)
        del model
        if args.device=='mps':torch.mps.empty_cache()
    assert len(records)==158
    uq.save_csv(OUT/'calibration_label_free_observables.csv',records)
    state['finished']=True;uq.save_json(OUT/'observable_status.json',state)
    print('[DONE] calibration observables only; no GT or locked-test loaded')


if __name__=='__main__':main()
