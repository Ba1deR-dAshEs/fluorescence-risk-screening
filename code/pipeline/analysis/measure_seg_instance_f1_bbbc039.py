#!/usr/bin/env python3
"""Measure 1 - one-to-one instance F1 on existing BBBC039 calibration outputs.

This is a new endpoint measurement, not a change to the frozen predictor,
uncertainty map, task-risk definition, or previous endpoint files.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import measure_round6_calibration_endpoints as previous
from analysis.dataset_prep import audit_seg_endpoint_expansion as io

OUT=ROOT/'round6结果/endpoint_stage/seg_instance_f1_bbbc039_v1'
ORIGINAL=ROOT/'round6结果/endpoint_stage/endpoint_measurements/calibration_sample_endpoints.csv'
FROZEN=ROOT/'round6结果/task_risk_checkpoint_sweep/validation_frozen_selection.json'
IOU_THRESHOLD=.5


def predicted_instances(probability):
    mask=probability>=previous.PARAMS['seg_threshold']
    components,_=previous.ndimage.label(mask,np.ones((3,3)))
    sizes=np.bincount(components.ravel())
    keep=sizes>=previous.PARAMS['seg_min_area'];keep[0]=False
    cleaned=keep[components]
    distance=previous.ndimage.distance_transform_edt(cleaned)
    peaks=previous.peak_local_max(distance,
                                  min_distance=previous.PARAMS['seg_peak_min_distance'],
                                  labels=cleaned.astype(np.uint8),exclude_border=False)
    markers=np.zeros(mask.shape,np.int32)
    for i,point in enumerate(peaks,1):markers[tuple(point)]=i
    return previous.watershed(-distance,markers,mask=cleaned)


def instance_metrics(predicted,reference):
    assert predicted.shape==reference.shape
    gt_ids,gt_sizes=np.unique(reference[reference>0],return_counts=True)
    pred_ids,pred_sizes=np.unique(predicted[predicted>0],return_counts=True)
    g,p=len(gt_ids),len(pred_ids)
    if not g:return None
    if not p:
        tp=0
    else:
        overlap=(reference>0)&(predicted>0)
        gi=np.searchsorted(gt_ids,reference[overlap])
        pi=np.searchsorted(pred_ids,predicted[overlap])
        intersections=np.bincount(gi*p+pi,minlength=g*p).reshape(g,p)
        unions=gt_sizes[:,None]+pred_sizes[None,:]-intersections
        iou=np.divide(intersections,unions,out=np.zeros((g,p),float),where=unions>0)
        allowed=iou>=IOU_THRESHOLD
        # Each valid edge outweighs all IoU tie-breaking, maximizing the
        # number of one-to-one matches before their total IoU.
        utility=allowed*(1000+iou)
        gi_match,pi_match=linear_sum_assignment(-utility)
        tp=int(allowed[gi_match,pi_match].sum())
    precision=tp/p if p else 0.
    recall=tp/g
    f1=2*tp/(g+p)
    return dict(gt_instances=g,pred_instances=p,matched_instances=tp,
                false_positive_instances=p-tp,false_negative_instances=g-tp,
                instance_precision=float(precision),instance_recall=float(recall),
                instance_f1=float(f1),instance_f1_error=float(1-f1),
                instance_recall_error=float(1-recall))


def self_test():
    g=np.zeros((8,8),int);g[1:3,1:3]=7;g[5:7,5:7]=13
    perfect=g.copy();r=instance_metrics(perfect,g)
    assert r['matched_instances']==2 and r['instance_f1_error']==0
    missing=perfect.copy();missing[5:7,5:7]=0;r=instance_metrics(missing,g)
    assert r['matched_instances']==1 and np.isclose(r['instance_f1_error'],1/3)
    spurious=perfect.copy();spurious[1:3,5:7]=21;r=instance_metrics(spurious,g)
    assert r['matched_instances']==2 and np.isclose(r['instance_f1_error'],.2)
    one_pixel=np.zeros_like(g);one_pixel[1,1]=1;r=instance_metrics(one_pixel,g)
    assert r['matched_instances']==0 and r['instance_f1_error']==1


def main():
    self_test()
    source=[r for r in io.csvread(ORIGINAL) if r['task']=='segmentation' and r['measurement_status']=='valid']
    assert len(source)==29 and all(r['role']=='endpoint_calibration' for r in source)
    source=sorted(source,key=lambda r:r['row_id'])
    plan=dict(version='seg-instance-f1-bbbc039-calibration-v1',
              prediction_rule='same threshold, min area, watershed peak distance as original round6 endpoint measurement',
              matching='one-to-one maximum-cardinality bipartite match of predicted watershed instances to GT instances; IoU >= 0.5; IoU tie break',
              endpoint='1 - 2TP/(number of predicted instances + number of GT instances)',
              complete_miss_retained_as_diagnostic=True,
              bbbc039_calibration_images=29,s_biad634_used=False,
              calibration_only=True,locked_test_loaded=False,
              original_measurement_sha256=io.sha(ORIGINAL),
              original_measurement_runner_sha256=io.sha(Path(previous.__file__)),
              frozen_task_risk_sha256=io.sha(FROZEN),
              runner_sha256=io.sha(Path(__file__)),
              prediction_sha256={r['row_id']:io.sha(ROOT/r['prediction_relpath']) for r in source})
    OUT.mkdir(parents=True,exist_ok=True)
    freeze=OUT/'measurement_protocol.json'
    if freeze.exists():assert json.loads(freeze.read_text())==plan
    else:io.savejson(freeze,plan)
    measured=[]
    for r in source:
        with np.load(ROOT/r['prediction_relpath']) as data:
            labels=predicted_instances(data['pred'].astype(float))
            metrics=instance_metrics(labels,data['gt_instances'])
        assert metrics is not None
        assert metrics['gt_instances']==int(float(r['object_count_ref']))
        assert metrics['pred_instances']==int(float(r['object_count_pred']))
        measured.append(dict(row_id=r['row_id'],sample_id=r['sample_id'],group_id=r['group_id'],
                             domain_id=r['domain_id'],inner_validation_fold=r['inner_validation_fold'],
                             risk_score=r['risk_score'],complete_object_miss_rate=r['complete_object_miss_rate'],
                             object_count_rel_error=r['object_count_rel_error'],
                             prediction_relpath=r['prediction_relpath'],**metrics))
    io.savecsv(OUT/'calibration_instance_f1.csv',measured)
    values=np.array([r['instance_f1_error'] for r in measured])
    io.savejson(OUT/'measurement_status.json',dict(finished=True,images=len(measured),
                nonzero_images=int(np.sum(values>0)),mean_error=float(values.mean()),
                median_error=float(np.median(values)),min_error=float(values.min()),
                max_error=float(values.max()),s_biad634_used=False,
                prediction_counts_match_previous=True,locked_test_loaded=False))
    print('[MEASURED]',len(measured),'nonzero',int(np.sum(values>0)),
          'median',round(float(np.median(values)),4),flush=True)


if __name__=='__main__':main()
