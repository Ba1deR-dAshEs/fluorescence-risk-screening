#!/usr/bin/env python3
"""Freeze measurement rules using validation only; label calibration outcomes.

No adapter is fitted. No locked-test image, prediction or label is loaded.
GT-derived evaluation regions are NOT prediction-time observables.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage, stats

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/round6_endpoint_dependencies'))
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from skimage.morphology import skeletonize

sys.path.insert(0,str(ROOT))
from scripts import run_round6_uq_sweep as uq
from scripts import run_round6_checkpoint_sweep as cp
from scripts import prepare_round6_endpoint_stage as stage
from analysis.downstream_utility import analyze_downstream_biological_utility as base
from analysis.downstream_utility import analyze_extended_downstream_utility as ext

OUT=stage.OUT/'endpoint_measurements'
EPS=1e-8
PARAMS=dict(seg_threshold=.5,seg_min_area=4,seg_peak_min_distance=3,
            strong_threshold_rule='median validation-reference Otsu threshold per domain',
            ccp_log_sigma=2.0,ccp_peak_distance=3,ccp_response_quantile=.99,
            ccp_match_radius_px=4.0,ccp_min_size_matches=5,
            fwhm_profile_radius_px=8.0,fwhm_sample_step_px=.5,
            fwhm_min_profiles=10,fwhm_max_profiles=300,
            fwhm_min_retained_fraction=.5,fwhm_min_pca_coherence=.8,
            sr_filament_domains=['F-actin','Microtubules'],
            sr_exploratory_domains=['ER'],
            continuity_definition='absolute difference of largest skeleton component / total skeleton length',
            sr_foreground_rule='common fixed validation-derived intensity threshold',
            unit='normalized intensity and HR-grid pixels; no physical micrometre claim')
PRIMARY={
 'segmentation':['object_count_rel_error','complete_object_miss_rate'],
 'denoising':['roi_mean_intensity_rel_error','strong_signal_area_rel_error'],
 'super_resolution':['filament_continuity_abs_error','fwhm_rel_error','puncta_count_rel_error','puncta_size_rel_error']}


def rel(p,g,floor=EPS):return float(abs(p-g)/max(abs(g),floor))


def freeze(master):
    thresholds={}; responses={}
    for row in master:
        if row['role']!='val' or row['task']=='segmentation':continue
        key=row['task']+'|'+row['domain_id']
        with np.load(ROOT/row['prediction_relpath']) as data:
            gt=data['gt'].astype(float)
            thresholds.setdefault(key,[]).append(base.otsu_threshold(gt))
            if row['domain_id']=='CCPs':
                log=-ndimage.gaussian_laplace(gt,PARAMS['ccp_log_sigma'])*PARAMS['ccp_log_sigma']**2
                responses.setdefault(key,[]).append(float(np.quantile(log,PARAMS['ccp_response_quantile'])))
    content=dict(version='round6-endpoint-measurement-v1',params=PARAMS,primary=PRIMARY,
                 fixed_thresholds={k:float(np.median(v)) for k,v in thresholds.items()},
                 fixed_ccp_log_thresholds={k:float(np.median(v)) for k,v in responses.items()},
                 rule_calibration_role='val only; no endpoint-calibration outcome used to tune measurements',
                 frozen_risk_sha256=uq.digest(cp.FROZEN),runner_sha256=uq.digest(Path(__file__)),
                 validation_prediction_sha256={r['row_id']:uq.digest(ROOT/r['prediction_relpath']) for r in master if r['role']=='val'},
                 automatic_measurement_not_expert_verified=True, locked_test_loaded=False)
    path=OUT/'measurement_freeze.json'
    if path.exists():assert json.loads(path.read_text())==content,'Measurement freeze changed; do not silently replace'
    else:uq.save_json(path,content)
    return content


def segmentation(pred,instances):
    mask=pred>=PARAMS['seg_threshold']
    components,n=ndimage.label(mask,np.ones((3,3)))
    sizes=np.bincount(components.ravel());keep=sizes>=PARAMS['seg_min_area'];keep[0]=False
    cleaned=keep[components]
    distance=ndimage.distance_transform_edt(cleaned)
    peaks=peak_local_max(distance,min_distance=PARAMS['seg_peak_min_distance'],labels=cleaned.astype(np.uint8),exclude_border=False)
    markers=np.zeros(mask.shape,np.int32)
    for i,point in enumerate(peaks,1):markers[tuple(point)]=i
    labels=watershed(-distance,markers,mask=cleaned)
    pids,psizes=np.unique(labels[labels>0],return_counts=True)
    gids,gsizes=np.unique(instances[instances>0],return_counts=True)
    if not len(gids):return {},'no_reference_instances'
    missed=sum(not mask[instances==i].any() for i in gids)
    overlaps=np.bincount(instances[mask].ravel(),minlength=int(instances.max())+1)
    recall=np.array([overlaps[i]/s for i,s in zip(gids,gsizes)])
    return dict(object_count_pred=len(pids),object_count_ref=len(gids),
                object_count_rel_error=rel(len(pids),len(gids),1),
                complete_object_miss_rate=float(missed/len(gids)),
                low_coverage_instance_rate=float(np.mean(recall<.5)),
                foreground_area_rel_error=rel(mask.sum(),gsizes.sum(),1),
                mean_object_area_rel_error=rel(psizes.mean() if len(psizes) else 0,gsizes.mean(),1)), 'valid'


def denoising(pred,gt,threshold):
    roi=gt>threshold; background=~roi
    if not roi.any() or not background.any():return {},'reference_roi_or_background_empty'
    pm,gm=float(pred[roi].mean()),float(gt[roi].mean())
    pb,gb=float(pred[background].mean()),float(gt[background].mean())
    return dict(roi_mean_intensity_rel_error=rel(pm,gm),
                strong_signal_area_rel_error=rel((pred>threshold).sum(),roi.sum(),1),
                integrated_fluorescence_rel_error=rel(pred.sum(),gt.sum()),
                background_corrected_sbr_rel_error=rel((pm-pb)/max(abs(pb),EPS),(gm-gb)/max(abs(gb),EPS)),
                roi_fraction=float(roi.mean()),roi_threshold=threshold,
                roi_mean_intensity_pred=pm,roi_mean_intensity_ref=gm),'valid'


def profile_width(values):
    # Background-adjusted half maximum; require both crossings, never zero-fill.
    t=np.arange(-8,8.01,.5)
    background=float(np.median(np.r_[values[:4],values[-4:]]))
    signal=values-background
    center=int(np.argmax(signal[12:21]))+12
    amplitude=float(signal[center])
    if amplitude<=EPS:return None
    half=amplitude/2
    left=center;right=center
    while left>0 and signal[left]>half:left-=1
    while right<len(signal)-1 and signal[right]>half:right+=1
    if left==0 or right==len(signal)-1:return None
    xl=t[left]+.5*(half-signal[left])/max(signal[left+1]-signal[left],EPS)
    xr=t[right-1]+.5*(signal[right-1]-half)/max(signal[right-1]-signal[right],EPS)
    width=float(xr-xl)
    return width if 0<width<=16 else None


def fwhm(pred,gt,ref_skeleton):
    points=np.argwhere(ref_skeleton);h,w=gt.shape
    points=points[(points[:,0]>=9)&(points[:,0]<h-9)&(points[:,1]>=9)&(points[:,1]<w-9)]
    if len(points)>PARAMS['fwhm_max_profiles']:
        points=points[np.linspace(0,len(points)-1,PARAMS['fwhm_max_profiles']).astype(int)]
    gwidth=[];pwidth=[];eligible=0
    offsets=np.arange(-8,8.01,.5)
    for y,x in points:
        local=np.argwhere(ref_skeleton[y-3:y+4,x-3:x+4]).astype(float)-3
        if len(local)<5:continue
        eigen,vectors=np.linalg.eigh(np.cov(local.T))
        if eigen[-1]/max(eigen.sum(),EPS)<PARAMS['fwhm_min_pca_coherence']:continue
        normal=vectors[:,0]
        coords=np.array([y+offsets*normal[0],x+offsets*normal[1]])
        gw=profile_width(ndimage.map_coordinates(gt,coords,order=1,mode='nearest'))
        if gw is None:continue
        eligible+=1
        pw=profile_width(ndimage.map_coordinates(pred,coords,order=1,mode='nearest'))
        if pw is not None:gwidth.append(gw);pwidth.append(pw)
    fraction=len(gwidth)/max(eligible,1)
    result=dict(fwhm_reference_profiles=eligible,fwhm_matched_profiles=len(gwidth),fwhm_retained_fraction=fraction)
    if len(gwidth)<PARAMS['fwhm_min_profiles'] or fraction<PARAMS['fwhm_min_retained_fraction']:
        return dict(result,fwhm_status='insufficient_valid_profiles')
    return dict(result,fwhm_status='valid',fwhm_ref_px=float(np.median(gwidth)),
                fwhm_pred_px=float(np.median(pwidth)),
                fwhm_rel_error=float(np.median(np.abs(np.array(pwidth)-gwidth)/np.maximum(gwidth,EPS))))


def filament(pred,gt,threshold):
    pm,gm=pred>threshold,gt>threshold
    ps,gs=skeletonize(pm),skeletonize(gm)
    if not gs.any():return {},'no_reference_skeleton'
    out=dict(filament_continuity_abs_error=abs(ext.filament_continuity(ps)-ext.filament_continuity(gs)),
             skeleton_length_rel_error=rel(ps.sum(),gs.sum(),1),
             branch_count_rel_error=rel(ext.skeleton_branch_count(ps),ext.skeleton_branch_count(gs),1),
             endpoint_count_rel_error=rel(ext.skeleton_endpoint_count(ps),ext.skeleton_endpoint_count(gs),1),
             high_frequency_energy_rel_error=rel(ext.high_frequency_energy_fraction(pred),ext.high_frequency_energy_fraction(gt)),
             foreground_threshold=threshold)
    out.update(fwhm(pred,gt,gs))
    return out,'valid'


def puncta(pred,gt,threshold,response_threshold):
    def detect(image):
        response=-ndimage.gaussian_laplace(image,PARAMS['ccp_log_sigma'])*PARAMS['ccp_log_sigma']**2
        return peak_local_max(response,min_distance=PARAMS['ccp_peak_distance'],threshold_abs=response_threshold,exclude_border=8)
    gp,pp=detect(gt),detect(pred)
    if not len(gp):return {},'no_reference_puncta'
    pairs=[]
    if len(pp):
        dist=np.linalg.norm(gp[:,None,:]-pp[None,:,:],axis=2)
        candidates=sorted((dist[i,j],i,j) for i,j in zip(*np.where(dist<=PARAMS['ccp_match_radius_px'])))
        gi,pi=set(),set()
        for _,i,j in candidates:
            if i not in gi and j not in pi:pairs.append((i,j));gi.add(i);pi.add(j)
    def diameter(image,point):
        y,x=point;mask=image[y-4:y+5,x-4:x+5]>threshold
        labels,_=ndimage.label(mask,np.ones((3,3)))
        label=labels[4,4]
        return float(2*np.sqrt((labels==label).sum()/np.pi)) if label else None
    sizes=[]
    for i,j in pairs:
        g,p=diameter(gt,gp[i]),diameter(pred,pp[j])
        if g is not None and p is not None:sizes.append(rel(p,g))
    out=dict(puncta_count_rel_error=rel(len(pp),len(gp),1),puncta_miss_rate=1-len(pairs)/len(gp),
             puncta_false_discovery_rate=1-len(pairs)/len(pp) if len(pp) else '',
             puncta_reference_count=len(gp),puncta_predicted_count=len(pp),puncta_matched_count=len(pairs),
             puncta_size_matches=len(sizes),puncta_size_status='valid' if len(sizes)>=PARAMS['ccp_min_size_matches'] else 'insufficient_matches')
    if len(sizes)>=PARAMS['ccp_min_size_matches']:out['puncta_size_rel_error']=float(np.median(sizes))
    return out,'valid'


def summarize(rows):
    summaries=[];group_rows=[]
    endpoints=sorted({k for row in rows for k in row if (k.endswith('_error') or k.endswith('_rate')) and k!='task_error'})
    for task in uq.MODES:
        data=[r for r in rows if r['task']==task]
        for endpoint in endpoints:
            eligible=[r for r in data if endpoint in r and r[endpoint]!='' and np.isfinite(float(r[endpoint]))]
            if not eligible:continue
            scopes=['all']+sorted({r['domain_id'] for r in eligible})
            for scope in scopes:
                part=[r for r in eligible if scope=='all' or r['domain_id']==scope]
                if scope=='all' and task=='super_resolution' and not endpoint.startswith('puncta_'):
                    part=[r for r in part if r['domain_id'] in PARAMS['sr_filament_domains']]
                if not part:continue
                # CCP and filament endpoints never coexist under the same key.
                groups=[]
                for group in sorted({r['group_id'] for r in part}):
                    members=[r for r in part if r['group_id']==group]
                    groups.append(dict(task=task,scope=scope,endpoint=endpoint,group_id=group,
                                       domain_id=members[0]['domain_id'],inner_validation_fold=members[0]['inner_validation_fold'],
                                       risk_score=float(np.mean([float(r['risk_score']) for r in members])),
                                       endpoint_error=float(np.mean([float(r[endpoint]) for r in members])),members=len(members)))
                group_rows.extend(groups)
                errors=np.array([r['endpoint_error'] for r in groups]);risk=np.array([r['risk_score'] for r in groups])
                rho=float(stats.spearmanr(risk,errors).statistic) if len(groups)>=3 and np.std(errors)>EPS and np.std(risk)>EPS else None
                for coverage in (50,70,90):
                    n=max(1,int(round(len(groups)*coverage/100)));selected=np.argsort(risk,kind='stable')[:n]
                    full=float(errors.mean());accepted=float(errors[selected].mean())
                    summaries.append(dict(task=task,scope=scope,endpoint=endpoint,primary_endpoint=endpoint in PRIMARY[task],
                                          num_groups=len(groups),nominal_coverage=coverage,accepted_groups=n,actual_coverage=n/len(groups),
                                          full_endpoint_error=full,accepted_endpoint_error=accepted,
                                          absolute_error_reduction=full-accepted,relative_error_reduction=1-accepted/full if full>EPS else None,
                                          risk_endpoint_spearman=rho,
                                          scope_definition='F-actin + Microtubules; ER excluded' if task=='super_resolution' and scope=='all' and not endpoint.startswith('puncta_') else scope,
                                          evidence_role='calibration_descriptive_only_not_final_test',adapter_fitted=False))
    return summaries,group_rows


def main():
    audit=json.loads((stage.OUT/'independent_input_audit.json').read_text());assert audit['all_checks_passed']
    master=cp.read_csv(stage.OUT/'unified_sample_master.csv');rules=freeze(master)
    rows=[]
    for row in master:
        if row['role']!=stage.ROLE:continue
        task=row['task'];domain=row['domain_id'];key=task+'|'+domain
        with np.load(ROOT/row['prediction_relpath']) as data:
            pred,gt=data['pred'].astype(float),data['gt'].astype(float)
            if task=='segmentation':values,status=segmentation(pred,data['gt_instances'])
            elif task=='denoising':values,status=denoising(pred,gt,rules['fixed_thresholds'][key])
            elif domain=='CCPs':values,status=puncta(pred,gt,rules['fixed_thresholds'][key],rules['fixed_ccp_log_thresholds'][key])
            else:values,status=filament(pred,gt,rules['fixed_thresholds'][key])
        item=dict(row,measurement_status=status,measurement_evidence='automatic_reference_proxy_not_expert_verified',
                  structure_evidence='ER_exploratory' if domain=='ER' and task=='super_resolution' else 'main',**values)
        item['endpoint_status']='measured_with_explicit_validity_flags'
        rows.append(item)
    summaries,groups=summarize(rows)
    uq.save_csv(OUT/'calibration_sample_endpoints.csv',rows)
    uq.save_csv(OUT/'calibration_group_endpoints.csv',groups)
    uq.save_csv(OUT/'frozen_risk_endpoint_baseline.csv',summaries)
    uq.save_json(OUT/'measurement_audit.json',dict(calibration_images=len(rows),expected_calibration_images=158,
                 calibration_only=all(r['role']==stage.ROLE for r in rows),
                 measurement_rules_sha256=uq.digest(OUT/'measurement_freeze.json'),
                 frozen_risk_unchanged=uq.digest(cp.FROZEN)==rules['frozen_risk_sha256'],
                 prediction_observables_extracted=False,adapter_fitted=False,locked_test_loaded=False,
                 valid_sample_counts={task:sum(r['task']==task and r['measurement_status']=='valid' for r in rows) for task in uq.MODES},
                 fwhm_status_counts={s:sum(r.get('fwhm_status')==s for r in rows) for s in ('valid','insufficient_valid_profiles')}))
    assert len(rows)==158
    print('[DONE] 158 calibration outcomes; frozen-risk baseline only; locked-test untouched')


if __name__=='__main__':main()
