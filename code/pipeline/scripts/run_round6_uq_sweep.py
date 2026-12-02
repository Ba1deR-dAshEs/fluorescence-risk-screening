#!/usr/bin/env python3
"""Round-6 validation-only UQ x aggregation sweep; fixed canonical predictions.

Full FOVs are inferred with overlapping 256-pixel tiles, averaged at overlaps.
TTA/MC output maps are stitched before applying the unchanged risk definitions.
Only derived uncertainty maps are cached, avoiding repeated inference per risk.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import sys
import time
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from datasets.processed_datasets import CTCProcessedDataset, FMDProcessedDataset, BioSRProcessedDataset, _tile_starts
from model_factory import build_model
from analysis.dump_predictions import apply_tta, invert_tta, get_tta_modes, enable_dropout_only, dice_np, iou_np, l1_np, mse_np, psnr_np
from analysis.select_validation_pairings import risk_coverage_metrics
from risk_defs import segmentation_risk_defs as seg
from risk_defs import denoising_risk_defs as den
from risk_defs import super_resolution_risk_defs as sr
from scripts.run_round6_seed0_sweep import JOBS, job_name

MODULES = {'segmentation': seg, 'denoising': den, 'super_resolution': sr}
TRAINING_ROOT = ROOT / 'round6结果/training'
MODES = {
    'segmentation': (('entropy', 'prob_var'), ('naive_mean', 'foreground_mean', 'topk_mean', 'boundary_mean', 'foreground_topk', 'boundary_topk', 'mixed_topk_boundary', 'mixed_pixel_topk_boundary', 'boosted_boundary_topk', 'global_boundary_quota_topk', 'touching_topk')),
    'denoising': (den.UNCERTAINTY_MODES, den.RISK_MODES),
    'super_resolution': (('tta_variance', 'tta_consistency_l1', 'mc_dropout_variance', 'tta_hf_consistency_l1', 'lr_reconstruction_consistency', 'sr_hybrid_consistency_lr'), ('naive_mean', 'topk_mean', 'gradient_mean', 'gradient_topk', 'edge_mean', 'edge_topk')),
}
PARAMS = dict(topk_ratio=0.1, boundary_width=3, width=3, alpha=0.7, beta=1.0, boundary_quota=0.3, touching_dist=2.0, max_dist=2.0, grad_percentile=75.0)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def dataset(task):
    common = dict(split_json=ROOT / f'data/splits/round6/{task}/five_role_seed6.json', split='val', patch_size=None, training=False)
    if task == 'segmentation':
        return CTCProcessedDataset(data_root=ROOT / 'data/processed/segmentation/bbbc039_v1', **common)
    if task == 'denoising':
        return FMDProcessedDataset(data_root=ROOT / 'data/processed/denoising/fmd', input_level='raw', **common)
    return BioSRProcessedDataset(data_root=ROOT, index_csv=ROOT / 'data/splits/round6/super_resolution/combined_sample_index.csv', **common)


@torch.inference_mode()
def stitched(model, image, device, mode='orig'):
    height, width = image.shape[-2:]
    output = np.zeros((height, width), np.float32)
    weights = np.zeros((height, width), np.float32)
    for top in _tile_starts(height, 256):
        for left in _tile_starts(width, 256):
            tile = image[..., top:top+256, left:left+256].unsqueeze(0).to(device)
            th, tw = tile.shape[-2:]
            tile = F.pad(tile, (0, 256-tw, 0, 256-th), mode='replicate')
            pred = torch.sigmoid(model(apply_tta(tile, mode))['logits'])
            patch = invert_tta(pred, mode)[0, 0, :th, :tw].cpu().numpy()
            output[top:top+th, left:left+tw] += patch
            weights[top:top+th, left:left+tw] += 1
    if (weights == 0).any():
        raise RuntimeError('Uncovered FOV pixels')
    return output / weights


def maps_for_sample(model, sample, task, device, dropout_active):
    image = sample['inputs']['image']
    target = sample['targets']['mask' if task == 'segmentation' else 'image'].numpy().squeeze()
    inp = image.numpy().squeeze()
    model.eval()
    pred = stitched(model, image, device)
    if pred.shape != target.shape or pred.shape != inp.shape:
        raise RuntimeError(f'Input/pred/target grids disagree: {inp.shape}, {pred.shape}, {target.shape}')
    maps = {}
    if task == 'segmentation':
        for mode in MODES[task][0]:
            maps[mode] = seg.segmentation_uncertainty_from_prob(pred, mode)
    else:
        modes = get_tta_modes(task)
        tta = np.stack([pred if i == 0 else stitched(model, image, device, mode) for i, mode in enumerate(modes)])
        mc = None
        if dropout_active and 'mc_dropout_variance' in MODES[task][0]:
            enable_dropout_only(model)
            mc = np.stack([stitched(model, image, device) for _ in range(8)])
            model.eval()
        perturbed = None
        if task == 'denoising':
            # Generate full-FOV perturbations before tiling, keeping overlap noise
            # consistent. Antithetic pairs reduce finite-sample directional bias.
            generator = torch.Generator(device='cpu').manual_seed(60027)
            probes = []
            for _ in range(den.NOISE_SAMPLES // 2):
                noise = torch.randn(image.shape, generator=generator, dtype=image.dtype) * den.NOISE_STD
                for sign in (-1, 1):
                    probes.append(stitched(model, (image+sign*noise).clamp(0, 1), device))
            perturbed = np.stack(probes)
        for mode in MODES[task][0]:
            if mode == 'mc_dropout_variance' and mc is None:
                continue
            kwargs = dict(mode=mode, pred_samples_tta=tta, pred_samples_mcdo=mc)
            if task == 'super_resolution':
                kwargs.update(pred=pred, input_lr=inp, reference_image=pred, alpha=0.7, grad_percentile=75.0)
                maps[mode] = sr.super_resolution_uncertainty_from_prediction(**kwargs)
            else:
                kwargs.update(pred=pred, pred_samples_perturbed=perturbed)
                maps[mode] = den.denoising_uncertainty_from_prediction(**kwargs)
    payload = dict(input=inp, pred=pred, gt=target, **{f'u__{k}': v for k, v in maps.items()})
    if task == 'segmentation':
        payload['prob'] = pred
        payload['pred_mask'] = (pred >= 0.5).astype(np.uint8)
        instance_path = Path(sample['metadata']['instance_path'])
        payload['gt_instances'] = np.load(instance_path if instance_path.is_absolute() else ROOT / instance_path)
    if task == 'denoising':
        payload['den_definition_sha256'] = np.asarray(digest(ROOT / 'risk_defs/denoising_risk_defs.py'))
    return payload


def validate_cache(payload, task):
    if task == 'denoising':
        expected = digest(ROOT / 'risk_defs/denoising_risk_defs.py')
        if str(payload.get('den_definition_sha256', '')) != expected:
            raise RuntimeError('DEN cache definition mismatch: use a fresh sweep output directory.')
        missing = [u for u in MODES[task][0] if f'u__{u}' not in payload]
        if missing:
            raise RuntimeError(f'DEN cache lacks required maps: {missing}')


def aggregate(module, mode, uncertainty, pred, task):
    fn = getattr(module, 'risk_' + mode)
    params = inspect.signature(fn).parameters
    available = dict(PARAMS, pred_mask=pred >= 0.5, reference_image=pred)
    return float(fn(uncertainty, **{k: v for k, v in available.items() if k in params}))


def grouped(rows, key):
    out = []
    for value in sorted({r[key] for r in rows}):
        part = [r for r in rows if r[key] == value]
        out.append(dict(sample_id=value, group_id=value, domain_id=part[0]['domain_id'], risk_score=float(np.mean([r['risk_score'] for r in part])), error=float(np.mean([r['error'] for r in part])), quality=float(np.mean([r['quality'] for r in part])), member_count=len(part)))
    return out


def statistics(rows):
    risk = np.asarray([r['risk_score'] for r in rows])
    error = np.asarray([r['error'] for r in rows])
    quality = np.asarray([r['quality'] for r in rows])
    metrics = risk_coverage_metrics(risk, error, quality)
    metrics['valid_ranking'] = bool(np.isfinite(risk).all() and np.std(risk) >= 1e-12 and metrics['spearman'] is not None)
    for coverage in (0.5, 0.7, 0.9):
        n = max(1, int(round(len(rows) * coverage)))
        indices = np.argsort(risk, kind='stable')[:n]
        e = float(np.mean(error[indices]))
        suffix = str(int(100 * coverage))
        metrics.update({f'accepted_count_{suffix}': n, f'error_at_{suffix}': e, f'quality_at_{suffix}': float(np.mean(quality[indices])), f'error_reduction_{suffix}': 1-e/float(error.mean()) if error.mean() > 0 else None})
    return metrics


def process(task, model_name, lr, args, out, state, roles):
    name = job_name(task, model_name, lr)
    key = f'{task}/{name}'
    checkpoint = TRAINING_ROOT / key / 'best_model.pt'
    ds = dataset(task)
    if args.smoke:
        ds.rows = ds.rows[:1]
    model = build_model(model_name, in_channels=1, out_channels=1, base_channels=32, depth=4, img_size=256).to(args.device)
    model.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True))
    model.eval()
    active = any(isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d, torch.nn.Dropout3d)) and m.p > 0 for m in model.modules())
    cache = out / 'validation_predictions' / key
    cache.mkdir(parents=True, exist_ok=True)
    combinations = list(product(*MODES[task]))
    tables = {pair: [] for pair in combinations}
    state['jobs'][key] = dict(status='running', total_samples=len(ds), completed_samples=0, dropout_active=active, started_unix=time.time())
    save_json(out / 'uq_sweep_status.json', state)
    for i in range(len(ds)):
        sample = ds[i]
        sid = sample['id']
        role = roles[sid]
        if role['role'] != 'val':
            raise RuntimeError(f'Non-validation sample blocked: {sid}')
        path = cache / f'{sid}.npz'
        if path.exists():
            with np.load(path) as obj:
                payload = {k: obj[k] for k in obj.files}
            validate_cache(payload, task)
        else:
            torch.manual_seed(10000 + i)
            payload = maps_for_sample(model, sample, task, args.device, active)
            temp_path = path.with_suffix('.tmp.npz')
            np.savez_compressed(temp_path, **payload)
            temp_path.replace(path)
        pred, gt = payload['pred'], payload['gt']
        quality = dice_np(pred >= 0.5, gt > 0) if task == 'segmentation' else psnr_np(pred, gt)
        error = 1-quality if task == 'segmentation' else l1_np(pred, gt)
        for u, risk in combinations:
            if f'u__{u}' not in payload:
                continue
            value = aggregate(MODULES[task], risk, payload[f'u__{u}'], pred, task)
            if not np.isfinite(value):
                raise RuntimeError(f'Nonfinite risk: {sid}, {u}, {risk}')
            tables[(u, risk)].append(dict(sample_id=sid, group_id=role['group_id'], domain_id=role['domain_id'], risk_score=value, error=error, quality=quality))
        state['jobs'][key]['completed_samples'] = i+1
        state['jobs'][key]['last_update_unix'] = time.time()
        save_json(out / 'uq_sweep_status.json', state)
        print(f'[SAMPLE] {key} {i+1}/{len(ds)} {sid}', flush=True)
    summary = []
    domain_rows = []
    for (u, risk), rows in tables.items():
        common = dict(task=task, model_config=name, uncertainty_mode=u, risk_mode=risk)
        result = out / 'validation_uq' / key / f'{u}__{risk}'
        if not rows:
            summary.append(dict(common, status='n/a', reason='no active Dropout', valid_ranking=False))
            save_json(result / 'summary.json', summary[-1])
            continue
        groups = grouped(rows, 'group_id')
        metrics = statistics(groups)
        entry = dict(common, status='completed' if metrics['valid_ranking'] else 'degenerate', num_images=len(rows), **metrics)
        dmetrics = []
        for domain in sorted({r['domain_id'] for r in groups}):
            dm = statistics([r for r in groups if r['domain_id'] == domain])
            domain_rows.append(dict(common, domain_id=domain, **dm))
            if dm['valid_ranking']:
                dmetrics.append(dm)
        entry['valid_domains'] = len(dmetrics)
        entry['macro_domain_normalized_aurc_20_100'] = float(np.mean([m['normalized_aurc_20_100'] for m in dmetrics])) if dmetrics else None
        entry['worst_domain_normalized_aurc_20_100'] = float(max(m['normalized_aurc_20_100'] for m in dmetrics)) if dmetrics else None
        save_csv(result / 'per_sample_metrics.csv', rows)
        save_csv(result / 'per_group_metrics.csv', groups)
        save_json(result / 'summary.json', entry)
        summary.append(entry)
    save_csv(out / 'validation_uq' / key / 'candidate_summary.csv', summary)
    save_csv(out / 'validation_uq' / key / 'domain_summary.csv', domain_rows)
    state['jobs'][key].update(status='completed', finished_unix=time.time(), candidate_count=len(combinations), n_a_count=sum(r['status']=='n/a' for r in summary))
    save_json(out / 'uq_sweep_status.json', state)
    del model
    if args.device == 'mps':
        torch.mps.empty_cache()
    print(f'[DONE] {key} combinations={len(combinations)}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='mps', choices=['cpu', 'mps', 'cuda'])
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--task', choices=list(MODES))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable; launch outside sandbox with permission')
    out = ROOT / 'round6结果' / ('uq_sweep_den_expanded_smoke' if args.smoke else 'uq_sweep_den_expanded')
    jobs = [j for j in JOBS if not args.task or j[0] == args.task]
    if args.smoke:
        jobs = [next(j for j in jobs if j[0] == t) for t in MODES if any(j[0] == t for j in jobs)]
    roles = {}
    for task in {j[0] for j in jobs}:
        with (ROOT / f'data/splits/round6/{task}/role_manifest_seed6.csv').open() as f:
            for r in csv.DictReader(f):
                if r['role'] == 'val':
                    roles[r['sample_id']] = r
    plan = dict(round=6, role='val', tasks=list(MODES), combinations={t: list(product(*v)) for t,v in MODES.items()}, candidate_count=sum(len(MODES[t][0])*len(MODES[t][1]) for t,_,_ in jobs), job_count=len(jobs), modes=MODES, params=PARAMS, canonical_prediction='deterministic identity, Dropout disabled; overlap-average full-FOV tiling', uncertainty_only=True, tta_modes={t:get_tta_modes(t) for t in MODES if t!='segmentation'}, mc_samples=8, group_reduction='mean risk/error/quality within original FOV or Cell group; macro domain reported separately', prediction_tile_size=256, segmentation_v2_excluded=True, locked_roles_untouched=['task_risk_checkpoint','endpoint_calibration','locked_test'], definitions_sha256={t:digest(ROOT / 'risk_defs' / (t+'_risk_defs.py')) for t in MODES}, runner_sha256=digest(Path(__file__)), split_sha256={t:digest(ROOT / f'data/splits/round6/{t}/five_role_seed6.json') for t in MODES}, checkpoint_sha256={f'{t}/{job_name(t,m,l)}':digest(ROOT / 'round6结果/training' / t / job_name(t,m,l) / 'best_model.pt') for t,m,l in jobs})
    plan['checkpoint_sha256'] = {f'{t}/{job_name(t,m,l)}': digest(TRAINING_ROOT / t / job_name(t,m,l) / 'best_model.pt') for t,m,l in jobs}
    plan['training_root'] = str(TRAINING_ROOT)
    plan_path = out / 'uq_sweep_plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != json.loads(json.dumps(plan)):
        raise RuntimeError('Existing frozen sweep plan differs')
    save_json(plan_path, plan)
    status_path = out / 'uq_sweep_status.json'
    state = json.loads(status_path.read_text()) if status_path.exists() else dict(jobs={})
    for task, model, lr in jobs:
        key = f'{task}/{job_name(task,model,lr)}'
        if state['jobs'].get(key,{}).get('status') == 'completed':
            print(f'[SKIP] {key}', flush=True)
            continue
        try:
            process(task, model, lr, args, out, state, roles)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            state['jobs'][key] = dict(status='failed', reason=str(exc), finished_unix=time.time())
            save_json(status_path, state)
            if args.smoke:
                raise
    all_rows = []
    for path in sorted((out / 'validation_uq').glob('*/*/candidate_summary.csv')):
        with path.open() as f:
            all_rows.extend(csv.DictReader(f))
    save_csv(out / 'all_candidate_summary.csv', all_rows)
    state['finished'] = all(v['status']=='completed' for v in state['jobs'].values()) and len(state['jobs']) == len(jobs)
    state['finished_unix'] = time.time()
    save_json(status_path, state)
    print(f'[SWEEP FINISHED] jobs={len(state["jobs"])} complete={state["finished"]} candidates={len(all_rows)}', flush=True)
    if not state['finished']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
