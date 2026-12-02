#!/usr/bin/env python3
"""Read-only integrity audit of completed validation sweep outputs."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_round6_uq_sweep import digest, MODES, JOBS, job_name, dataset


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    root = ROOT / 'round6结果/uq_sweep'
    plan = json.loads((root / 'uq_sweep_plan.json').read_text())
    status = json.loads((root / 'uq_sweep_status.json').read_text())
    assert status.get('finished'), 'Sweep is not complete'
    assert len(status['jobs']) == 24
    assert digest(ROOT / 'scripts/run_round6_uq_sweep.py') == plan['runner_sha256']
    total = valid = unavailable = degenerate = 0
    for task in MODES:
        assert digest(ROOT / f'risk_defs/{task}_risk_defs.py') == plan['definitions_sha256'][task]
        assert digest(ROOT / f'data/splits/round6/{task}/five_role_seed6.json') == plan['split_sha256'][task]
    for task, model, lr in JOBS:
        key = f'{task}/{job_name(task,model,lr)}'
        assert status['jobs'][key]['status'] == 'completed', key
        assert digest(ROOT / 'round6结果/training' / key / 'best_model.pt') == plan['checkpoint_sha256'][key]
        ds = dataset(task)
        ids = {r['sample_id'] for r in ds.rows}
        assert len(ids) == len(ds)
        role_map = {r['sample_id']: r for r in rows(ROOT / f'data/splits/round6/{task}/role_manifest_seed6.csv')}
        assert all(role_map[s]['role'] == 'val' for s in ids)
        cache = root / 'validation_predictions' / key
        assert {p.stem for p in cache.glob('*.npz')} == ids, key
        # One independent cache-to-result cross-check per model, all-table
        # membership checks for every pairing.
        probe_id = sorted(ids)[0]
        with np.load(cache / f'{probe_id}.npz') as obj:
            pred, gt, inp = obj['pred'], obj['gt'], obj['input']
            assert pred.shape == gt.shape == inp.shape
            assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1
            if task == 'segmentation':
                assert obj['gt_instances'].shape == pred.shape
                mask = pred >= .5
                independent_error = 1 - (2 * (mask * (gt>0)).sum() + 1e-6)/(mask.sum() + (gt>0).sum() + 1e-6)
            else:
                independent_error = float(np.abs(pred-gt).mean())
        summaries = rows(root / 'validation_uq' / key / 'candidate_summary.csv')
        assert len(summaries) == len(MODES[task][0])*len(MODES[task][1])
        assert len({(r['uncertainty_mode'],r['risk_mode']) for r in summaries}) == len(summaries)
        for r in summaries:
            total += 1
            if r['status'] == 'n/a':
                unavailable += 1
                assert r['uncertainty_mode'] == 'mc_dropout_variance'
                assert not status['jobs'][key]['dropout_active']
                continue
            valid += r['valid_ranking'] == 'True'
            degenerate += r['status'] == 'degenerate'
            table = rows(root / 'validation_uq' / key / f'{r["uncertainty_mode"]}__{r["risk_mode"]}' / 'per_sample_metrics.csv')
            assert {v['sample_id'] for v in table} == ids
            assert len(table) == len(ids)
            assert all(np.isfinite(float(v['risk_score'])) for v in table)
            probe = next(v for v in table if v['sample_id']==probe_id)
            assert abs(float(probe['error']) - independent_error) < 1e-6
            assert all(v['group_id'] == role_map[v['sample_id']]['group_id'] for v in table)
            group_table = rows(root / 'validation_uq' / key / f'{r["uncertainty_mode"]}__{r["risk_mode"]}' / 'per_group_metrics.csv')
            assert {v['group_id'] for v in group_table} == {v['group_id'] for v in table}
            for g in group_table:
                members = [v for v in table if v['group_id'] == g['group_id']]
                assert int(g['member_count']) == len(members)
                for field in ('risk_score', 'error', 'quality'):
                    assert abs(float(g[field]) - np.mean([float(v[field]) for v in members])) < 1e-8
        print(f'[AUDIT OK] {key} images={len(ids)} candidates={len(summaries)}')
    assert total == 560
    assert len(rows(root / 'all_candidate_summary.csv')) == 560
    print(f'[AUDIT OK] total={total}, valid={valid}, n/a={unavailable}, degenerate={degenerate}')


if __name__ == '__main__':
    main()
