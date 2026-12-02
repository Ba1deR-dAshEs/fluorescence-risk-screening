#!/usr/bin/env python3
"""Audit measurement provenance, validity flags and baseline arithmetic."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_round6_uq_sweep as uq
from scripts import run_round6_checkpoint_sweep as cp
from scripts import prepare_round6_endpoint_stage as stage
from analysis import measure_round6_calibration_endpoints as measure


def main():
    rules=json.loads((measure.OUT/'measurement_freeze.json').read_text())
    assert rules['runner_sha256']==uq.digest(ROOT/'analysis/measure_round6_calibration_endpoints.py')
    assert rules['frozen_risk_sha256']==uq.digest(cp.FROZEN)
    master=cp.read_csv(stage.OUT/'unified_sample_master.csv')
    rows=cp.read_csv(measure.OUT/'calibration_sample_endpoints.csv')
    cal={r['row_id']:r for r in master if r['role']==stage.ROLE}
    assert len(rows)==len(cal)==158
    assert {r['row_id'] for r in rows}==set(cal)
    for row in rows:
        reference=cal[row['row_id']]
        assert row['role']==stage.ROLE
        for field in ('sample_id','group_id','domain_id','inner_validation_fold','risk_score','prediction_relpath'):
            assert row[field]==reference[field]
        assert row['measurement_evidence']=='automatic_reference_proxy_not_expert_verified'
        if row['domain_id']=='CCPs':
            assert row.get('filament_continuity_abs_error','')=='' and row.get('fwhm_rel_error','')==''
        if row['measurement_status']!='valid':
            assert all(row.get(k,'')=='' for k in measure.PRIMARY[row['task']])
    for row in master:
        if row['role']=='val':assert rules['validation_prediction_sha256'][row['row_id']]==uq.digest(ROOT/row['prediction_relpath'])
    grouped=cp.read_csv(measure.OUT/'calibration_group_endpoints.csv')
    summary=cp.read_csv(measure.OUT/'frozen_risk_endpoint_baseline.csv')
    for row in summary:
        part=[g for g in grouped if (g['task'],g['scope'],g['endpoint'])==(row['task'],row['scope'],row['endpoint'])]
        assert len(part)==int(row['num_groups'])
        if row['task']=='super_resolution' and row['scope']=='all' and not row['endpoint'].startswith('puncta_'):
            assert all(g['domain_id'] in ('F-actin','Microtubules') for g in part)
        error=np.array([float(g['endpoint_error']) for g in part]);risk=np.array([float(g['risk_score']) for g in part])
        n=max(1,round(len(part)*int(row['nominal_coverage'])/100))
        selected=np.argsort(risk,kind='stable')[:n]
        assert np.isclose(error.mean(),float(row['full_endpoint_error']),atol=1e-12,rtol=0)
        assert np.isclose(error[selected].mean(),float(row['accepted_endpoint_error']),atol=1e-12,rtol=0)
        if row['relative_error_reduction']!='':
            assert np.isclose(1-error[selected].mean()/error.mean(),float(row['relative_error_reduction']),atol=1e-12,rtol=0)
    uq.save_json(measure.OUT/'independent_measurement_audit.json',dict(all_checks_passed=True,
                 calibration_images=len(rows),baseline_rows_checked=len(summary),
                 calibration_only=True,validation_threshold_sources_verified=True,
                 frozen_risk_unchanged=True,CCP_separated=True,ER_not_in_main_pool=True,
                 arithmetic_verified=True,expert_measurement_validation_pending=True,
                 adapter_fitted=False,locked_test_loaded=False))
    print(f'[AUDIT OK] {len(rows)} calibration rows, {len(summary)} baseline rows; no locked-test read')


if __name__=='__main__':main()
