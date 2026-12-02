"""Build the plotting tables of Figure 2 from the locked-test results (data/fig2_source/).

Sources (supplied 2026-12-01, locked endpoint test of 2026-10-02)
  paired_analysis_denoising_super_resolution/risk_coverage.csv  -> panels c-f, used as is
  sample_endpoints.csv                                          -> panels a, b (BBBC039), computed here
  table1_endpoint_summary.csv                                   -> panel g

The source package holds no risk-coverage table for BBBC039, so the segmentation curves are
computed here with the procedure that reproduces the supplied FMD/BioSR table:
  * accept the k = round(c N) lowest-risk groups (Python round, half to even)
  * reduction = 100 (1 - mean error of accepted groups / mean error of all groups)
  * 95% interval: 10,000 bootstrap resamples of groups; each resample is re-ranked by risk and its
    k lowest-risk groups are accepted (2.5th and 97.5th percentiles)
  * matched random selection: the same number of groups as the risk score accepted in each stratum
    (plate for BBBC039), drawn at random 10,000 times; the expectation is analytical
  * unstratified random selection: k of N groups at random 10,000 times; expectation 0

Outputs: data/fig2_curves.csv, data/table1_readouts.csv, data/fig2_data_check.txt
Run:  uv run --python 3.11 --with pandas --with numpy python -I src/build_fig2_data.py
"""
import json, pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent.parent
SRC, DATA = HERE / "data" / "fig2_source", HERE / "data"
LEVELS = np.arange(50, 101, 5)
B, SEED = 10_000, 20261002

PANELS = {  # panel: (task key, dataset, task label, task metric, endpoint column, readout label)
    "a": ("segmentation", "BBBC039", "SEG", "1 - Dice", "object_count_rel_error", "Object count"),
    "b": ("segmentation", "BBBC039", "SEG", "1 - Dice", "foreground_area_rel_error", "Foreground area"),
    "c": ("denoising", "FMD", "DEN", "Pixel L1", "roi_mean_intensity_rel_error", "ROI mean fluorescence"),
    "d": ("denoising", "FMD", "DEN", "Pixel L1", "strong_signal_area_rel_error", "Strong-signal area"),
    "e": ("super_resolution", "BioSR", "SR", "Pixel L1", "fwhm_rel_error", "Filament width (FWHM)"),
    "f": ("super_resolution", "BioSR", "SR", "Pixel L1", "endpoint_count_rel_error", "Skeleton endpoint count"),
}
READOUTS = [  # manuscript Table 1 order: (task, endpoint column, label)
    ("segmentation", "object_count_rel_error", "Object count"),
    ("segmentation", "complete_object_miss_rate", "Complete missed-object rate"),
    ("segmentation", "foreground_area_rel_error", "Foreground area"),
    ("segmentation", "mean_object_area_rel_error", "Mean object area"),
    ("segmentation", "instance_f1_error", "Instance error (1 − F1)"),
    ("denoising", "roi_mean_intensity_rel_error", "ROI mean fluorescence"),
    ("denoising", "strong_signal_area_rel_error", "Strong-signal area"),
    ("denoising", "integrated_fluorescence_rel_error", "Integrated fluorescence"),
    ("denoising", "background_corrected_sbr_rel_error", "Background-corrected SBR"),
    ("super_resolution", "fwhm_rel_error", "Filament width (FWHM)"),
    ("super_resolution", "endpoint_count_rel_error", "Skeleton endpoint count"),
    ("super_resolution", "filament_continuity_abs_error", "Filament continuity"),
    ("super_resolution", "skeleton_length_rel_error", "Skeleton length"),
    ("super_resolution", "branch_count_rel_error", "Branch count"),
    ("super_resolution", "high_frequency_energy_rel_error", "High-frequency energy"),
]
TASK_SHORT = {"segmentation": "SEG", "denoising": "DEN", "super_resolution": "SR"}
# numbers printed in manuscript.pdf (text and Table 1), used only for the check report
MANUSCRIPT_70 = {"a": (3.04, -5.38), "b": (3.04, -7.08), "c": (13.04, -5.00), "d": (13.04, -3.45),
                 "e": (4.82, 11.11), "f": (4.82, -6.99)}


def reduction(e, k):
    return 100.0 * (1.0 - e[:k].mean() / e.mean())


def bootstrap_interval(e, ks, rng):
    """e is sorted by risk, so sorting the resampled indices re-ranks every replicate."""
    eb = e[np.sort(rng.integers(0, len(e), size=(B, len(e))), axis=1)]
    full = eb.mean(axis=1)
    out = [np.percentile(100.0 * (1.0 - eb[:, :k].mean(axis=1) / full), [2.5, 97.5]) for k in ks]
    return np.array(out).T


def matched_random(e, strata, ks, rng):
    mu, labels = e.mean(), np.unique(strata)
    exp, lo, hi = [], [], []
    for k in ks:
        kd = {s: int((strata[:k] == s).sum()) for s in labels}
        exp.append(100.0 * (1.0 - sum(kd[s] * e[strata == s].mean() for s in labels) / k / mu))
        tot = np.zeros(B)
        for s in labels:
            es = e[strata == s]
            if kd[s]:
                tot += es[rng.random((B, len(es))).argsort(axis=1)[:, :kd[s]]].sum(axis=1)
        q = np.percentile(100.0 * (1.0 - tot / k / mu), [2.5, 97.5])
        lo.append(q[0]); hi.append(q[1])
    return np.array(exp), np.array(lo), np.array(hi)


def unstratified_random(e, ks, rng):
    mu, lo, hi = e.mean(), [], []
    for k in ks:
        q = np.percentile(100.0 * (1.0 - e[rng.random((B, len(e))).argsort(axis=1)[:, :k]].mean(axis=1) / mu), [2.5, 97.5])
        lo.append(q[0]); hi.append(q[1])
    return np.array(lo), np.array(hi)


rc = pd.read_csv(SRC / "paired_analysis_denoising_super_resolution" / "risk_coverage.csv")
pg = pd.read_csv(SRC / "paired_analysis_denoising_super_resolution" / "paired_group_metrics.csv")
se = pd.read_csv(SRC / "sample_endpoints.csv")
t1 = pd.read_csv(SRC / "table1_endpoint_summary.csv")
check = []

# ---------------------------------------------------------------- BBBC039 (computed)
seg = se[se.task == "segmentation"].sort_values("risk_score", kind="mergesort").reset_index(drop=True)
assert len(seg) == seg.group_id.nunique() == 50 and seg.risk_score.is_unique
n_seg = len(seg)
ks_seg = [int(round(c / 100 * n_seg)) for c in LEVELS]
plates = seg.domain_id.astype(str).values
rng = np.random.default_rng(SEED)
seg_series = {}
for col in ("task_error", "object_count_rel_error", "foreground_area_rel_error"):
    e = seg[col].to_numpy(float)
    red = np.array([reduction(e, k) for k in ks_seg])
    lo, hi = bootstrap_interval(e, ks_seg, rng)
    seg_series[col] = dict(red=red, lo=lo, hi=hi)
    if col != "task_error":
        m_exp, m_lo, m_hi = matched_random(e, plates, ks_seg, rng)
        u_lo, u_hi = unstratified_random(e, ks_seg, rng)
        seg_series[col].update(m_exp=m_exp, m_lo=m_lo, m_hi=m_hi, u_lo=u_lo, u_hi=u_hi)
check.append(f"BBBC039: {n_seg} FOVs on {len(np.unique(plates))} plates; accepted counts {ks_seg}")

# ---------------------------------------------------------------- reproduce the supplied FMD/BioSR table
worst = 0.0
for (task, ep), g in pg.groupby(["task", "endpoint"]):
    g = g.sort_values("group_risk", kind="mergesort")
    ref = rc[(rc.task == task) & (rc.endpoint == ep)]
    for meas, col in (("task_l1", "task_l1"), ("endpoint_error", "endpoint_error")):
        r = ref[ref.measurement == meas].sort_values("nominal_acceptance_pct")
        e = g[col].to_numpy(float)
        assert list(r.accepted_groups) == [int(round(c / 100 * len(e))) for c in LEVELS]
        worst = max(worst, np.abs(np.array([reduction(e, k) for k in r.accepted_groups]) - r.error_reduction_pct.values).max())
check.append(f"FMD/BioSR reductions recomputed from paired_group_metrics.csv agree with risk_coverage.csv to {worst:.1e} pp")

# ---------------------------------------------------------------- assemble fig2_curves.csv
rows = []
for p, (task, dataset, tshort, metric, ep, label) in PANELS.items():
    for i, lev in enumerate(LEVELS):
        if task == "segmentation":
            t, m = seg_series["task_error"], seg_series[ep]
            row = dict(accepted_groups=ks_seg[i], n_groups=n_seg,
                       task_red=t["red"][i], task_lo=t["lo"][i], task_hi=t["hi"][i],
                       meas_red=m["red"][i], meas_lo=m["lo"][i], meas_hi=m["hi"][i],
                       rand_exp=m["m_exp"][i], rand_lo=m["m_lo"][i], rand_hi=m["m_hi"][i],
                       urand_lo=m["u_lo"][i], urand_hi=m["u_hi"][i], stratum="plate",
                       source="computed from sample_endpoints.csv")
        else:
            r = rc[(rc.task == task) & (rc.endpoint == ep) & (rc.nominal_acceptance_pct == lev)].set_index("measurement")
            t, m = r.loc["task_l1"], r.loc["endpoint_error"]
            row = dict(accepted_groups=int(m.accepted_groups), n_groups=int(m.n_groups),
                       task_red=t.error_reduction_pct, task_lo=t.bootstrap_ci_low_pct, task_hi=t.bootstrap_ci_high_pct,
                       meas_red=m.error_reduction_pct, meas_lo=m.bootstrap_ci_low_pct, meas_hi=m.bootstrap_ci_high_pct,
                       rand_exp=m.domain_matched_expected_reduction_pct, rand_lo=m.domain_matched_interval_low_pct,
                       rand_hi=m.domain_matched_interval_high_pct,
                       urand_lo=m.random_interval_low_pct, urand_hi=m.random_interval_high_pct,
                       stratum="imaging domain" if task == "denoising" else "structure class",
                       source="risk_coverage.csv")
        row = {k: (round(float(v), 4) + 0.0 if isinstance(v, (float, np.floating)) else v) for k, v in row.items()}
        rows.append(dict(panel=p, task=tshort, dataset=dataset, task_metric=metric, readout=label, acceptance=int(lev), **row))
curves = pd.DataFrame(rows)
curves.to_csv(DATA / "fig2_curves.csv", index=False)

# ---------------------------------------------------------------- panel g table (manuscript Table 1)
panel_of = {(v[0], v[4]): p for p, v in PANELS.items()}
out = []
for task, ep, label in READOUTS:
    r = t1[(t1.task == task) & (t1.endpoint == ep)].iloc[0]
    ci, gci = json.loads(r.reduction_70_ci), json.loads(r.increment_over_frozen_70_ci)
    out.append(dict(task=TASK_SHORT[task], readout=label, panel=panel_of.get((task, ep), ""),
                    nonzero_groups=f"{int(r.n_nonzero_groups)}/{int(r.n_groups)}",
                    accepted_groups=int(r.accepted_groups_70),
                    frozen=round(100 * r.frozen_reduction_70, 2), adapted=round(100 * r.reduction_70, 2),
                    adapted_lo=round(100 * ci[0], 2), adapted_hi=round(100 * ci[1], 2),
                    gain_pp=round(100 * r.increment_over_frozen_70, 2) + 0.0,
                    gain_lo=round(100 * gci[0], 2) + 0.0, gain_hi=round(100 * gci[1], 2) + 0.0,
                    fallback=int(not bool(r.adapter_enabled)), bootstrap_draws=int(r.bootstrap_valid_repetitions)))
pd.DataFrame(out).to_csv(DATA / "table1_readouts.csv", index=False)

# ---------------------------------------------------------------- check report
check.append("")
check.append("70% target, data versus the numbers printed in manuscript.pdf (task error; downstream readout):")
for p, (mt, mm) in MANUSCRIPT_70.items():
    r = curves[(curves.panel == p) & (curves.acceptance == 70)].iloc[0]
    check.append(f"  panel {p}: task {r.task_red:+.2f} (manuscript {mt:+.2f}), readout {r.meas_red:+.2f} (manuscript {mm:+.2f}), "
                 f"accepted {r.accepted_groups}/{r.n_groups}; readout 95% [{r.meas_lo:+.2f}, {r.meas_hi:+.2f}]; "
                 f"matched random {r.rand_exp:+.2f} [{r.rand_lo:+.2f}, {r.rand_hi:+.2f}]")
old = DATA / "archive_digitized" / "table1_readouts_from_pdf.csv"
if old.exists():
    a, b = pd.read_csv(old), pd.DataFrame(out)
    cols = ["frozen", "adapted", "adapted_lo", "adapted_hi"]
    check.append("")
    check.append(f"Table 1 as printed versus table1_endpoint_summary.csv: largest difference "
                 f"{np.abs(a[cols].values - b[cols].values).max():.3f} pp over {len(b)} readouts")
    check.append("  adapter disabled (true fallback): " + ", ".join(b.readout[b.fallback == 1]))
    check.append("  printed as fallback in Table 1:   " + ", ".join(a.readout[a.fallback == 1]))
dig = DATA / "archive_digitized" / "fig2_curves_digitized.csv"
if dig.exists():
    d = pd.read_csv(dig).merge(curves, on=["panel", "acceptance"], suffixes=("_dig", ""))
    check.append("")
    check.append("Earlier bitmap digitization versus the data (largest absolute difference, pp):")
    for key, name in (("task_red", "task curve"), ("meas_red", "readout curve"), ("rand_exp", "matched random expectation"),
                      ("meas_lo", "readout interval, lower"), ("meas_hi", "readout interval, upper"),
                      ("rand_lo", "matched random range, lower"), ("rand_hi", "matched random range, upper")):
        diff = (d[key + "_dig"] - d[key]).abs()
        check.append(f"  {name:32s} all panels {diff.max():.2f}   c-f only {diff[d.panel.isin(list('cdef'))].max():.2f}")
    check.append("  (c-f compare two readings of the same numbers; a-b intervals also differ by bootstrap seed.)")
(DATA / "fig2_data_check.txt").write_text("\n".join(check) + "\n")
print("\n".join(check))
