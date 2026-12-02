"""Tables behind the cohort panels of the redrawn Figs 3-5 (locked test of 2026-10-02).

Input : data/fig2_source/  (sample_endpoints.csv, paired_analysis_.../paired_group_metrics.csv)
Output: data/fig3_groups.csv, fig4_groups.csv, fig4_images.csv, fig5_groups.csv, fig5_images.csv
        data/fig345_rank_correlations.csv   Spearman rho between group risk and group error
        data/fig345_cases.csv               the 18 gallery cases with their values from the tables
        data/fig345_data_check.txt          cross-check against the numbers printed in the manuscript

Definitions
  group      FOV (BBBC039, FMD) or cell group (BioSR); FMD and BioSR group values are the
             collaborator's group means in paired_group_metrics.csv
  accepted   the round(0.7 N) lowest-risk groups (35/50, 21/30, 19/27)
  reduction  100 (1 - mean error of accepted groups / mean error of all groups)
  rho        Spearman rank correlation between group risk and group error; 95% interval from
             10,000 bootstrap resamples of groups (percentiles 2.5 and 97.5)
  rho_within the same after removing the composition variable, recomputed inside every bootstrap
             replicate. FMD and BioSR: stratum means of risk and of error are subtracted (imaging
             domain, structure class). BBBC039: partial rank correlation given the number of
             reference nuclei per field (ranks of risk and of error regressed on the rank of the
             nucleus count), because most plates hold too few FOVs to centre within plate.
"""
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = pathlib.Path(__file__).resolve().parent.parent
SRC = HERE / "data" / "fig2_source"
OUT = HERE / "data"
B, SEED = 10_000, 20261002

SEG = [("task_error", "1 − Dice"),
       ("object_count_rel_error", "Object count"),
       ("complete_object_miss_rate", "Missed-object rate"),
       ("foreground_area_rel_error", "Foreground area"),
       ("mean_object_area_rel_error", "Mean object area"),
       ("instance_f1_error", "1 − F1")]
DEN = [("task_l1", "Pixel L1"),
       ("roi_mean_intensity_rel_error", "ROI mean fluorescence"),
       ("strong_signal_area_rel_error", "Strong-signal area"),
       ("integrated_fluorescence_rel_error", "Integrated fluorescence"),
       ("background_corrected_sbr_rel_error", "Signal-to-background")]
SR = [("task_l1", "Pixel L1"),
      ("fwhm_rel_error", "Filament width (FWHM)"),
      ("endpoint_count_rel_error", "Skeleton endpoints"),
      ("filament_continuity_abs_error", "Filament continuity"),
      ("skeleton_length_rel_error", "Skeleton length"),
      ("branch_count_rel_error", "Branch count"),
      ("high_frequency_energy_rel_error", "High-frequency energy")]

# gallery cases: (figure, letter, group id, image selector, label printed in the old caption)
CASES = [
    (3, "a", "20626:C23_s2_w1", None), (3, "b", "20630:F03_s5_w1", None),
    (3, "c", "20607:J17_s1_w1", None), (3, "d", "20625:F12_s8_w1", None),
    (3, "e", "20592:C14_s8_w1", None), (3, "f", "20633:P21_s4_w1", None),
    (4, "a", "Confocal_BPAE:fov_12", "Confocal_BPAE_B__fov_12__HV110_P0500510027"),
    (4, "b", "Confocal_MICE:fov_3", "Confocal_MICE__fov_3__HV115_P0500510022"),
    (4, "c", "Confocal_FISH:fov_17", "Confocal_FISH__fov_17__HV140_P100510018"),
    (4, "d", "TwoPhoton_BPAE:fov_19", "TwoPhoton_BPAE_R__fov_19__WL780_P05_HV130_0180039"),
    (4, "e", "TwoPhoton_BPAE:fov_1", "TwoPhoton_BPAE_B__fov_1__WL780_P05_HV130_0022"),
    (4, "f", "TwoPhoton_MICE:fov_13", "TwoPhoton_MICE__fov_13__WL780_P05_HV130_0320037"),
    (5, "a", "Microtubules:Cell_023", "level_02"), (5, "b", "F-actin:Cell_022", "level_02"),
    (5, "c", "F-actin:Cell_033", "level_02"), (5, "d", "Microtubules:Cell_025", "level_02"),
    (5, "e", "Microtubules:Cell_022", "level_02"), (5, "f", "F-actin:Cell_036", "level_01"),
]


def spearman_rows(a, b):
    """Row-wise Spearman correlation of two (B, n) arrays."""
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra -= ra.mean(axis=1, keepdims=True)
    rb -= rb.mean(axis=1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1))
    return np.where(den > 0, (ra * rb).sum(axis=1) / np.where(den > 0, den, 1), np.nan)


def partial_spearman_rows(a, b, z):
    """Row-wise partial Spearman correlation of a and b given z, for (B, n) arrays."""
    ra, rb, rz = rankdata(a, axis=1), rankdata(b, axis=1), rankdata(z, axis=1)
    for r in (ra, rb, rz):
        r -= r.mean(axis=1, keepdims=True)
    vz = (rz ** 2).sum(axis=1, keepdims=True)
    ea = ra - rz * (ra * rz).sum(axis=1, keepdims=True) / vz
    eb = rb - rz * (rb * rz).sum(axis=1, keepdims=True) / vz
    den = np.sqrt((ea ** 2).sum(axis=1) * (eb ** 2).sum(axis=1))
    return np.where(den > 0, (ea * eb).sum(axis=1) / np.where(den > 0, den, 1), np.nan)


def centre(v, codes, n_codes):
    """Subtract stratum means, row-wise for (B, n) arrays."""
    out = np.empty_like(v, dtype=float)
    for i in range(v.shape[0]):
        s = np.bincount(codes[i], weights=v[i], minlength=n_codes)
        c = np.bincount(codes[i], minlength=n_codes)
        out[i] = v[i] - (s / np.maximum(c, 1))[codes[i]]
    return out


def correlations(df, cols, task, strata, rng, covariate=None):
    n = len(df)
    idx = rng.integers(0, n, size=(B, n))
    risk = df["risk"].to_numpy()
    rows = []
    if strata is not None:
        codes, uniq = pd.factorize(df[strata])
        cb = codes[idx]
        risk_c = centre(risk[idx], cb, len(uniq))
        risk_c0 = centre(risk[None, :], codes[None, :], len(uniq))
    for col, label in cols:
        e = df[col].to_numpy()
        rho = spearman_rows(risk[None, :], e[None, :])[0]
        boot = spearman_rows(risk[idx], e[idx])
        row = dict(task=task, column=col, readout=label, n_groups=n, rho=rho,
                   rho_lo=np.nanpercentile(boot, 2.5), rho_hi=np.nanpercentile(boot, 97.5))
        if strata is not None:
            e_c0 = centre(e[None, :], codes[None, :], len(uniq))
            bw = spearman_rows(risk_c, centre(e[idx], cb, len(uniq)))
            row.update(rho_within=spearman_rows(risk_c0, e_c0)[0],
                       rho_within_lo=np.nanpercentile(bw, 2.5), rho_within_hi=np.nanpercentile(bw, 97.5))
        elif covariate is not None and col != covariate:
            z = df[covariate].to_numpy(dtype=float)
            bw = partial_spearman_rows(risk[idx], e[idx], z[idx])
            row.update(rho_within=partial_spearman_rows(risk[None, :], e[None, :], z[None, :])[0],
                       rho_within_lo=np.nanpercentile(bw, 2.5), rho_within_hi=np.nanpercentile(bw, 97.5))
        rows.append(row)
    return rows


def rank_accept(df):
    df = df.sort_values("risk", kind="mergesort").reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    df["accepted"] = (df["rank"] <= round(0.7 * len(df))).astype(int)
    return df


def reduction(df, col):
    return 100 * (1 - df.loc[df.accepted == 1, col].mean() / df[col].mean())


def main():
    rng = np.random.default_rng(SEED)
    se = pd.read_csv(SRC / "sample_endpoints.csv")
    pg = pd.read_csv(SRC / "paired_analysis_denoising_super_resolution" / "paired_group_metrics.csv")
    report, corr = [], []

    # ---------------- Fig. 3: BBBC039 (one image per FOV) ----------------
    s = se[se.task == "segmentation"].copy()
    seg = pd.DataFrame({
        "group_id": s.group_id, "fov": s.group_id.str.split(":").str[1], "plate": s.domain_id.astype(str),
        "risk": s.risk_score, "task_error": s.task_error,
        "object_count_rel_error": s.object_count_rel_error,
        "complete_object_miss_rate": s.complete_object_miss_rate,
        "foreground_area_rel_error": s.foreground_area_rel_error,
        "mean_object_area_rel_error": s.mean_object_area_rel_error,
        "instance_f1_error": s.instance_f1_error,
        "nuclei_reference": s.object_count_ref.astype(int), "nuclei_predicted": s.object_count_pred.astype(int),
        "unmatched_reference_nuclei": s.false_negative_instances.astype(int),
        "unmatched_predicted_nuclei": s.false_positive_instances.astype(int)})
    seg = rank_accept(seg)
    seg.to_csv(OUT / "fig3_groups.csv", index=False)
    corr += correlations(seg, SEG + [("nuclei_reference", "Nuclei per field (reference)")], "segmentation", None, rng,
                         covariate="nuclei_reference")
    dens = {c: spearman_rows(seg.nuclei_reference.to_numpy()[None, :], seg[c].to_numpy()[None, :])[0] for c, _ in SEG}

    # ---------------- Fig. 4: FMD ----------------
    d = pg[pg.task == "denoising"]
    den = d.pivot_table(index=["group_id", "domain_id", "group_risk", "task_l1", "frozen_accepted_70", "valid_images"],
                        columns="endpoint", values="endpoint_error").reset_index()
    den = den.rename(columns={"group_risk": "risk", "domain_id": "domain"})
    den = rank_accept(den)
    assert (den.accepted == den.frozen_accepted_70).all(), "FMD acceptance differs from the supplied table"
    den.drop(columns="frozen_accepted_70").to_csv(OUT / "fig4_groups.csv", index=False)
    corr += correlations(den, DEN, "denoising", "domain", rng)

    di = se[se.task == "denoising"].copy()
    di = di.merge(den[["group_id", "rank", "accepted"]], on="group_id")
    den_img = pd.DataFrame({
        "sample_id": di.sample_id, "group_id": di.group_id, "domain": di.domain_id,
        "image_risk": di.risk_score, "image_l1": di.task_error,
        "roi_mean_pred": di.roi_mean_intensity_pred, "roi_mean_ref": di.roi_mean_intensity_ref,
        "roi_signed_error": di.roi_mean_intensity_pred / di.roi_mean_intensity_ref - 1,
        "roi_abs_error": di.roi_mean_intensity_rel_error,
        "fov_rank": di["rank"], "fov_accepted": di.accepted})
    den_img.to_csv(OUT / "fig4_images.csv", index=False)

    # ---------------- Fig. 5: BioSR ----------------
    q = pg[pg.task == "super_resolution"]
    sr = q.pivot_table(index=["group_id", "domain_id", "group_risk", "task_l1", "frozen_accepted_70", "valid_images"],
                       columns="endpoint", values="endpoint_error").reset_index()
    sr = sr.rename(columns={"group_risk": "risk", "domain_id": "structure"})
    sr = rank_accept(sr)
    assert (sr.accepted == sr.frozen_accepted_70).all(), "BioSR acceptance differs from the supplied table"
    sr.drop(columns="frozen_accepted_70").to_csv(OUT / "fig5_groups.csv", index=False)
    corr += correlations(sr, SR, "super_resolution", "structure", rng)

    si = se[se.task == "super_resolution"].copy()
    si = si.merge(sr[["group_id", "rank", "accepted"]], on="group_id")
    sr_img = pd.DataFrame({
        "sample_id": si.sample_id, "group_id": si.group_id, "structure": si.domain_id,
        "image_risk": si.risk_score, "image_l1": si.task_error,
        "fwhm_ref_px": si.fwhm_ref_px, "fwhm_pred_px": si.fwhm_pred_px, "fwhm_rel_error": si.fwhm_rel_error,
        "continuity_abs_error": si.filament_continuity_abs_error,
        "endpoint_count_rel_error": si.endpoint_count_rel_error,
        "cell_rank": si["rank"], "cell_accepted": si.accepted})
    sr_img.to_csv(OUT / "fig5_images.csv", index=False)

    pd.DataFrame(corr).to_csv(OUT / "fig345_rank_correlations.csv", index=False)

    # ---------------- gallery cases ----------------
    cases = []
    for fig, letter, gid, sel in CASES:
        if fig == 3:
            r = seg[seg.group_id == gid].iloc[0]
            cases.append(dict(figure=3, case=letter, group_id=gid, image="", group_risk=r.risk, group_rank=r["rank"],
                              n_groups=len(seg), accepted=r.accepted, image_risk=r.risk, task_error=r.task_error,
                              v1_name="object count signed error", v1=r.nuclei_predicted / r.nuclei_reference - 1,
                              v2_name="foreground area error", v2=r.foreground_area_rel_error,
                              v3_name="1 - F1", v3=r.instance_f1_error,
                              v4_name="complete missed-object rate", v4=r.complete_object_miss_rate,
                              v5_name="unmatched reference nuclei", v5=r.unmatched_reference_nuclei))
        elif fig == 4:
            r = den_img[den_img.sample_id == sel].iloc[0]
            g = den[den.group_id == gid].iloc[0]
            cases.append(dict(figure=4, case=letter, group_id=gid, image=sel, group_risk=g.risk, group_rank=g["rank"],
                              n_groups=len(den), accepted=g.accepted, image_risk=r.image_risk, task_error=r.image_l1,
                              v1_name="ROI mean, denoised", v1=r.roi_mean_pred,
                              v2_name="ROI mean, reference", v2=r.roi_mean_ref,
                              v3_name="ROI signed error", v3=r.roi_signed_error,
                              v4_name="FOV mean ROI error", v4=g.roi_mean_intensity_rel_error,
                              v5_name="images in FOV", v5=g.valid_images))
        else:
            r = sr_img[(sr_img.group_id == gid) & sr_img.sample_id.str.contains(sel)].iloc[0]
            g = sr[sr.group_id == gid].iloc[0]
            cases.append(dict(figure=5, case=letter, group_id=gid, image=sel, group_risk=g.risk, group_rank=g["rank"],
                              n_groups=len(sr), accepted=g.accepted, image_risk=r.image_risk, task_error=r.image_l1,
                              v1_name="continuity abs error", v1=r.continuity_abs_error,
                              v2_name="endpoint count rel error", v2=r.endpoint_count_rel_error,
                              v3_name="FWHM rel error", v3=r.fwhm_rel_error,
                              v4_name="FWHM reference px", v4=r.fwhm_ref_px,
                              v5_name="FWHM predicted px", v5=r.fwhm_pred_px))
    cases = pd.DataFrame(cases)
    cases.to_csv(OUT / "fig345_cases.csv", index=False)

    # ---------------- report ----------------
    report.append("Locked-test tables behind the cohort panels of Figs 3-5\n")
    report.append("70% reductions recomputed from the group tables (must equal Table 1, frozen risk):")
    for name, df, cols in (("BBBC039", seg, SEG), ("FMD", den, DEN), ("BioSR", sr, SR)):
        report.append(f"  {name}: " + "; ".join(f"{lab} {reduction(df, col):+.2f}%" for col, lab in cols))
    report.append("\nSpearman rho, group risk against group error (95% bootstrap interval):")
    for r in corr:
        kind = "partial given nuclei per field" if r["task"] == "segmentation" else "within stratum"
        extra = (f"; {kind} {r['rho_within']:+.3f} [{r['rho_within_lo']:+.3f}, {r['rho_within_hi']:+.3f}]"
                 if "rho_within" in r else "")
        report.append(f"  {r['task']:17s} {r['readout']:30s} {r['rho']:+.3f} [{r['rho_lo']:+.3f}, {r['rho_hi']:+.3f}]{extra}")
    report.append("\nBBBC039")
    report.append(f"  nuclei per field: all {seg.nuclei_reference.mean():.1f}, accepted {seg[seg.accepted == 1].nuclei_reference.mean():.1f}, "
                  f"deferred {seg[seg.accepted == 0].nuclei_reference.mean():.1f}")
    report.append(f"  predicted > reference object count in {(seg.nuclei_predicted > seg.nuclei_reference).sum()} of {len(seg)} FOVs; "
                  f"totals {seg.nuclei_predicted.sum()} predicted, {seg.nuclei_reference.sum()} reference")
    report.append("  Spearman rho, nuclei per field against error: " + "; ".join(f"{lab} {dens[c]:+.3f}" for c, lab in SEG))
    report.append(f"  FOVs with non-zero complete missed-object rate: {(seg.complete_object_miss_rate > 0).sum()}")
    pl = seg.groupby("plate").agg(n=("accepted", "size"), acc=("accepted", "sum"))
    report.append(f"  plates: {len(pl)}; FOVs per plate {pl.n.min()} to {pl.n.max()}; plates with one FOV: {(pl.n == 1).sum()}")
    report.append("\nFMD")
    dom = den.groupby("domain").agg(n=("accepted", "size"), accepted=("accepted", "sum"), l1=("task_l1", "mean"),
                                    roi=("roi_mean_intensity_rel_error", "mean"), risk=("risk", "mean"))
    report.append(dom.round(5).to_string())
    report.append(f"  images with denoised ROI mean below reference: {(den_img.roi_signed_error < 0).sum()} of {len(den_img)}; "
                  f"median signed error {100 * den_img.roi_signed_error.median():.2f}%")
    report.append("\nBioSR")
    st = sr.groupby("structure").agg(n=("accepted", "size"), accepted=("accepted", "sum"), l1=("task_l1", "mean"),
                                     fwhm=("fwhm_rel_error", "mean"), continuity=("filament_continuity_abs_error", "mean"))
    report.append(st.round(5).to_string())
    report.append(f"  images with predicted FWHM above reference: {(sr_img.fwhm_pred_px > sr_img.fwhm_ref_px).sum()} of {len(sr_img)}")
    report.append("\nGallery cases (values from the tables)")
    report.append(cases.round(5).to_string(index=False))
    (OUT / "fig345_data_check.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
