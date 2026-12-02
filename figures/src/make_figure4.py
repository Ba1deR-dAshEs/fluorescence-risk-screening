"""Figure 4 - FMD denoising: six cases and the 30-FOV locked test cohort.

a-f  input, denoised output, reference and test-time-consistency risk map of six images, with
     the ROI mean fluorescence of the denoised image against the reference (bars; values from
     the locked-test table). Tiles are cut from the published figure by crop_gallery.py.
g,h  pixel L1 and ROI mean fluorescence error against the risk rank of every FOV
i    scaled error of the task metric and the four readouts, FOVs ordered by risk, with the
     Spearman correlation between risk and error (bars) and its within-domain value (diamonds)
j    accepted FOVs, mean ROI error and mean pixel L1 per imaging domain
k    signed ROI error of all 100 images against the reference ROI mean

Data: data/fig4_groups.csv, data/fig4_images.csv, data/fig345_rank_correlations.csv,
      data/fig345_cases.csv (written by build_fig345_data.py)
Run:  uv run --python 3.11 --with matplotlib --with numpy --with pandas --with pillow python src/make_figure4.py
"""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import gallery_common as gc
from gallery_common import ACCEPT, BLUE, DEFER, FS, FS_SMALL, GREY_DARK, HALO, ORANGE, Canvas, pct

den = gc.load("fig4_groups.csv")
img = gc.load("fig4_images.csv")
corr = gc.load("fig345_rank_correlations.csv")
corr = corr[corr.task == "denoising"]
cases = gc.load("fig345_cases.csv")
cases = cases[cases.figure == 4].set_index("case")
rho = corr.set_index("column").rho

MARK = {"Confocal": "o", "TwoPhoton": "^", "WideField": "s"}
marker_of = lambda dom: MARK[dom.split("_")[0]]
DOMAINS = [("Confocal_BPAE", "Confocal BPAE"), ("Confocal_FISH", "Confocal zebrafish"), ("Confocal_MICE", "Confocal mouse"),
           ("TwoPhoton_BPAE", "Two-photon BPAE"), ("TwoPhoton_MICE", "Two-photon mouse"), ("WideField_BPAE", "Widefield BPAE")]
DESC = {"a": "Confocal BPAE, blue", "b": "Confocal mouse brain", "c": "Confocal zebrafish",
        "d": "Two-photon BPAE, red", "e": "Two-photon BPAE, blue", "f": "Two-photon mouse brain"}

W, H = 7.2, 5.66
cv = Canvas(W, H)

# ------------------------------------------------------------------ gallery (a-f)
strips = []
for letter, c in cases.iterrows():
    fov = c.group_id.split(":")[1]
    txt = (f"{DESC[letter]}, {fov}  ·  image risk {c.image_risk:.4f}, L1 {c.task_error:.4f}  ·  "
           f"FOV risk {c.group_risk:.4f}, rank {int(c.group_rank)}/30")
    strips.append((letter, bool(c.accepted), txt))

X0, Y_TOP, TILE, ASPECT = 0.20, H - 0.19, 0.80, 503 / 572
rows, right = gc.gallery(cv, 4, X0, Y_TOP, TILE, ASPECT, ["Input", "Denoised output", "Reference", "Risk map, TTA"],
                         strips, groups=[(0, 2, "Confocal, small ROI bias"), (3, 5, "Two-photon, ROI intensity underestimated")])

# ROI mean fluorescence of each case: denoised against reference
XB, WB = right + 0.14, 0.60
cv.text(XB + WB / 2, Y_TOP + 0.035, "ROI mean", ha="center", va="bottom", fontsize=FS)
for r, (letter, c) in enumerate(cases.iterrows()):
    y_img, y_strip = rows[r]
    ax = cv.axes(XB, y_img + 0.015, WB, y_strip - y_img - 0.27)
    ax.bar([0, 1], [c.v1, c.v2], width=0.56, color=[ORANGE, GREY_DARK], ec="none")
    for x, v in zip((0, 1), (c.v1, c.v2)):
        ax.text(x, v, f"{v:.3f}", ha="center", va="bottom", fontsize=FS_SMALL - 0.4)
    ax.set_xlim(-0.66, 1.66)
    ax.set_ylim(0, max(c.v1, c.v2) * 1.24)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Den.", "Ref."] if r == 5 else [])
    ax.tick_params(axis="x", length=0, pad=1.5)
    cv.text(XB + WB / 2, y_strip - 0.03, pct(c.v3, 1 if abs(c.v3) >= 0.01 else 2, True), ha="center", va="top", fontsize=FS)

# ------------------------------------------------------------------ cohort column (g-k)
XL = XB + WB + 0.10                         # panel letters
XR, WR = XL + 0.74, 1.30                    # rank axis
XZ = XR + WR + 0.09
WZ = W - 0.06 - XZ                          # side zone
case_rank = {k: int(v) for k, v in cases.group_rank.items()}
n, k = len(den), int(den.accepted.sum())
mk = [marker_of(d) for d in den.domain]

h_sc, gap_sc = 0.74, 0.09
y = rows[0][1] - 0.17
specs = [("g", 1e3 * den.task_l1, BLUE, "Pixel L1 (×10$^{-3}$)", rho["task_l1"], (3.2, 18.8), "left",
          {"c": (-1.0, 6.4), "b": (2.6, 6.4)}),
         ("h", 100 * den.roi_mean_intensity_rel_error, ORANGE, "ROI mean\nerror (%)", rho["roi_mean_intensity_rel_error"], (-1.5, 26), "right",
          {"c": (-0.5, 6.6), "b": (3.2, 5.6)})]
for i, (letter, vals, color, ylabel, r, ylim, loc, offs) in enumerate(specs):
    yb = y - h_sc
    ax = cv.axes(XR, yb, WR, h_sc)
    gc.rank_scatter(ax, den, vals, color, ylabel, cases=case_rank, markers=mk, rho=r, ylim=ylim, rho_loc=loc, offsets=offs)
    az = cv.axes(XZ, yb, WZ, h_sc, sharey=ax)
    gc.split_boxes(az, den, vals, show_labels=(i == 1))
    if i == 0:
        gc.status_strip(ax, n, k)
    if i == 1:
        ax.tick_params(labelbottom=True)
        ax.set_xticks([1, 10, 20, 30])
        ax.set_xlabel("FOV rank by frozen risk (1 = lowest)", labelpad=1.5)
    cv.letter(XL, y - 0.03, letter)
    y = yb - gap_sc

# i: scaled errors in rank order + rank correlation
ROWS = [("task_l1", "Pixel L1", BLUE, 1), ("roi_mean_intensity_rel_error", "ROI mean", ORANGE, 1),
        ("strong_signal_area_rel_error", "Strong-signal area", ORANGE, 1),
        ("integrated_fluorescence_rel_error", "Integrated", ORANGE, 1),
        ("background_corrected_sbr_rel_error", "SBR", ORANGE, 1)]
h_hm = 0.105 * len(ROWS)
y_hm = y - 0.42 - h_hm
ax = cv.axes(XR, y_hm, WR, h_hm)
gc.error_heatmap(ax, den, ROWS)
ax.set_xticks([1, 10, 20, 30])
ax.set_xlabel("FOV rank by frozen risk", labelpad=1.5)
az = cv.axes(XZ, y_hm, WZ, h_hm)
gc.rho_bars(az, corr, ROWS, within=True)
az.set_xlabel("Spearman ρ", labelpad=1.0)
az.plot([0.06], [1.115], "D", ms=2.6, mfc="white", mec="black", mew=0.5, transform=az.transAxes, clip_on=False)
az.text(0.15, 1.115, "within domain", transform=az.transAxes, fontsize=FS_SMALL, va="center", ha="left")
cv.letter(XL, y_hm + h_hm + 0.03, "i")
cv.text(XR, y_hm + h_hm + 0.035, "Scaled per row, low", fontsize=FS_SMALL, va="baseline")
cb = cv.axes(XR + 0.79, y_hm + h_hm + 0.04, 0.26, 0.045)
cb.imshow(np.linspace(0, 1, 64)[None, :], cmap=gc.CMAPS[ORANGE], aspect="auto")
cb.set_xticks([]); cb.set_yticks([])
for s in cb.spines.values():
    s.set_visible(True); s.set_linewidth(0.4)
cv.text(XR + 1.09, y_hm + h_hm + 0.035, "high", fontsize=FS_SMALL, va="baseline")

# j: imaging domains - accepted FOVs, mean ROI error, mean pixel L1
dom = den.groupby("domain").agg(n=("accepted", "size"), acc=("accepted", "sum"), l1=("task_l1", "mean"),
                                roi=("roi_mean_intensity_rel_error", "mean"))
XT, WT = XL + 0.02, W - 0.06 - (XL + 0.02)
row_h = 0.098
h_j = row_h * len(DOMAINS)
y_j = y_hm - 0.56 - h_j
ax = cv.axes(XT, y_j, WT, h_j)
ax.set_xlim(0, WT); ax.set_ylim(len(DOMAINS), 0); ax.axis("off")
x_txt, x_sq, x_b1, x_b2, w_bar = 0.14, 0.98, 1.50, 2.07, 0.31
for i, (key, lab) in enumerate(DOMAINS):
    d = dom.loc[key]
    ax.plot([0.06], [i + 0.5], MARK[key.split("_")[0]], ms=3.0, mfc="black", mec="black", mew=0.3)
    ax.text(x_txt, i + 0.5, lab, va="center", ha="left", fontsize=FS_SMALL)
    for q in range(int(d.n)):
        ax.add_patch(Rectangle((x_sq + q * 0.088, i + 0.14), 0.074, 0.72, fc=ACCEPT if q < d.acc else DEFER, ec="none"))
    ax.add_patch(Rectangle((x_b1, i + 0.18), w_bar * d.roi / dom.roi.max(), 0.64, fc=ORANGE, ec="none"))
    ax.text(x_b1 + w_bar * d.roi / dom.roi.max() + 0.03, i + 0.5, f"{100 * d.roi:.1f}", va="center", ha="left", fontsize=FS_SMALL)
    ax.add_patch(Rectangle((x_b2, i + 0.18), w_bar * d.l1 / dom.l1.max(), 0.64, fc=BLUE, ec="none"))
    ax.text(x_b2 + w_bar * d.l1 / dom.l1.max() + 0.03, i + 0.5, f"{1e3 * d.l1:.1f}", va="center", ha="left", fontsize=FS_SMALL)
for x, lab in ((x_sq, "Accepted\nFOVs"), (x_b1, "ROI mean\nerror (%)"), (x_b2, "Pixel L1\n(×10$^{-3}$)")):
    cv.text(XT + x, y_j + h_j + 0.035, lab, fontsize=FS_SMALL, va="bottom", ha="left", linespacing=0.95)
cv.letter(XL, y_j + h_j + 0.06, "j")

# k: signed ROI error of every image against the reference ROI mean
y_k, h_k = 0.36, y_j - 0.36 - 0.26
ax = cv.axes(XR, y_k, WR + 0.09 + WZ, h_k)
ax.axhline(0, color="black", lw=0.5)
for key in MARK:
    s = img.domain.str.startswith(key).to_numpy()
    acc = img.fov_accepted.to_numpy() == 1
    ax.plot(img.roi_mean_ref[s & acc], 100 * img.roi_signed_error[s & acc], MARK[key], ms=2.9, mfc=ORANGE, mec="white", mew=0.3, ls="none")
    ax.plot(img.roi_mean_ref[s & ~acc], 100 * img.roi_signed_error[s & ~acc], MARK[key], ms=2.6, mfc="white", mec=ORANGE, mew=0.65, ls="none")
for letter, c in cases.iterrows():
    ax.plot([c.v2], [100 * c.v3], marker_of(c.group_id.split(":")[0]), ms=4.4, mfc="none", mec="black", mew=0.6)
    off = {"a": (5.5, 2.5), "b": (0, 5.5), "c": (-4, -7.5)}.get(letter, (5.5, -0.5))
    ax.annotate(letter, (c.v2, 100 * c.v3), xytext=off, textcoords="offset points", ha="center", va="center",
                fontsize=FS_SMALL, fontweight="bold", path_effects=HALO)
below = int((img.roi_signed_error < 0).sum())
ax.text(0.98, 0.05, f"{below} of {len(img)} images below zero", transform=ax.transAxes, ha="right", va="bottom", fontsize=FS_SMALL)
ax.set_xlim(0.05, 0.78)
ax.set_ylim(-33, 14)
ax.set_yticks([-30, -20, -10, 0, 10])
ax.set_xlabel("Reference ROI mean (normalized intensity)", labelpad=1.5)
ax.set_ylabel("Signed ROI\nerror (%)")
cv.letter(XL, y_k + h_k - 0.02, "k")

cv.save("Figure4")
