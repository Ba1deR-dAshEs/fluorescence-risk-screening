"""Figure 5 - BioSR super-resolution: six accepted cases and the 27-cell locked test cohort.

a-f  input, super-resolved output, reference and test-time-consistency risk map of six images,
     with the intensity profile along the green cross-section (profiles digitized from the
     published figure by digitize_fig5_profiles.py; tiles cut out by crop_gallery.py)
g-i  pixel L1, filament-width (FWHM) error and continuity error against the risk rank of
     every cell group
j    scaled error of the task metric and the six readouts, cell groups ordered by risk, with
     the Spearman correlation between risk and error (bars) and its within-structure value
k    predicted against reference filament width of all 54 images

Data: data/fig5_groups.csv, data/fig5_images.csv, data/fig5_profiles_digitized.csv,
      data/fig345_rank_correlations.csv, data/fig345_cases.csv
Run:  uv run --python 3.11 --with matplotlib --with numpy --with pandas --with pillow python src/make_figure5.py
"""
import numpy as np
from matplotlib.lines import Line2D

import gallery_common as gc
from gallery_common import BLUE, FS, FS_SMALL, HALO, ORANGE, Canvas, pct

sr = gc.load("fig5_groups.csv")
img = gc.load("fig5_images.csv")
prof = gc.load("fig5_profiles_digitized.csv")
corr = gc.load("fig345_rank_correlations.csv")
corr = corr[corr.task == "super_resolution"]
cases = gc.load("fig345_cases.csv")
cases = cases[cases.figure == 5].set_index("case")
rho = corr.set_index("column").rho
MARK = {"Microtubules": "o", "F-actin": "^"}

W, H = 7.2, 5.72
cv = Canvas(W, H)

# ------------------------------------------------------------------ gallery (a-f)
strips = []
for letter, c in cases.iterrows():
    structure, cell = c.group_id.split(":")
    level = int(c.image.split("_")[1])
    txt = (f"{structure} {cell}, level {level}  ·  risk {c.image_risk:.4f}  ·  continuity {c.v1:.3f}  ·  "
           f"endpoints {pct(c.v2)}  ·  FWHM {pct(c.v3)}  ·  rank {int(c.group_rank)}/27")
    strips.append((letter, bool(c.accepted), txt))

X0, Y_TOP, TILE, ASPECT = 0.20, H - 0.19, 0.80, 451 / 522
rows, right = gc.gallery(cv, 5, X0, Y_TOP, TILE, ASPECT, ["Input", "Super-resolved output", "Reference", "Risk map, TTA"],
                         strips, groups=[(0, 2, "Continuity preserved"), (3, 5, "Filament breakage")])

# intensity profile along the sampled cross-section of each case
XP, WP = right + 0.30, 0.50
cv.text(XP + WP / 2 - 0.08, Y_TOP + 0.035, "Intensity profile", ha="center", va="bottom", fontsize=FS)
xl, yl = XP + WP + 0.20, Y_TOP + 0.075                     # key of the two profile lines, in the header line
cv.fig.add_artist(Line2D([xl / W, (xl + 0.20) / W], [yl / H, yl / H], color=ORANGE, lw=0.9, marker="o", ms=1.5, mec="none",
                         transform=cv.fig.transFigure))
cv.text(xl + 0.25, Y_TOP + 0.035, "output", va="bottom", ha="left", fontsize=FS)
cv.fig.add_artist(Line2D([(xl + 0.68) / W, (xl + 0.88) / W], [yl / H, yl / H], color="black", lw=0.8, ls=(0, (3.2, 1.6)),
                         transform=cv.fig.transFigure))
cv.text(xl + 0.93, Y_TOP + 0.035, "reference", va="bottom", ha="left", fontsize=FS)
for r, letter in enumerate(cases.index):
    y_img, y_strip = rows[r]
    p = prof[prof.case == letter]
    ax = cv.axes(XP, y_img + 0.03, WP, y_strip - y_img - 0.07)
    ax.plot(p.offset_px, p.reference, color="black", lw=0.8, ls=(0, (3.2, 1.6)))
    ax.plot(p.offset_px, p.restored, color=ORANGE, lw=0.9, marker="o", ms=1.5, mec="none")
    lo, hi = min(p.reference.min(), p.restored.min()), max(p.reference.max(), p.restored.max())
    ax.set_ylim(lo - 0.06 * (hi - lo), hi + 0.08 * (hi - lo))
    ax.set_xlim(-13, 13)
    ax.set_xticks([-10, 0, 10])
    ax.set_xticklabels(["−10", "0", "10"] if r == 5 else [])
    step = 0.2 if hi - lo > 0.45 else 0.1 if hi - lo > 0.22 else 0.05
    ticks = np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:.2f}" if step < 0.1 else f"{t:.1f}" for t in ticks], fontsize=FS_SMALL - 0.3)
    ax.tick_params(axis="both", length=1.8, pad=1.5)
    if r == 5:
        ax.set_xlabel("Offset (px)", labelpad=1.5)

# ------------------------------------------------------------------ cohort column (g-k)
XL = XP + WP + 0.12
XR, WR = XL + 0.74, 1.30
XZ = XR + WR + 0.09
WZ = W - 0.06 - XZ
case_rank = {k: int(v) for k, v in cases.group_rank.items()}
n, k = len(sr), int(sr.accepted.sum())
mk = [MARK[s] for s in sr.structure]

h_sc, gap_sc = 0.67, 0.09
y = rows[0][1] - 0.17
UP, DOWN = 6.2, -6.4                         # label above or below the symbol (points)
specs = [("g", 1e3 * sr.task_l1, BLUE, "Pixel L1 (×10$^{-3}$)", rho["task_l1"], (3.5, 39), "left",
          {"f": (1.5, DOWN), "b": (2.0, UP), "d": (-2.0, UP), "a": (0, DOWN), "e": (0, UP), "c": (2.0, DOWN)}),
         ("h", 100 * sr.fwhm_rel_error, ORANGE, "FWHM\nerror (%)", rho["fwhm_rel_error"], (1.5, 30), "left",
          {"f": (1.5, DOWN), "b": (0, UP), "d": (-3.0, UP), "a": (0, DOWN), "e": (2.0, UP), "c": (2.0, UP)}),
         ("i", sr.filament_continuity_abs_error, ORANGE, "Continuity\nerror", rho["filament_continuity_abs_error"], (-0.03, 0.25), "right",
          {"f": (4.5, 3.0), "b": (0, UP), "d": (0, UP), "a": (-1.5, UP), "e": (0, UP), "c": (2.5, UP)})]
for i, (letter, vals, color, ylabel, r, ylim, loc, offs) in enumerate(specs):
    yb = y - h_sc
    ax = cv.axes(XR, yb, WR, h_sc)
    gc.rank_scatter(ax, sr, vals, color, ylabel, cases=case_rank, markers=mk, rho=r, ylim=ylim, rho_loc=loc, offsets=offs)
    az = cv.axes(XZ, yb, WZ, h_sc, sharey=ax)
    gc.split_boxes(az, sr, vals, show_labels=(i == 2))
    if i == 0:
        gc.status_strip(ax, n, k)
    if i == 2:
        ax.tick_params(labelbottom=True)
        ax.set_xticks([1, 5, 10, 15, 20, 25])
        ax.set_xlabel("Cell-group rank by frozen risk (1 = lowest)", labelpad=1.5)
    cv.letter(XL, y - 0.03, letter)
    y = yb - gap_sc

# j: scaled errors in rank order + rank correlation
ROWS = [("task_l1", "Pixel L1", BLUE, 1), ("fwhm_rel_error", "Filament width", ORANGE, 1),
        ("endpoint_count_rel_error", "Endpoints", ORANGE, 1), ("filament_continuity_abs_error", "Continuity", ORANGE, 1),
        ("skeleton_length_rel_error", "Skeleton length", ORANGE, 1), ("branch_count_rel_error", "Branch count", ORANGE, 1),
        ("high_frequency_energy_rel_error", "HF energy", ORANGE, 1)]
h_hm = 0.098 * len(ROWS)
y_hm = y - 0.42 - h_hm
ax = cv.axes(XR, y_hm, WR, h_hm)
gc.error_heatmap(ax, sr, ROWS)
ax.set_xticks([1, 5, 10, 15, 20, 25])
ax.set_xlabel("Cell-group rank by frozen risk", labelpad=1.5)
az = cv.axes(XZ, y_hm, WZ, h_hm)
gc.rho_bars(az, corr, ROWS, within=True)
az.set_xlabel("Spearman ρ", labelpad=1.0)
az.plot([0.04], [1.085], "D", ms=2.6, mfc="white", mec="black", mew=0.5, transform=az.transAxes, clip_on=False)
az.text(0.12, 1.085, "within structure", transform=az.transAxes, fontsize=FS_SMALL - 0.3, va="center", ha="left")
cv.letter(XL, y_hm + h_hm + 0.03, "j")
cv.text(XR, y_hm + h_hm + 0.035, "Scaled per row, low", fontsize=FS_SMALL, va="baseline")
cb = cv.axes(XR + 0.79, y_hm + h_hm + 0.04, 0.26, 0.045)
cb.imshow(np.linspace(0, 1, 64)[None, :], cmap=gc.CMAPS[ORANGE], aspect="auto")
cb.set_xticks([]); cb.set_yticks([])
for s in cb.spines.values():
    s.set_visible(True); s.set_linewidth(0.4)
cv.text(XR + 1.09, y_hm + h_hm + 0.035, "high", fontsize=FS_SMALL, va="baseline")

# k: predicted against reference filament width, all images
y_k = 0.36
h_k = y_hm - 0.30 - 0.20 - y_k
ax = cv.axes(XR, y_k, WR, h_k)
lim = (3.7, 6.6)
ax.plot(lim, lim, color="black", lw=0.5)
acc = img.cell_accepted.to_numpy() == 1
for key, m in MARK.items():
    s = (img.structure == key).to_numpy()
    ax.plot(img.fwhm_ref_px[s & acc], img.fwhm_pred_px[s & acc], m, ms=2.9, mfc=ORANGE, mec="white", mew=0.3, ls="none")
    ax.plot(img.fwhm_ref_px[s & ~acc], img.fwhm_pred_px[s & ~acc], m, ms=2.6, mfc="white", mec=ORANGE, mew=0.65, ls="none")
for letter, c in cases.iterrows():
    ax.plot([c.v4], [c.v5], MARK[c.group_id.split(":")[0]], ms=4.4, mfc="none", mec="black", mew=0.6)
    off = {"a": (0, -6.2), "b": (-5.5, 1.5), "c": (5.5, -2.5), "d": (-6, 1.5), "e": (0, 6.2), "f": (6, -1)}[letter]
    ax.annotate(letter, (c.v4, c.v5), xytext=off, textcoords="offset points", ha="center", va="center",
                fontsize=FS_SMALL, fontweight="bold", path_effects=HALO)
ax.set_xlim(*lim); ax.set_ylim(*lim)
ax.set_xticks([4, 5, 6]); ax.set_yticks([4, 5, 6])
ax.set_xlabel("Reference width (px)", labelpad=1.5)
ax.set_ylabel("Predicted\nwidth (px)")
cv.letter(XL, y_k + h_k - 0.02, "k")
above = int((img.fwhm_pred_px > img.fwhm_ref_px).sum())
xt = XZ - 0.02
cv.text(xt, y_k + h_k - 0.09, f"{above} of {len(img)} images\nabove identity", fontsize=FS_SMALL, va="top", ha="left", linespacing=1.0)
for j, (key, m) in enumerate(MARK.items()):
    cv.fig.add_artist(Line2D([(xt + 0.04) / W], [(y_k + 0.335 - 0.125 * j) / H], marker=m, ms=3.2, mfc="black", mec="black",
                             mew=0.3, ls="none", transform=cv.fig.transFigure))
    cv.text(xt + 0.12, y_k + 0.31 - 0.125 * j, key, fontsize=FS_SMALL, va="baseline")

cv.save("Figure5")
