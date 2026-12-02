"""Figure 3 - BBBC039 segmentation: six accepted cases and the 50-FOV locked test cohort.

a-f  input, segmented output, reference and probability-variance risk map of six accepted FOVs
     (tiles cut from the published figure by crop_gallery.py; insets magnify the circled nuclei)
g-i  1 - Dice, object-count error and nuclei per field against the risk rank of every FOV
j    scaled error of the task metric and the five readouts, FOVs ordered by risk, with the
     Spearman correlation between risk and error
k    accepted and deferred FOVs per imaging plate

Data: data/fig3_groups.csv, data/fig345_rank_correlations.csv, data/fig345_cases.csv
      (written by build_fig345_data.py from the locked-test tables)
Run:  uv run --python 3.11 --with matplotlib --with numpy --with pandas --with pillow python src/make_figure3.py
"""
import numpy as np
from matplotlib.patches import Rectangle

import gallery_common as gc
from gallery_common import ACCEPT, BLUE, DEFER, FS, FS_SMALL, GREY_DARK, ORANGE, Canvas, pct

seg = gc.load("fig3_groups.csv")
corr = gc.load("fig345_rank_correlations.csv")
corr = corr[corr.task == "segmentation"]
cases = gc.load("fig345_cases.csv")
cases = cases[cases.figure == 3].set_index("case")
rho = corr.set_index("column").rho

W, H = 7.2, 6.16
cv = Canvas(W, H)

# ------------------------------------------------------------------ gallery (a-f)
strips = []
for letter, c in cases.iterrows():
    fov = c.group_id.split(":")[1]
    txt = (f"{fov}  ·  risk {c.group_risk:.3f}, rank {int(c.group_rank)}/50  ·  count {pct(c.v1, 0, True)}  ·  "
           f"area {pct(c.v2)}  ·  1 − F1 {c.v3:.2f}  ·  missed {pct(c.v4)}")
    strips.append((letter, bool(c.accepted), txt))


CIRCLE = {}


def inset(ax, r, c, img):
    """Rows e and f: magnify the dashed circle that marks a missed nucleus. The circle is
    located once on the input tile and the same window is used for the four registered tiles."""
    if r < 4:
        return
    if c == 0:
        R, G, B = (img[..., i].astype(int) for i in range(3))
        yy, xx = np.where((R > 200) & (G < 110) & (B > 60) & (B < 170) & (R - G > 110))
        cx, cy = xx.mean(), yy.mean()
        CIRCLE[r] = (cx, cy, np.hypot(xx - cx, yy - cy).mean())
    cx, cy, rad = CIRCLE[r]
    half = 1.22 * rad
    h, w = img.shape[:2]
    crop = img[int(cy - half):int(cy + half), int(cx - half):int(cx + half)]
    size = 0.36                                   # inset width as a fraction of the tile width
    left = cx / w < 0.5                           # put the inset in the upper corner away from the circle
    ins = ax.inset_axes([1 - size - 0.02 if left else 0.02, 1 - size * w / h - 0.03, size, size * w / h])
    ins.imshow(crop, interpolation="nearest", aspect="auto")
    ins.set_xticks([]); ins.set_yticks([])
    for s in ins.spines.values():
        s.set_visible(True); s.set_color("white"); s.set_linewidth(0.6)


X0, Y_TOP, TILE = 0.20, H - 0.19, 0.90
rows, right = gc.gallery(
    cv, 3, X0, Y_TOP, TILE, 596 / 679,
    ["Input", "Segmented output", "Reference", "Risk map, 4p(1 − p)"], strips, tile_hook=inset,
    groups=[(0, 1, "Area preserved"), (2, 3, "Split or merge error"), (4, 5, "Missed nuclei")])

# ------------------------------------------------------------------ cohort column (g-k)
XR, WR = right + 0.82, 1.78                # rank axis
XZ, WZ = XR + WR + 0.10, W - 0.06 - (XR + WR + 0.10)   # side zone (box plots, correlations)
XL = right + 0.14                          # panel letters
case_rank = {k: int(v) for k, v in cases.group_rank.items()}
n, k = len(seg), int(seg.accepted.sum())

h_sc, gap_sc = 0.88, 0.09
y = rows[0][1] - 0.17                      # top of the first scatter (room for the status band)
specs = [("g", 100 * seg.task_error, BLUE, "1 − Dice (%)", rho["task_error"], (1.3, 5.3), "right"),
         ("h", 100 * seg.object_count_rel_error, ORANGE, "Object-count\nerror (%)", rho["object_count_rel_error"], (15, 138), "right"),
         ("i", seg.nuclei_reference, GREY_DARK, "Nuclei per field\n(reference)", rho["nuclei_reference"], (-12, 245), "left")]
for i, (letter, vals, color, ylabel, r, ylim, loc) in enumerate(specs):
    yb = y - h_sc
    ax = cv.axes(XR, yb, WR, h_sc)
    gc.rank_scatter(ax, seg, vals, color, ylabel, cases=case_rank, rho=r, ylim=ylim, rho_loc=loc)
    az = cv.axes(XZ, yb, WZ, h_sc, sharey=ax)
    gc.split_boxes(az, seg, vals, show_labels=(i == 2))
    if i == 0:
        gc.status_strip(ax, n, k)
    if i == 2:
        ax.tick_params(labelbottom=True)
        ax.set_xticks([1, 10, 20, 30, 40, 50])
        ax.set_xlabel("FOV rank by frozen risk (1 = lowest)", labelpad=1.5)
    cv.letter(XL, y - 0.03, letter)
    y = yb - gap_sc

# j: scaled errors in rank order + rank correlation
ROWS = [("task_error", "1 − Dice", BLUE, 1), ("object_count_rel_error", "Object count", ORANGE, 1),
        ("complete_object_miss_rate", "Missed objects", ORANGE, 1), ("foreground_area_rel_error", "Foreground area", ORANGE, 1),
        ("mean_object_area_rel_error", "Mean object area", ORANGE, 1), ("instance_f1_error", "1 − F1", ORANGE, 1),
        ("nuclei_reference", "Nuclei per field", GREY_DARK, 1)]
h_hm = 0.105 * len(ROWS)
y_hm = y - 0.36 - h_hm
ax = cv.axes(XR, y_hm, WR, h_hm)
gc.error_heatmap(ax, seg, ROWS)
ax.set_xticks([1, 10, 20, 30, 40, 50])
ax.set_xlabel("FOV rank by frozen risk", labelpad=1.5)
az = cv.axes(XZ, y_hm, WZ, h_hm)
gc.rho_bars(az, corr, ROWS, within=True)
az.set_xlabel("Spearman ρ", labelpad=1.0)
cv.letter(XL, y_hm + h_hm + 0.03, "j")
az.plot([0.06], [1.085], "D", ms=2.6, mfc="white", mec="black", mew=0.5, transform=az.transAxes, clip_on=False)
az.text(0.15, 1.085, "given density", transform=az.transAxes, fontsize=FS_SMALL, va="center", ha="left")
cv.text(XR, y_hm + h_hm + 0.035, "Scaled per row, low", fontsize=FS_SMALL, va="baseline")
cb = cv.axes(XR + 0.80, y_hm + h_hm + 0.04, 0.36, 0.045)
cb.imshow(np.linspace(0, 1, 64)[None, :], cmap=gc.CMAPS[ORANGE], aspect="auto")
cb.set_xticks([]); cb.set_yticks([])
for s in cb.spines.values():
    s.set_visible(True); s.set_linewidth(0.4)
cv.text(XR + 1.20, y_hm + h_hm + 0.035, "high", fontsize=FS_SMALL, va="baseline")

# k: FOVs per plate
pl = seg.groupby("plate").agg(n=("accepted", "size"), acc=("accepted", "sum")).reset_index().sort_values("plate")
h_k = 0.62
y_k = 0.47
ax = cv.axes(XR, y_k, WR, h_k)
for j, p in enumerate(pl.itertuples()):
    for q in range(p.n):
        ax.add_patch(Rectangle((j - 0.40, q + 0.08), 0.80, 0.84, fc=ACCEPT if q < p.acc else DEFER, ec="none"))
ax.set_xlim(-0.6, len(pl) - 0.4)
ax.set_ylim(0, 5.2)
ax.set_yticks([0, 5])
ax.set_ylabel("FOVs", labelpad=2)
ax.set_xticks(range(len(pl)))
ax.set_xticklabels(pl.plate, rotation=90, fontsize=5.0)
ax.tick_params(axis="x", length=0, pad=1.5)
ax.set_xlabel("Imaging plate", labelpad=2)
cv.letter(XL, y_k + h_k + 0.03, "k")
lx, ly = XZ + 0.05, y_k + h_k - 0.10
for q, (c, lab) in enumerate(((ACCEPT, "Accepted"), (DEFER, "Deferred"))):
    cv.rect(lx, ly - 0.15 * q, 0.07, 0.07, fc=c, ec="none")
    cv.text(lx + 0.11, ly - 0.15 * q + 0.008, lab, fontsize=FS_SMALL, va="baseline")

cv.save("Figure3")
