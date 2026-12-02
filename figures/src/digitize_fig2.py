"""SUPERSEDED on 2026-12-01: Figure 2 is now built from the locked-test results (build_fig2_data.py).
Kept for provenance; it writes only to data/archive_digitized/.

Recover the plotted values of Figure 2 from the bitmap embedded in manuscript.pdf.

The original per-group results were not available on this machine, so the 11 x 6 curve
points, the three 95% bands and the random-selection expectation are read back from the
3000 x 3060 px figure:

  * axis calibration   : least-squares line through the detected tick marks of each panel
  * curve points       : centroids of the eroded marker cores (circle = task error,
                         square = downstream measurement)
  * bands              : every band is a polygon with vertices at the 11 acceptance levels.
                         Each image column is classified into the 8 possible alpha
                         composites of the three bands; band edges are the transitions.
                         All columns are then fitted with a piecewise-linear function whose
                         nodes are the 11 acceptance levels (weighted least squares).
  * random expectation : same piecewise-linear fit to the dashed-line pixels

Checks printed at the end compare the 70% readings with the numbers quoted in the
manuscript text. Output: data/archive_digitized/fig2_curves_digitized.csv (+ fig2_digitization_check.txt).
"""
import csv, pathlib
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = pathlib.Path(__file__).resolve().parent.parent
im = np.asarray(Image.open(HERE / "source_images" / "original_fig2.png").convert("RGB")).astype(int)

LEVELS = np.arange(50, 101, 5)
PANELS = {  # panel: (row, col, y tick labels top->bottom, task, dataset, task metric, readout)
    "a": (0, 0, [10, 5, 0, -5, -10, -15], "SEG", "BBBC039", "1 - Dice", "Object count"),
    "b": (0, 1, [20, 10, 0, -10, -20, -30, -40], "SEG", "BBBC039", "1 - Dice", "Foreground area"),
    "c": (1, 0, [20, 10, 0, -10, -20, -30], "DEN", "FMD", "Pixel L1", "ROI mean fluorescence"),
    "d": (1, 1, [20, 0, -20, -40], "DEN", "FMD", "Pixel L1", "Strong-signal area"),
    "e": (2, 0, [25, 20, 15, 10, 5, 0, -5, -10], "SR", "BioSR", "Pixel L1", "Filament width (FWHM)"),
    "f": (2, 1, [30, 20, 10, 0, -10, -20, -30, -40], "SR", "BioSR", "Pixel L1", "Skeleton endpoint count"),
}
LX, BY, TOP = [200, 1672], [891, 1814, 2737], [124, 1047, 1970]   # spine positions (px)
BLUE, ORANGE, GREY = np.array([23, 88, 141]), np.array([159, 58, 28]), np.array([81, 91, 100])
# alpha composites of the three bands over white (B = task band, O = measurement band, G = random band)
COMP = {(): (255, 255, 255), ("B",): (224, 233, 240), ("O",): (242, 229, 225), ("G",): (220, 223, 228),
        ("B", "G"): (194, 205, 216), ("B", "O"): (215, 210, 212), ("G", "O"): (212, 201, 202),
        ("B", "G", "O"): (189, 185, 191)}
KEYS = list(COMP); CCOL = np.array([COMP[k] for k in KEYS])
MEMB = {b: np.array([b in k for k in KEYS]) for b in "BOG"}


def runs(mask):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return []
    cut = np.where(np.diff(idx) > 1)[0] + 1
    return [(seg[0], seg[-1]) for seg in np.split(idx, cut)]


def calibrate(r, c, ylab):
    dark = im.max(axis=2) < 60
    lx, by = LX[c], BY[r]
    top = BY[r - 1] + 40 if r > 0 else 60
    yt = [(a + b) / 2 + top for a, b in runs(dark[top:by + 3, lx - 12:lx - 4].all(axis=1))]
    right = LX[c + 1] - 150 if c == 0 else im.shape[1]
    xt = [(a + b) / 2 + lx - 5 for a, b in runs(dark[by + 5:by + 12, lx - 5:right].all(axis=0))]
    ay, b_y = np.polyfit(yt, ylab, 1)
    ax, b_x = np.polyfit(xt, [50, 60, 70, 80, 90, 100], 1)
    return ax, b_x, ay, b_y


def markers(r, c, cal, colour):
    ax, b_x, ay, b_y = cal
    x0, x1, y0, y1 = LX[c] + 3, LX[c] + 1320, TOP[r] - 5, BY[r] - 2
    sub = im[y0:y1, x0:x1]
    m = np.sqrt(((sub - colour) ** 2).sum(axis=2)) < 40
    core = ndi.binary_erosion(m, structure=np.ones((3, 3)), iterations=5)   # removes the 6 px lines
    lab, n = ndi.label(core)
    out = {}
    for (cy, cx), s in zip(ndi.center_of_mass(core, lab, range(1, n + 1)), ndi.sum(core, lab, range(1, n + 1))):
        if s < 20:
            continue
        lev = int(round((ax * (cx + x0) + b_x) / 5) * 5)
        out[lev] = ay * (cy + y0) + b_y
    return out


def bands(r, c, cal):
    ax, b_x, ay, b_y = cal
    xn = (LEVELS - b_x) / ax
    y_zero = (0 - b_y) / ay
    y0, y1 = TOP[r] + 1, BY[r] - 2
    S = {(b, s): [] for b in "BOG" for s in ("top", "bot")}
    dash = []
    for x in range(int(xn[0]) + 2, int(xn[-1]) - 1):
        if np.min(np.abs(x - xn)) < 15:      # marker columns
            continue
        col = im[y0:y1, x]
        d = np.abs(col[:, None, :] - CCOL[None]).max(axis=2)
        cls, ok = d.argmin(axis=1), d.min(axis=1) <= 3
        good = np.zeros(len(col), bool)
        for a, b in runs(ok):
            seg = cls[a:b + 1]
            cut = np.where(np.diff(seg) != 0)[0] + 1
            for part in np.split(np.arange(a, b + 1), cut):
                if len(part) >= 3:
                    good[part] = True
        yy = np.where(good)[0]
        for band in "BOG":
            m = MEMB[band][cls[yy]]
            if not m.any():
                continue
            k = np.where(m)[0]
            ft, lt = k[0], k[-1]
            if ft > 0:
                S[(band, "top")].append((x, (yy[ft] + yy[ft - 1]) / 2 + y0, yy[ft] - yy[ft - 1] - 1))
            if lt < len(yy) - 1:
                S[(band, "bot")].append((x, (yy[lt] + yy[lt + 1]) / 2 + y0, yy[lt + 1] - yy[lt] - 1))
        for a, b in runs(np.abs(col - GREY).max(axis=1) <= 6):
            yc = (a + b) / 2 + y0
            if abs(yc - y_zero) > 3.2 and b - a + 1 <= 9:
                dash.append((x, yc, 4))

    def fit(pts):
        pts = np.array(pts, float)
        A = np.zeros((len(pts), len(xn)))
        idx = np.clip(np.searchsorted(xn, pts[:, 0]) - 1, 0, len(xn) - 2)
        t = (pts[:, 0] - xn[idx]) / (xn[idx + 1] - xn[idx])
        A[np.arange(len(pts)), idx] = 1 - t
        A[np.arange(len(pts)), idx + 1] = t
        yv = ay * pts[:, 1] + b_y
        w0 = 16.0 / np.maximum(pts[:, 2], 4.0) ** 2      # clean outline (gap <= 4 px) -> weight 1
        w = w0.copy()
        for _ in range(5):
            Aw = np.vstack([A * w[:, None], 1e-4 * np.eye(len(xn)), 1e3 * np.eye(len(xn))[-1]])
            yw = np.concatenate([yv * w, np.zeros(len(xn)), [0]])       # all series are 0 at 100%
            sol = np.linalg.lstsq(Aw, yw, rcond=None)[0]
            resid = A @ sol - yv
            thr = max(3 * np.median(np.abs(resid[w0 > 0.5])) if (w0 > 0.5).any() else 0.3, 0.2)
            w = w0 * (np.abs(resid) < np.maximum(thr, np.abs(ay) * pts[:, 2] / 2))
        return sol

    res = {f"{b}_{s}": fit(p) for (b, s), p in S.items()}
    res["rand"] = fit(dash)
    return res


cal = {p: calibrate(v[0], v[1], v[2]) for p, v in PANELS.items()}
raw = {}
for p, (r, c, *_rest) in PANELS.items():
    raw[p] = dict(task=markers(r, c, cal[p], BLUE), meas=markers(r, c, cal[p], ORANGE), **bands(r, c, cal[p]))

# ---- assemble -------------------------------------------------------------------------------
# square markers are pixel-snapped by the renderer: remove the offset seen at 100% (true value 0)
PUBLISHED_70 = {"task": {"SEG": 3.04, "DEN": 13.04, "SR": 4.82},
                "meas": {"a": -5.38, "b": -7.08, "c": -5.00, "d": -3.45, "e": 11.11, "f": -6.99}}
res_px = {p: 1 / abs(cal[p][2]) for p in PANELS}           # px per percentage point
pairs = {"SEG": ("a", "b"), "DEN": ("c", "d"), "SR": ("e", "f")}
task = {}
for t, (p1, p2) in pairs.items():
    w1, w2 = res_px[p1], res_px[p2]
    series = {}
    for key in ("task", "B_top", "B_bot"):
        vals = []
        for i, lev in enumerate(LEVELS):
            v = []
            for p, w in ((p1, w1), (p2, w2)):
                x = raw[p][key].get(int(lev)) if key == "task" else raw[p][key][i]
                if x is not None:
                    v.append((x, w))
            vals.append(0.0 if lev == 100 else sum(a * b for a, b in v) / sum(b for _, b in v))
        series[key] = vals
    task[t] = series

rows, check = [], []
for p, (r, c, _yl, t, ds, metric, readout) in PANELS.items():
    off = raw[p]["meas"][100]
    for i, lev in enumerate(LEVELS):
        m = raw[p]["meas"][int(lev)] - off
        row = dict(panel=p, task=t, dataset=ds, task_metric=metric, readout=readout, acceptance=int(lev),
                   task_red=task[t]["task"][i], task_lo=task[t]["B_bot"][i], task_hi=task[t]["B_top"][i],
                   meas_red=m, meas_lo=raw[p]["O_bot"][i], meas_hi=raw[p]["O_top"][i],
                   rand_exp=raw[p]["rand"][i], rand_lo=raw[p]["G_bot"][i], rand_hi=raw[p]["G_top"][i])
        if lev == 70:
            check.append(f"panel {p}: task {row['task_red']:+.2f} (published {PUBLISHED_70['task'][t]:+.2f}); "
                         f"measurement {m:+.2f} (published {PUBLISHED_70['meas'][p]:+.2f}); "
                         f"meas 95% [{row['meas_lo']:+.2f}, {row['meas_hi']:+.2f}]; "
                         f"random {row['rand_exp']:+.2f} [{row['rand_lo']:+.2f}, {row['rand_hi']:+.2f}]")
            row["task_red"] = PUBLISHED_70["task"][t]        # pin the two values the text states exactly
            row["meas_red"] = PUBLISHED_70["meas"][p]
        if lev == 100:
            for k in list(row):
                if k.endswith(("_red", "_lo", "_hi", "_exp")):
                    row[k] = 0.0
        rows.append({k: (round(v, 2) + 0.0 if isinstance(v, float) else v) for k, v in row.items()})

ARCH = HERE / "data" / "archive_digitized"
ARCH.mkdir(exist_ok=True)
with open(ARCH / "fig2_curves_digitized.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
note = ["Digitized 70% readings before pinning, against the values quoted in the manuscript:"] + check + [
    "", "Text values for comparison: FMD ROI random -3.7 [-7.4, -0.1]; strong-signal area random -4.5 [-9.1, 0.5];",
    "BioSR FWHM measurement 95% [3.1, 18.5], random 1.0 [-5.5, 8.5].",
    "Resolution (px per percentage point): " + ", ".join(f"{p} {res_px[p]:.1f}" for p in PANELS)]
(ARCH / "fig2_digitization_check.txt").write_text("\n".join(note) + "\n")
print("\n".join(note))
