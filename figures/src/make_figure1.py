"""Figure 1 - the five-stage screening and endpoint-calibration pipeline (flat vector schematic).

All microscopy thumbnails are real crops of the manuscript's own Figs 3-5 (assets/, made by
crop_thumbnails.py). Counts, model names, risk definitions and example risk values are the ones
stated in the manuscript; curves and glyphs without numbers are schematic.

Run:  uv run --python 3.11 --with matplotlib --with numpy --with scipy --with pillow python src/make_figure1.py
"""
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon
from PIL import Image
from scipy import ndimage as ndi
import style
from style import BLUE, ORANGE, ACCEPT, DEFER, PANEL, FS, FS_SMALL, FS_LETTER

style.apply()
HERE = pathlib.Path(__file__).resolve().parent.parent
A = HERE / "assets"
W, H = 7.2, 5.86
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.axis("off")
LW = 0.6
GLYPH = "#C9CED6"
GLYPH_D = "#8F97A3"


# ------------------------------------------------------------------ helpers
def img(name):
    return np.asarray(Image.open(A / name).convert("RGB"))


def thumb(arr, x, y, s, lw=0.5, z=3):
    ax.imshow(arr, extent=(x, x + s, y, y + s), zorder=z, interpolation="lanczos")
    ax.add_patch(Rectangle((x, y), s, s, fill=False, ec="black", lw=lw, zorder=z + 0.1))


def arrow(x0, y0, x1, y1, lw=0.7, color="black", style_="-|>,head_width=0.14,head_length=0.30", z=6, cs="arc3"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=z,
                arrowprops=dict(arrowstyle=style_, lw=lw, color=color, shrinkA=0, shrinkB=0,
                                connectionstyle=cs, joinstyle="miter"))


def container(x, y, w, h):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=PANEL, ec="none", zorder=0))


def text(x, y, s, size=FS, ha="left", va="center", weight="normal", **kw):
    return ax.text(x, y, s, fontsize=size, ha=ha, va=va, fontweight=weight, zorder=8, **kw)


def letter(x, y, s, tag):
    text(x, y, s, size=FS_LETTER, weight="bold", va="center")
    text(x + 0.17, y - 0.005, tag, size=FS, va="center")


def unet(x, y, w, h, kind="conv"):
    """Encoder-decoder glyph with skip connections (schematic)."""
    n = 4
    xe = [x + w * (0.07 + 0.105 * i) for i in range(n)]
    xd = [x + w * (0.93 - 0.105 * i) for i in range(n)]
    hs = [h * v for v in (0.66, 0.50, 0.37, 0.27)]
    yc = [y + h * (0.62 - 0.125 * i) for i in range(n)]
    bw = [w * v for v in (0.05, 0.062, 0.075, 0.09)]
    xb, yb, hb, wb = x + w * 0.5, y + h * 0.14, h * 0.19, w * 0.11
    pts = [(a, b) for a, b in zip(xe, yc)] + [(xb, yb)] + [(a, b) for a, b in zip(xd[::-1], yc[::-1])]
    ax.plot(*zip(*pts), color="black", lw=0.55, zorder=4, solid_joinstyle="round")
    for i in range(n):                                   # skip connections
        ax.plot([xe[i] + bw[i] / 2, xd[i] - bw[i] / 2], [yc[i] + hs[i] * 0.28] * 2, color=GLYPH_D, lw=0.45,
                ls=(0, (2.2, 1.6)), zorder=3.5)
    for xs in (xe, xd):
        for i in range(n):
            if kind == "conv":
                ax.add_patch(Rectangle((xs[i] - bw[i] / 2, yc[i] - hs[i] / 2), bw[i], hs[i], fc=GLYPH, ec="black",
                                       lw=0.5, zorder=5))
            else:                                        # transformer block: attention + feed-forward halves
                ax.add_patch(Rectangle((xs[i] - bw[i] / 2, yc[i] - hs[i] / 2), bw[i] / 2, hs[i], fc=GLYPH_D,
                                       ec="black", lw=0.5, zorder=5))
                ax.add_patch(Rectangle((xs[i], yc[i] - hs[i] / 2), bw[i] / 2, hs[i], fc="white", ec="black",
                                       lw=0.5, zorder=5))
    if kind == "conv":
        ax.add_patch(Rectangle((xb - wb / 2, yb - hb / 2), wb, hb, fc=GLYPH, ec="black", lw=0.5, zorder=5))
    else:
        ax.add_patch(Rectangle((xb - wb / 2, yb - hb / 2), wb / 2, hb, fc=GLYPH_D, ec="black", lw=0.5, zorder=5))
        ax.add_patch(Rectangle((xb, yb - hb / 2), wb / 2, hb, fc="white", ec="black", lw=0.5, zorder=5))


def mini_axes(x, y, w, h):
    ax.plot([x, x, x + w], [y + h, y, y], color="black", lw=LW, zorder=5, solid_joinstyle="miter")


# ------------------------------------------------------------------ geometry
S = 0.78                                    # thumbnail edge
ROW_Y = [4.52, 3.58, 2.64]
X_LAB, X_IN, X_MOD, X_PRED = 0.11, 1.08, 1.98, 2.94
X_UNC, X_RISK, X_AGG, X_GRP = 3.98, 4.88, 5.78, 6.56
W_MOD, W_AGG = 0.84, 0.68
TOP_Y0, TOP_Y1 = 2.50, H - 0.04
container(0.04, TOP_Y0, 3.78, TOP_Y1 - TOP_Y0)
container(3.88, TOP_Y0, 3.28, TOP_Y1 - TOP_Y0)
letter(0.11, H - 0.17, "a", "Training: one fixed model per task, 256 × 256 tiled inference")
letter(3.95, H - 0.17, "b", "Validation: reference-free risk, one combination frozen per task")
hy = H - 0.42
for x, s in ((X_IN + S / 2, "Input"), (X_MOD + W_MOD / 2, "Model"), (X_PRED + S / 2, "Prediction"),
             (X_UNC + S / 2, "Uncertainty"), (X_RISK + S / 2, "Risk map"), (X_AGG + W_AGG / 2, "Aggregation"),
             (X_GRP + 0.28, "Group risk")):
    text(x, hy, s, ha="center")

TASKS = [
    dict(key="seg", name="Segmentation", lines=["BBBC039", "U2OS nuclei (Hoechst)", "50 FOVs"],
         model="InstanSeg-style", kind="conv", unc="var", agg=["touching / boundary-", "adjacent foreground"],
         grp="FOV risk", r="0.969"),
    dict(key="den", name="Denoising", lines=["FMD, six imaging", "configurations", "100 images in 30 FOVs"],
         model="Restormer", kind="trans", unc="tta", agg=["all pixels"], grp="FOV risk", r="0.0031"),
    dict(key="sr", name="Super-resolution", lines=["BioSR, F-actin and", "microtubules", "54 images in", "27 cell groups"],
         model="nnU-Net-style U-Net", kind="conv", unc="tta", agg=["all pixels"], grp="Cell-group risk", r="0.0085"),
]
for t, y in zip(TASKS, ROW_Y):
    k = t["key"]
    yc = y + S / 2
    text(X_LAB, y + S - 0.09, t["name"], weight="bold")
    for i, ln in enumerate(t["lines"]):
        text(X_LAB, y + S - 0.25 - 0.125 * i, ln, size=FS_SMALL)
    thumb(img(f"{k}_input.png"), X_IN, y, S)
    arrow(X_IN + S + 0.015, yc, X_MOD - 0.005, yc)
    unet(X_MOD, y + 0.17, W_MOD, S - 0.17, t["kind"])
    text(X_MOD + W_MOD / 2, y + 0.055, t["model"], size=FS_SMALL, ha="center")
    arrow(X_MOD + W_MOD + 0.005, yc, X_PRED - 0.015, yc)
    pred = img(f"{k}_output.png")
    thumb(pred, X_PRED, y, S)
    arrow(X_PRED + S + 0.015, yc, X_UNC - 0.03 if t["unc"] == "var" else X_UNC + 0.085, yc)
    # ---- uncertainty operator
    if t["unc"] == "var":
        px, py, pw, ph = X_UNC + 0.11, y + 0.19, 0.56, 0.40
        mini_axes(px, py, pw, ph)
        p = np.linspace(0, 1, 60)
        ax.plot(px + p * pw, py + 4 * p * (1 - p) * ph * 0.92, color="black", lw=0.9, zorder=5)
        text(X_UNC + S / 2, y + S - 0.055, "variance 4$\\mathit{p}$(1 − $\\mathit{p}$)", size=FS_SMALL, ha="center")
        for v, lab in ((0, "0"), (1, "1")):
            ax.plot([px + v * pw] * 2, [py, py - 0.025], color="black", lw=LW, zorder=5)
            text(px + v * pw, py - 0.075, lab, size=FS_SMALL, ha="center")
        text(px + pw / 2, py - 0.085, r"probability $\mathit{p}$", size=FS_SMALL, ha="center")
    else:
        d, s_ = 0.025, 0.33
        sx_, sy_ = X_UNC + (S - s_ - 7 * d) / 2, y + 0.135
        for j in range(8):
            off = (7 - j) * d
            ax.imshow(pred, extent=(sx_ + off, sx_ + off + s_, sy_ + off, sy_ + off + s_), zorder=3 + 0.05 * j,
                      interpolation="lanczos")
            ax.add_patch(Rectangle((sx_ + off, sy_ + off), s_, s_, fill=False, ec="white", lw=0.8, zorder=3.02 + 0.05 * j))
            ax.add_patch(Rectangle((sx_ + off, sy_ + off), s_, s_, fill=False, ec="black", lw=0.35, zorder=3.03 + 0.05 * j))
        text(X_UNC + S / 2, y + S - 0.055, "8 test-time transforms", size=FS_SMALL, ha="center")
        text(X_UNC + S / 2, y + 0.05, "mean abs. deviation", size=FS_SMALL, ha="center")
    arrow(X_UNC + S + 0.03, yc, X_RISK - 0.015, yc)
    thumb(img(f"{k}_risk.png"), X_RISK, y, S)
    arrow(X_RISK + S + 0.015, yc, X_AGG - 0.005, yc)
    # ---- top-10% aggregation glyph
    nl = len(t["agg"])
    base = y + 0.06 + 0.115 * nl + 0.05
    gx, gw, gh = X_AGG + 0.06, W_AGG - 0.12, y + S - 0.14 - base
    mini_axes(gx, base, gw, gh)
    q = np.linspace(0, 1, 80)
    curve = base + (0.06 + 0.9 * q ** 3.2) * gh
    ax.plot(gx + q * gw, curve, color="black", lw=0.9, zorder=5)
    m = q >= 0.9
    ax.add_patch(Polygon(np.r_[np.c_[gx + q[m] * gw, curve[m]], [[gx + gw, base], [gx + 0.9 * gw, base]]],
                         fc=GLYPH_D, ec="none", zorder=4))
    text(gx + gw + 0.02, y + S - 0.055, "top 10% mean", size=FS_SMALL, ha="right")
    for i, ln in enumerate(t["agg"]):
        text(X_AGG + W_AGG / 2, y + 0.055 + 0.115 * (nl - 1 - i), ln, size=FS_SMALL, ha="center")
    arrow(X_AGG + W_AGG + 0.005, yc, X_GRP - 0.01, yc)
    text(X_GRP + 0.04, yc + 0.15, "mean over", size=FS_SMALL)
    text(X_GRP + 0.04, yc + 0.035, "images", size=FS_SMALL)
    text(X_GRP + 0.04, yc - 0.13, r"$\mathit{r}$ = " + t["r"], size=FS)
    text(X_GRP + 0.04, yc - 0.26, t["grp"], size=FS_SMALL)

# ------------------------------------------------------------------ bottom band
B0, B1 = 0.05, 2.42
XC, XD, XE = (0.04, 1.44), (1.50, 4.20), (4.26, 7.16)
for x0, x1 in (XC, XD, XE):
    container(x0, B0, x1 - x0, B1 - B0)
ly = B1 - 0.14
letter(XC[0] + 0.07, ly, "c", "Independent set")
letter(XD[0] + 0.07, ly, "d", "Calibration cohorts: endpoint-specific adapter")
letter(XE[0] + 0.07, ly, "e", "Locked test: accept or defer, paired evaluation")

# ---- c: definition of the task-level screening benefit (schematic)
cx, cy, cw, ch = XC[0] + 0.33, 0.88, 0.96, 1.10
mini_axes(cx, cy, cw, ch)
q = np.linspace(0.12, 1.0, 60)
e = 0.30 + 0.52 * q ** 2.2
ax.plot(cx + q * cw, cy + e * ch, color=BLUE, lw=1.2, zorder=5)
x70, e70, e100 = 0.70, 0.30 + 0.52 * 0.70 ** 2.2, 0.82
ax.plot([cx + x70 * cw] * 2, [cy, cy + e70 * ch], color="black", lw=0.5, ls=(0, (1, 2)), zorder=4)
ax.plot([cx + x70 * cw, cx + cw], [cy + e100 * ch] * 2, color="black", lw=0.5, ls=(0, (1, 2)), zorder=4)
ax.plot(cx + x70 * cw, cy + e70 * ch, "o", color=BLUE, ms=3.6, mec="white", mew=0.45, zorder=6)
ax.plot(cx + cw, cy + e100 * ch, "o", color=BLUE, ms=3.6, mec="white", mew=0.45, zorder=6)
arrow(cx + x70 * cw, cy + e100 * ch - 0.01, cx + x70 * cw, cy + e70 * ch + 0.045, lw=0.6,
      style_="<|-|>,head_width=0.11,head_length=0.24")
text(cx + x70 * cw - 0.04, cy + (e70 + e100) / 2 * ch, "benefit", size=FS_SMALL, ha="right")
text(cx + cw + 0.03, cy + e100 * ch + 0.085, r"$\bar{e}_{\mathrm{all}}$", ha="right")
text(cx + x70 * cw + 0.05, cy + e70 * ch - 0.06, r"$\bar{e}_{\mathrm{acc}}$", ha="left")
for v, lab in ((x70, "70"), (1.0, "100")):
    ax.plot([cx + v * cw] * 2, [cy, cy - 0.025], color="black", lw=LW, zorder=5)
    text(cx + v * cw, cy - 0.08, lab, size=FS_SMALL, ha="center")
text(cx + cw / 2, cy - 0.20, "Acceptance (%)", size=FS_SMALL, ha="center")
text(cx - 0.09, cy + ch / 2, "Task error of accepted groups", size=FS_SMALL, ha="center", rotation=90)
mc = (XC[0] + XC[1]) / 2
text(mc, 0.44, r"benefit = 100$\,(1-\bar{e}_{\mathrm{acc}}/\bar{e}_{\mathrm{all}})$", ha="center")
text(mc, 0.27, "1 − Dice (segmentation)", size=FS_SMALL, ha="center")
text(mc, 0.15, "pixel L1 (denoising, SR)", size=FS_SMALL, ha="center")

# ---- d: endpoint-specific adapter
dx = XD[0] + 0.10
gy, gh = 1.66, 0.34
rv = np.sort(np.random.default_rng(3).gamma(2.2, 1.0, 11)); rv = rv / rv.max()
for i, v in enumerate(rv):                                   # base risk (schematic bars)
    ax.add_patch(Rectangle((dx + 0.012 + i * 0.033, gy), 0.023, 0.05 + v * (gh - 0.05), fc=GLYPH_D, ec="none", zorder=5))
ax.plot([dx, dx + 0.385], [gy, gy], color="black", lw=LW, zorder=5)
text(dx + 0.19, gy - 0.08, r"base risk $\mathit{r}$", size=FS_SMALL, ha="center")
text(dx + 0.455, gy + gh / 2, "+", ha="center")
ox = dx + 0.53
seg_pred = img("seg_output.png")
sr = np.asarray(Image.open(A / "sr_output.png").convert("L")).astype(float)
n = sr.shape[0]
sub = ndi.gaussian_filter(sr[int(0.46 * n):, int(0.46 * n):], 1.2)
gm = np.hypot(*np.gradient(sub)); gm = np.clip(gm / np.percentile(gm, 99.5), 0, 1)
edge = (plt.cm.gray(gm)[..., :3] * 255).astype(np.uint8)
thumb(seg_pred, ox, gy, gh)
thumb(edge, ox + 0.40, gy, gh)
text(ox + 0.37, 2.115, "Label-free observables", size=FS_SMALL, ha="center")
text(ox + gh / 2, gy - 0.08, "fg / bg", size=FS_SMALL, ha="center")
text(ox + 0.40 + gh / 2, gy - 0.08, "edges, HF", size=FS_SMALL, ha="center")
qx = 3.43                                                    # decision column
fw, fh = 0.56, 0.38
fx, fy = qx - fw / 2, gy - 0.02
arrow(ox + 0.40 + gh + 0.05, gy + gh / 2, fx - 0.11, gy + gh / 2)
mini_axes(fx, fy, fw, fh)
rs = np.random.default_rng(11)
sx = rs.uniform(0.08, 0.95, 16); sy = np.clip(0.12 + 0.72 * sx + rs.normal(0, 0.10, 16), 0.04, 0.98)
ax.plot(fx + sx * fw, fy + sy * fh, "o", color=ORANGE, ms=1.9, mew=0, zorder=5)
ax.plot([fx + 0.03 * fw, fx + 0.98 * fw], [fy + 0.14 * fh, fy + 0.82 * fh], color="black", lw=0.9, zorder=6)
text(qx, 2.115, "Ridge / ranking", size=FS_SMALL, ha="center")
text(qx, fy - 0.075, "adapted score", size=FS_SMALL, ha="center")
text(fx - 0.045, fy + fh / 2, "endpoint error", size=FS_SMALL - 0.7, ha="center", rotation=90)
# grouped cross-validation
gy0, gx0, cw_, ch_ = 0.80, dx + 0.02, 0.17, 0.07
text(dx, 1.36, "Grouped cross-validation", size=FS_SMALL)
for rr in range(5):
    for cc in range(5):
        ax.add_patch(Rectangle((gx0 + cc * (cw_ + 0.015), gy0 + (4 - rr) * (ch_ + 0.022)), cw_, ch_,
                               fc=ORANGE if rr == cc else GLYPH, ec="none", zorder=5))
text(gx0 + 2.5 * (cw_ + 0.015) - 0.0075, gy0 - 0.08, "held-out group blocks", size=FS_SMALL, ha="center")
qy, qw, qh = 1.02, 0.41, 0.25
ax.add_patch(Polygon([(qx - qw, qy), (qx, qy + qh), (qx + qw, qy), (qx, qy - qh)], fc="white", ec="black", lw=LW, zorder=5))
text(qx, qy + 0.05, "CV gain meets", size=FS_SMALL, ha="center")
text(qx, qy - 0.065, "criterion?", size=FS_SMALL, ha="center")
arrow(qx, fy - 0.16, qx, qy + qh + 0.01)
arrow(gx0 + 5 * (cw_ + 0.015) + 0.03, qy, qx - qw - 0.01, qy)
oy, bw_, bh_ = 0.33, 0.70, 0.30
for sgn, lab, l1, l2 in ((-1, "yes", "Freeze the", "endpoint adapter"), (1, "no", "Fall back to", "base risk")):
    xo = qx + sgn * 0.38
    ax.add_patch(FancyBboxPatch((xo - bw_ / 2, oy - bh_ / 2), bw_, bh_, boxstyle="round,pad=0,rounding_size=0.04",
                                fc="white", ec="black", lw=LW, zorder=5))
    text(xo, oy + 0.055, l1, size=FS_SMALL, ha="center")
    text(xo, oy - 0.06, l2, size=FS_SMALL, ha="center")
    arrow(qx + sgn * qw / 2, qy - qh / 2 - 0.005, xo, oy + bh_ / 2 + 0.01)
    text(qx + sgn * 0.37, 0.69, lab, size=FS_SMALL, ha="left" if sgn > 0 else "right")
for i, ln in enumerate(("Fitted to endpoint error", "against references, on", "calibration cohorts only")):
    text(dx, 0.445 - 0.115 * i, ln, size=FS_SMALL)

# ---- e: locked test
ex = XE[0] + 0.10
sx0, sw = ex + 0.36, 1.78
COH = [("SEG", 50, 35, "35 of 50"), ("DEN", 30, 21, "21 of 30"), ("SR", 27, 19, "19 of 27")]
sy = [1.80, 1.64, 1.48]
cell_h = 0.105
for (lab, N, k, cnt), y in zip(COH, sy):
    wcell = sw / N
    for i in range(N):
        ax.add_patch(Rectangle((sx0 + i * wcell + 0.004, y), wcell - 0.008, cell_h, fc=ACCEPT if i < k else DEFER,
                               ec="none", zorder=5))
    text(ex, y + cell_h / 2, lab, size=FS_SMALL)
    text(sx0 + sw + 0.07, y + cell_h / 2, cnt, size=FS_SMALL)
xt = sx0 + 0.7 * sw
ax.plot([xt, xt], [sy[-1] - 0.05, sy[0] + cell_h + 0.05], color="black", lw=0.7, ls=(0, (2, 1.5)), zorder=6)
hy2 = sy[0] + cell_h + 0.12
text(sx0 + 0.35 * sw, hy2, "Accept: lowest-risk 70%", size=FS_SMALL, ha="center")
text(sx0 + 0.85 * sw, hy2, "Defer 30%", size=FS_SMALL, ha="center")
text(sx0 + sw + 0.07, hy2, "accepted", size=FS_SMALL)
arrow(sx0, sy[-1] - 0.10, sx0 + sw, sy[-1] - 0.10, lw=0.6, style_="-|>,head_width=0.11,head_length=0.24")
text(sx0 + sw / 2, sy[-1] - 0.19, "groups ranked by the frozen score, low to high risk", size=FS_SMALL, ha="center")
# paired evaluation on the accepted groups
py0, ps = 0.33, 0.54
text(ex, 1.06, "Paired evaluation on the same accepted groups", size=FS_SMALL)
ax.plot(ex + 0.045, 0.81, "o", color=BLUE, ms=3.6, mec="white", mew=0.45, zorder=6)
text(ex + 0.12, 0.81, "Task error", size=FS_SMALL)
text(ex + 0.12, 0.695, "1 − Dice,", size=FS_SMALL)
text(ex + 0.12, 0.58, "pixel L1", size=FS_SMALL)
ax.plot(ex + 0.045, 0.40, "s", color=ORANGE, ms=3.4, mec="white", mew=0.45, zorder=6)
text(ex + 0.12, 0.40, "15 downstream", size=FS_SMALL)
text(ex + 0.12, 0.285, "readouts", size=FS_SMALL)
lab_img, nlab = ndi.label(np.asarray(Image.open(A / "seg_output.png").convert("L")) > 128)
pal = np.array([[0, 0, 0], [86, 180, 233], [230, 159, 0], [0, 158, 115], [240, 228, 66], [204, 121, 167],
                [213, 94, 0], [0, 114, 178], [170, 170, 170], [120, 200, 160], [250, 190, 150], [150, 140, 220]])
inst = pal[np.where(lab_img > 0, 1 + (lab_img - 1) % (len(pal) - 1), 0)].astype(np.uint8)
den = img("den_output.png"); nd = den.shape[0]
den_roi = den[int(0.36 * nd):int(0.96 * nd), int(0.22 * nd):int(0.82 * nd)]
srp = img("sr_output.png"); ns = srp.shape[0]
sr_roi = srp[int(0.05 * ns):int(0.75 * ns), int(0.05 * ns):int(0.75 * ns)]
px0 = ex + 0.95
PICS = [(inst, ["5 readouts", "count, area, F1"]), (den_roi, ["4 readouts", "intensity, SBR"]),
        (sr_roi, ["6 readouts", "width, topology"])]
for i, (arr, labs) in enumerate(PICS):
    x = px0 + i * (ps + 0.10)
    thumb(arr, x, py0, ps)
    text(x + ps / 2, py0 - 0.08, labs[0], size=FS_SMALL, ha="center")
    text(x + ps / 2, py0 - 0.195, labs[1], size=FS_SMALL, ha="center")
arrow(sx0 + 0.35 * sw, sy[-1] - 0.255, sx0 + 0.35 * sw, 1.125, lw=0.7)

ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal")
import os
OUT = pathlib.Path(os.environ.get("FIG_OUT", HERE))      # set FIG_OUT to render elsewhere (e.g. a local temp folder)
out = OUT / "Figure1"
fig.savefig(f"{out}.pdf"); fig.savefig(f"{out}.svg"); fig.savefig(f"{out}.png", dpi=600)
fig.savefig(OUT / "Figure1_preview.png", dpi=220)
print("saved", out)
