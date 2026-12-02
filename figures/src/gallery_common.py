"""Building blocks shared by Figs 3-5: the case gallery (left) and the cohort column (right).

All positions are given in inches from the lower-left corner of the figure, so the three
figures share one grid, one type scale and one colour code:
  blue    task error (1 - Dice or pixel L1)        teal    accepted groups
  orange  downstream readout                        yellow  deferred groups
"""
import os
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from PIL import Image

import style
from style import ACCEPT, BLUE, DEFER, FS, FS_LETTER, FS_SMALL, GREY_DARK, ORANGE

style.apply()
HERE = pathlib.Path(__file__).resolve().parent.parent
OUT = pathlib.Path(os.environ.get("FIG_OUT", HERE))
DATA = HERE / "data"
TILES = HERE / "assets" / "gallery"
NAMES = ["input", "output", "reference", "risk"]
HALO = [pe.withStroke(linewidth=1.4, foreground="white")]
CMAPS = {BLUE: LinearSegmentedColormap.from_list("b", ["#FFFFFF", BLUE]),
         ORANGE: LinearSegmentedColormap.from_list("o", ["#FFFFFF", ORANGE]),
         GREY_DARK: LinearSegmentedColormap.from_list("g", ["#FFFFFF", GREY_DARK])}


class Canvas:
    def __init__(self, width, height):
        self.W, self.H = width, height
        self.fig = plt.figure(figsize=(width, height))

    def axes(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.W, y / self.H, w / self.W, h / self.H], **kw)

    def text(self, x, y, s, **kw):
        return self.fig.text(x / self.W, y / self.H, s, **kw)

    def rect(self, x, y, w, h, **kw):
        self.fig.add_artist(Rectangle((x / self.W, y / self.H), w / self.W, h / self.H,
                                      transform=self.fig.transFigure, **kw))

    def letter(self, x, y, s):
        self.text(x, y, s, fontsize=FS_LETTER, fontweight="bold", va="baseline", ha="left")

    def save(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 600})):
            self.fig.savefig(OUT / f"{name}.{ext}", **kw)
        print("wrote", OUT / name)


def load(name):
    return pd.read_csv(DATA / name)


# ----------------------------------------------------------------------------- gallery
def gallery(cv, fig_no, x0, y_top, tile_w, aspect, headers, strips, gap_x=0.035, strip_h=0.15,
            gap_y=0.035, tile_hook=None, groups=None):
    """Six cases as rows of four registered tiles, each row headed by one line of text.

    strips  list of (letter, accepted flag, text); a small square shows the screening decision
    groups  optional list of (first row, last row, label) drawn as rotated text left of the rows
    Returns the list of (y_bottom, y_top) of the image rows and the right edge of the gallery.
    """
    tile_h = tile_w * aspect
    for c, head in enumerate(headers):
        cv.text(x0 + c * (tile_w + gap_x) + tile_w / 2, y_top + 0.035, head, ha="center", va="bottom", fontsize=FS)
    rows, y = [], y_top
    for r in range(6):
        y_strip = y - strip_h
        y_img = y_strip - tile_h
        letter, accepted, text = strips[r]
        cv.letter(x0, y_strip + 0.045, letter)
        cv.rect(x0 + 0.135, y_strip + 0.043, 0.07, 0.07, fc=ACCEPT if accepted else DEFER, ec="none")
        cv.text(x0 + 0.24, y_strip + 0.05, text, fontsize=FS_SMALL, va="baseline", ha="left")
        for c, name in enumerate(NAMES):
            ax = cv.axes(x0 + c * (tile_w + gap_x), y_img, tile_w, tile_h)
            img = np.asarray(Image.open(TILES / f"fig{fig_no}_r{r + 1}_{name}.png").convert("RGB"))
            ax.imshow(img, interpolation="lanczos", aspect="auto")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(True); s.set_linewidth(0.4)
            if tile_hook is not None:
                tile_hook(ax, r, c, img)
        rows.append((y_img, y_strip))
        y = y_img - gap_y
    if groups:
        for r0, r1, label in groups:
            yc = (rows[r0][1] + rows[r1][0]) / 2
            cv.text(x0 - 0.075, yc, label, rotation=90, ha="center", va="center", fontsize=FS)
            xb = x0 - 0.028
            cv.fig.add_artist(plt.Line2D([xb / cv.W, xb / cv.W], [rows[r1][0] / cv.H, rows[r0][1] / cv.H],
                                         color="black", lw=0.6, transform=cv.fig.transFigure))
    right = x0 + 4 * tile_w + 3 * gap_x
    return rows, right


# ----------------------------------------------------------------------------- cohort column
def status_strip(ax, n, k):
    """Thin band above a rank axis: accepted ranks in teal, deferred ranks in yellow."""
    ax.add_patch(Rectangle((0.5, 1.02), k, 0.06, transform=ax.get_xaxis_transform(), fc=ACCEPT, ec="none", clip_on=False))
    ax.add_patch(Rectangle((k + 0.5, 1.02), n - k, 0.06, transform=ax.get_xaxis_transform(), fc=DEFER, ec="none", clip_on=False))
    ax.text((k + 1) / 2, 1.11, f"Accepted, {k}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=FS_SMALL)
    ax.text(k + 0.5 + (n - k) / 2, 1.11, f"Deferred, {n - k}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=FS_SMALL)


def rank_scatter(ax, df, values, color, ylabel, cases=None, markers=None, rho=None, ylim=None, rho_loc="left",
                 offsets=None):
    """Group value against risk rank. Filled symbols accepted, open symbols deferred."""
    n, k = len(df), int(df.accepted.sum())
    rank, acc = df["rank"].to_numpy(), df.accepted.to_numpy() == 1
    v = np.asarray(values, dtype=float)
    ax.axvline(k + 0.5, color="black", lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.hlines(v.mean(), 0.5, n + 0.5, color=GREY_DARK, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    ax.hlines(v[acc].mean(), 0.5, k + 0.5, color=color, lw=1.1, zorder=2)
    mk = np.array(["o"] * n) if markers is None else np.asarray(markers)
    for m in np.unique(mk):
        s = mk == m
        size = 3.1 if m == "o" else 3.4
        ax.plot(rank[s & acc], v[s & acc], m, ms=size, mfc=color, mec="white", mew=0.35, ls="none", zorder=3)
        ax.plot(rank[s & ~acc], v[s & ~acc], m, ms=size - 0.4, mfc="white", mec=color, mew=0.7, ls="none", zorder=3)
    if cases:
        for letter, r in cases.items():
            i = int(np.where(rank == r)[0][0])
            ax.plot([r], [v[i]], mk[i], ms=4.6, mfc="none", mec="black", mew=0.6, zorder=4)
            off = (offsets or {}).get(letter, (0, 6.2))
            ax.annotate(letter, (r, v[i]), xytext=off, textcoords="offset points", ha="center", va="center",
                        fontsize=FS_SMALL, fontweight="bold", path_effects=HALO, zorder=5)
    if rho is not None:
        x_txt, ha = (0.03, "left") if rho_loc == "left" else (0.97, "right")
        ax.text(x_txt, 0.96, f"ρ = {rho:+.2f}".replace("-", "−"), transform=ax.transAxes, ha=ha, va="top",
                fontsize=FS_SMALL, path_effects=HALO)
    ax.set_xlim(0, n + 1)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.tick_params(labelbottom=False)


def split_boxes(ax, df, values, show_labels=False):
    """Accepted against deferred groups on the y axis of the neighbouring scatter."""
    acc = df.accepted.to_numpy() == 1
    v = np.asarray(values, dtype=float)
    bp = ax.boxplot([v[acc], v[~acc]], positions=[0, 1], widths=0.56, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=0.8), whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5),
                    boxprops=dict(lw=0.5))
    for patch, c in zip(bp["boxes"], (ACCEPT, DEFER)):
        patch.set_facecolor(c)
    ax.plot([0, 1], [v[acc].mean(), v[~acc].mean()], "D", ms=2.6, mfc="white", mec="black", mew=0.5, ls="none", zorder=5)
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Acc.", "Def."] if show_labels else [])
    ax.tick_params(labelleft=False, length=2)
    if not show_labels:
        ax.tick_params(labelbottom=False)


def error_heatmap(ax, df, rows):
    """rows: list of (column, label, colour, scale). Colour runs from the row minimum (white)
    to the 95th percentile (full colour); groups are ordered by risk rank."""
    n, k = len(df), int(df.accepted.sum())
    edges = np.arange(0.5, n + 1.5)
    for i, (col, _, color, _) in enumerate(rows):
        v = df[col].to_numpy(dtype=float)
        lo, hi = v.min(), np.percentile(v, 95)
        z = np.clip((v - lo) / (hi - lo if hi > lo else 1), 0, 1)
        ax.pcolormesh(edges, [i - 0.5, i + 0.5], z[None, :], cmap=CMAPS[color], vmin=0, vmax=1,
                      edgecolors="face", linewidth=0.15)
    ax.axvline(k + 0.5, color="black", lw=0.5, ls=(0, (3, 2)))
    ax.set_xlim(0.5, n + 0.5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows])
    ax.tick_params(axis="y", length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.4)


def rho_bars(ax, corr, rows, within=False, xlim=(-0.95, 0.95)):
    """Spearman rho per heat-map row with its 95% bootstrap interval."""
    c = corr.set_index("column")
    for i, (col, _, color, _) in enumerate(rows):
        r = c.loc[col]
        y = i - 0.14 if within else i
        ax.barh(y, r.rho, height=0.42 if within else 0.56, color=color, ec="none", zorder=2)
        ax.plot([r.rho_lo, r.rho_hi], [y, y], color="black", lw=0.6, zorder=3)
        if within and np.isfinite(r.rho_within):
            ax.plot([r.rho_within_lo, r.rho_within_hi], [i + 0.26, i + 0.26], color="black", lw=0.5, zorder=3)
            ax.plot([r.rho_within], [i + 0.26], "D", ms=2.6, mfc="white", mec="black", mew=0.5, zorder=4)
    ax.axvline(0, color="black", lw=0.5, zorder=1)
    ax.set_xlim(*xlim)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([-0.5, 0.5])
    ax.set_xticklabels(["−0.5", "0.5"])
    ax.set_xticks([0], minor=True)
    ax.tick_params(axis="x", which="minor", length=2.4, width=0.6)
    ax.set_xlabel("Spearman ρ", labelpad=1.5)


def pct(x, digits=1, signed=False):
    s = f"{100 * x:+.{digits}f}" if signed else f"{100 * x:.{digits}f}"
    return s.replace("-", "−") + "%"
