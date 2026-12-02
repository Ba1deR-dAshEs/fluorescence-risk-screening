"""Figure 2 - task-error reduction versus downstream-measurement error reduction.

a-f  error reduction against nominal acceptance for the six primary readouts
     (data/fig2_curves.csv; one common y axis so the six panels compare directly)
g    all 15 readouts at the 70% acceptance target (data/table1_readouts.csv = manuscript Table 1)

Both tables are written by build_fig2_data.py from the locked-test results in data/fig2_source/.

Run:  uv run --python 3.11 --with matplotlib --with numpy python src/make_figure2.py
Options (environment variables)
  FIG_OUT            folder to write to (default: the project folder)
  FIG2_SEG_CONTROL   "matched" (default; plate-matched random selection for BBBC039, as in the
                     original figure) or "unstratified" (as the original caption described it)
"""
import csv, os, pathlib
from collections import defaultdict
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import style
from style import BLUE, ORANGE, GREY_DARK, FS, FS_SMALL, FS_LETTER

style.apply()
HERE = pathlib.Path(__file__).resolve().parent.parent
OUT = pathlib.Path(os.environ.get("FIG_OUT", HERE))
SEG_CONTROL = os.environ.get("FIG2_SEG_CONTROL", "matched")
assert SEG_CONTROL in ("matched", "unstratified")

curves = defaultdict(lambda: defaultdict(list))
with open(HERE / "data" / "fig2_curves.csv") as fh:
    for row in csv.DictReader(fh):
        for k, v in row.items():
            if k.endswith(("_red", "_lo", "_hi", "_exp")) or k in ("acceptance", "accepted_groups", "n_groups"):
                curves[row["panel"]][k].append(float(v))
if SEG_CONTROL == "unstratified":
    for p in ("a", "b"):
        curves[p]["rand_lo"], curves[p]["rand_hi"] = curves[p]["urand_lo"], curves[p]["urand_hi"]
        curves[p]["rand_exp"] = [0.0] * len(curves[p]["acceptance"])
table = defaultdict(list)
with open(HERE / "data" / "table1_readouts.csv") as fh:
    for row in csv.DictReader(fh):
        table[row["task"]].append(row)

ROWS = [("SEG", "Segmentation (BBBC039)", ("a", "b"), "1 − Dice"),
        ("DEN", "Denoising (FMD)", ("c", "d"), "Pixel L1"),
        ("SR", "Super-resolution (BioSR)", ("e", "f"), "Pixel L1")]
SHORT = {"a": "Object count", "b": "Foreground area", "c": "ROI mean fluorescence",
         "d": "Strong-signal area", "e": "Filament width (FWHM)", "f": "Skeleton endpoint count"}
YLIM = (-50, 36)
DODGE = 0.55                           # horizontal offset of the two series (% acceptance)
BAND = "#DDE1E7"                       # random-selection range
XLIM_G = (-33, 66)

W, H = 7.2, 6.28                       # inches (183 mm wide)
fig = plt.figure(figsize=(W, H))
x_a, w_curve, gap = 0.56, 1.86, 0.13   # curve columns
x_g_lab, x_g, w_g = 4.62, 5.80, 1.34   # forest column
h_row, v_gap, y_bottom = 1.48, 0.30, 0.98
halo = [pe.withStroke(linewidth=1.6, foreground="white")]
TASK_LINE = dict(color=BLUE, lw=1.2, marker="o", ms=3.3, mec="white", mew=0.45)
MEAS_LINE = dict(color=ORANGE, lw=1.2, marker="s", ms=3.3, mec="white", mew=0.45)


def inch_axes(x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def letter(ax, s, dx=-0.30, dy=0.03):
    bb = ax.get_position()
    fig.text(bb.x0 + dx / W, bb.y1 + dy / H, s, fontsize=FS_LETTER, fontweight="bold", va="bottom", ha="left")


for r, (task, row_label, panels, metric) in enumerate(ROWS):
    y0 = y_bottom + (2 - r) * (h_row + v_gap)
    # ---------------- risk-coverage panels ----------------
    for c, p in enumerate(panels):
        ax = inch_axes(x_a + c * (w_curve + gap), y0, w_curve, h_row)
        d = curves[p]
        x = d["acceptance"]
        assert min(d["meas_lo"] + d["rand_lo"] + d["task_lo"]) > YLIM[0] and max(d["meas_hi"] + d["rand_hi"] + d["task_hi"]) < YLIM[1]
        ax.axhline(0, color="black", lw=0.6, zorder=1)
        ax.axvline(70, color="black", lw=0.6, ls=(0, (1, 2)), zorder=1)
        ax.fill_between(x, d["rand_lo"], d["rand_hi"], color=BAND, lw=0, zorder=2)
        ax.plot(x, d["rand_exp"], color=GREY_DARK, lw=0.8, ls=(0, (4, 2)), zorder=3)
        for key, style_, z, dx in (("task", TASK_LINE, 5, -DODGE), ("meas", MEAS_LINE, 6, DODGE)):
            xs = [v + dx if v < 100 else v for v in x]
            ax.vlines(xs[:-1], d[f"{key}_lo"][:-1], d[f"{key}_hi"][:-1], color=style_["color"], lw=0.75, zorder=z)
            ax.plot(xs, d[f"{key}_red"], zorder=z + 2, clip_on=False, **style_)
        i70 = x.index(70.0)                               # values at the 70% target
        t70, m70 = d["task_red"][i70], d["meas_red"][i70]
        for val, above in ((t70, t70 >= m70), (m70, m70 > t70)):
            ax.annotate(f"{val:+.2f}".replace("-", "−"), (70, val), xytext=(4.5, 4.5 if above else -4.5),
                        textcoords="offset points", ha="left", va="bottom" if above else "top",
                        fontsize=FS_SMALL, path_effects=halo, zorder=12)
        ax.set_xlim(49, 101); ax.set_ylim(*YLIM)
        ax.set_xticks(range(50, 101, 10)); ax.set_xticks(range(55, 100, 10), minor=True)
        ax.set_yticks([-40, -20, 0, 20])
        ax.tick_params(axis="x", which="minor", length=1.4, width=0.5)
        if c == 1:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Error reduction (%)", labelpad=2)
            ax.text(-0.235, 0.5, row_label, transform=ax.transAxes, rotation=90, ha="center", va="center",
                    fontsize=FS + 0.4, fontweight="bold")
        if r < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Nominal acceptance (%)", labelpad=2)
        ax.legend([Line2D([], [], **TASK_LINE), Line2D([], [], **MEAS_LINE)], [metric, SHORT[p]], loc="upper right",
                  bbox_to_anchor=(1.015, 1.03), handlelength=1.9, handletextpad=0.5, labelspacing=0.25, borderpad=0.1)
        letter(ax, p, dx=-0.30 if c == 0 else -0.05)

    # ---------------- 70% summary of every readout ----------------
    rows_t = table[task]
    n = len(rows_t) + 1
    ax = inch_axes(x_g, y0, w_g, h_row)
    ax.axvline(0, color="black", lw=0.6, zorder=1)
    d0 = curves[panels[0]]
    i70 = d0["acceptance"].index(70.0)
    t70, tlo, thi = d0["task_red"][i70], d0["task_lo"][i70], d0["task_hi"][i70]
    ax.axvline(t70, color=BLUE, lw=0.8, alpha=0.55, zorder=1.5)
    ypos = list(range(n - 1, -1, -1))
    ax.add_patch(Rectangle((XLIM_G[0], ypos[0] - 0.5), XLIM_G[1] - XLIM_G[0], 1.0, fc="#EEF3F9", ec="none", zorder=0))
    ax.plot([tlo, thi], [ypos[0]] * 2, color=BLUE, lw=0.9, zorder=3, solid_capstyle="butt")
    ax.plot(t70, ypos[0], "o", color=BLUE, ms=4.0, mec="white", mew=0.45, zorder=4)
    labels = [f"{metric} (task error)"]
    for y, row in zip(ypos[1:], rows_t):
        fz, ad, lo, hi = (float(row[k]) for k in ("frozen", "adapted", "adapted_lo", "adapted_hi"))
        ax.plot([lo, hi], [y - 0.17] * 2, color="black", lw=0.8, zorder=3, solid_capstyle="butt")
        ax.plot(ad, y - 0.17, "D", mfc="white", mec="black", mew=0.8, ms=3.4, zorder=5)
        ax.plot(fz, y + 0.17, "s", color=ORANGE, ms=3.8, mec="white", mew=0.45, zorder=4)
        labels.append(row["readout"] + (f" ({row['panel']})" if row["panel"] else "") + (" †" if row["fallback"] == "1" else ""))
    ax.set_ylim(-0.6, n - 0.4); ax.set_xlim(*XLIM_G)
    ax.set_yticks(ypos); ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([-20, 0, 20, 40, 60])
    if r < 2:
        ax.set_xticklabels([])
    else:
        ax.set_xlabel("Error reduction at 70% acceptance (%)", labelpad=2, x=0.36)
    ax.text(XLIM_G[1] - 1.5, ypos[0], f"$\\mathit{{n}}$ = {d0['accepted_groups'][i70]:.0f}/{d0['n_groups'][i70]:.0f}",
            ha="right", va="center", fontsize=FS_SMALL)
    if r == 0:
        ax.text(-2.0, n - 0.345, "← worse", ha="right", va="bottom", fontsize=FS_SMALL)
        ax.text(2.0, n - 0.345, "better →", ha="left", va="bottom", fontsize=FS_SMALL)
        fig.text((x_g_lab - 0.12) / W, ax.get_position().y1 + 0.03 / H, "g", fontsize=FS_LETTER, fontweight="bold",
                 va="bottom", ha="left")

# ---------------- keys ----------------
lg = fig.add_axes([0.20 / W, 0.04 / H, 4.2 / W, 0.52 / H]); lg.axis("off")
h1 = [Line2D([], [], **TASK_LINE), Line2D([], [], **MEAS_LINE),
      (Line2D([], [], color=BLUE, lw=0, marker="|", ms=7, mew=0.75), Line2D([], [], color=ORANGE, lw=0, marker="|", ms=7, mew=0.75)),
      (Patch(fc=BAND, lw=0), Line2D([], [], color=GREY_DARK, lw=0.8, ls=(0, (4, 2))))]
random_label = ("Stratum-matched random: 95% range and expectation" if SEG_CONTROL == "matched"
                else "Random selection: central 95% range and expectation")
lg.legend(h1, ["Task or pixel error", "Downstream measurement error", "Pointwise 95% group-bootstrap interval", random_label],
          loc="upper left", ncol=2, handlelength=2.0, columnspacing=1.3, labelspacing=0.5, borderpad=0,
          handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)})
lg2 = fig.add_axes([(x_g_lab - 0.02) / W, 0.04 / H, (W - x_g_lab) / W, 0.52 / H]); lg2.axis("off")
h2 = [Line2D([], [], color=BLUE, lw=0.9, marker="o", ms=4.0, mec="white", mew=0.45),
      Line2D([], [], color=ORANGE, lw=0, marker="s", ms=3.8, mec="white", mew=0.45),
      Line2D([], [], color="black", lw=0.8, marker="D", mfc="white", mec="black", mew=0.8, ms=3.4),
      Line2D([], [], lw=0, marker="$†$", color="black", ms=4.5, mew=0)]
lg2.legend(h2, ["Task error, 95% interval", "Frozen task-level risk",
                "Endpoint adapter with fallback, 95% interval", "Adapter disabled: frozen risk used"],
           loc="upper left", ncol=1, handlelength=2.0, labelspacing=0.3, borderpad=0)

out = OUT / ("Figure2" if SEG_CONTROL == "matched" else "Figure2_unstratified_BBBC039")
fig.savefig(f"{out}.pdf"); fig.savefig(f"{out}.svg"); fig.savefig(f"{out}.png", dpi=600)
fig.savefig(f"{out}_preview.png", dpi=200)
print("saved", out)
