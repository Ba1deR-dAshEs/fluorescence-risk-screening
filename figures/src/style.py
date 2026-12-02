"""Shared look for the redrawn figures: one palette, one type scale, vector text."""
import matplotlib as mpl

BLUE = "#1D5B96"      # task / pixel error
ORANGE = "#C2491D"    # downstream measurement
GREY = "#8D96A3"      # random-selection control
GREY_DARK = "#4B5563"
ACCEPT = "#2A9D8F"    # accepted groups
DEFER = "#E9C46A"     # deferred groups
INK = "#000000"
PANEL = "#F4F5F7"     # container tint
RULE = "#B8BEC8"

FS = 6.6              # base label size (pt) at 183 mm figure width
FS_SMALL = 5.8
FS_LETTER = 9.0


def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": FS,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": INK, "axes.linewidth": 0.6,
        "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.4, "ytick.major.size": 2.4,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False,
        "legend.frameon": False, "legend.fontsize": FS,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "mathtext.default": "regular",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 600, "figure.dpi": 150,
        "hatch.linewidth": 0.5,
    })
