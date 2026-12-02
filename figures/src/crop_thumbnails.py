"""Crop real microscopy thumbnails for Figure 1 from the images embedded in manuscript.pdf (Figs 3-5).

Every thumbnail is an unmodified sub-window of a published panel (same window for all four
columns of a field of view, so input / output / reference / risk map stay registered).
"""
import pathlib, sys
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent.parent
SRC, DST = HERE / "source_images", HERE / "assets"
# (file, tile size, column x-origins, row y-origin, sub-window as fractions x0,y0,x1,y1)
JOBS = {
    # BBBC039 F03_s5_w1 (Fig. 3e-h, accepted success)
    "seg": ("original_fig3.png", 683, [129, 885, 1640, 2395], 778, (0.235, 0.235, 0.990, 0.990)),
    # FMD Confocal_MICE:fov_3 (Fig. 4 r2, accepted success)
    "den": ("original_fig4.png", 576, [99, 839, 1579, 2319], 775, (0.290, 0.290, 0.992, 0.992)),
    # BioSR Microtubules:Cell_023 (Fig. 5 r1, accepted success)
    "sr": ("original_fig5.png", 526, [124, 864, 1604, 2344], 68, (0.235, 0.235, 0.990, 0.990)),
}
NAMES = ["input", "output", "reference", "risk"]
for task, (fname, size, xs, y, (fx0, fy0, fx1, fy1)) in JOBS.items():
    im = Image.open(SRC / fname).convert("RGB")
    for name, x in zip(NAMES, xs):
        box = (round(x + fx0 * size), round(y + fy0 * size), round(x + fx1 * size), round(y + fy1 * size))
        im.crop(box).save(DST / f"{task}_{name}.png")
        print(task, name, box)
