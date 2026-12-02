"""Cut the microscopy panels of Figs 3-5 out of the bitmaps embedded in manuscript.pdf.

The saved prediction arrays were not available, so every gallery image in the redrawn
Figs 3-5 is an unmodified sub-window of a published panel. The same window is used for
the four columns of a case, so input / output / reference / risk map stay registered.
The top strip of each panel is removed because the old panel label "(a)", "(r1a)" ...
was burnt into the pixels there. Overlays that belong to the data display are kept:
the green ROI contours (Fig. 4), the green cross-section lines (Fig. 5) and the dashed
magenta circles around missed nuclei (Fig. 3).

Output: assets/gallery/fig{3,4,5}_r{1..6}_{input,output,reference,risk}.png
"""
import pathlib
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent.parent
SRC, DST = HERE / "source_images", HERE / "assets" / "gallery"
DST.mkdir(parents=True, exist_ok=True)

# x-origins of the four image columns, y-origins of the six rows, tile size (pixels,
# frame included), all measured on the embedded bitmaps
GRID = {
    3: dict(xs=[128, 884, 1639, 2394], ys=[67, 777, 1487, 2197, 2907, 3617], size=685),
    4: dict(xs=[98, 838, 1578, 2318], ys=[67, 774, 1482, 2189, 2896, 3603], size=578),
    5: dict(xs=[123, 863, 1603, 2343], ys=[67, 774, 1482, 2189, 2896, 3603], size=528),
}
FRAME = 3            # pixels of axes frame to drop on every side
# fraction of the tile height removed at the top (burnt-in label and its dark chip)
TOP = {3: 0.125, 4: 0.125, 5: 0.140}
# Windows (x0, y0, x1, y1 as tile fractions) that differ from the default. In Fig. 5 row 3
# the sampled cross-section starts inside the label strip, so the label is avoided by
# cropping from the left instead and the cross-section line is kept in full.
OVERRIDE = {(5, 3): (0.205, 0.0, 1.0, 0.688)}
NAMES = ["input", "output", "reference", "risk"]

for fig, g in GRID.items():
    im = Image.open(SRC / f"original_fig{fig}.png").convert("RGB")
    s = g["size"]
    for r, y in enumerate(g["ys"], start=1):
        fx0, fy0, fx1, fy1 = OVERRIDE.get((fig, r), (0.0, TOP[fig], 1.0, 1.0))
        for name, x in zip(NAMES, g["xs"]):
            box = (x + max(FRAME, round(fx0 * s)), y + max(FRAME, round(fy0 * s)),
                   x + min(s - FRAME, round(fx1 * s)), y + min(s - FRAME, round(fy1 * s)))
            im.crop(box).save(DST / f"fig{fig}_r{r}_{name}.png")
            if name == "input":
                print(f"Fig. {fig} row {r}: {box[2] - box[0]} x {box[3] - box[1]} px, aspect {(box[3] - box[1]) / (box[2] - box[0]):.3f}")
