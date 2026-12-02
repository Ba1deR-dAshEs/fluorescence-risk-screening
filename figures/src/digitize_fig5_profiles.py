"""Read the six cross-section intensity profiles of the original Fig. 5 off the embedded bitmap.

The profile arrays are not part of the supplied result tables, so the redrawn Fig. 5 uses
values digitized from the published panels (column e, rows r1-r6). Every panel plots 25
samples at integer offsets -12 ... 12 px for the restored output (orange line with dots)
and the reference (green dashes).

Method
  axes      left and bottom spines = longest black runs; tick marks located on both spines and
            mapped to the printed tick values (x: -10, 0, 10; y: listed per panel below)
  restored  best match of a disk of the dot radius in a +-2 px column window at every
            integer offset (score centroid for sub-pixel height)
  reference median height of the green pixels in a +-2 px column window at every integer
            offset; offsets that fall in a gap between dashes or under the orange line are
            interpolated linearly along the detected green trace

Output: data/fig5_profiles_digitized.csv and a check report with the residual of the tick fit.
Replace this file's output by the true arrays when they become available.
"""
import pathlib

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = pathlib.Path(__file__).resolve().parent.parent
SRC = HERE / "source_images" / "original_fig5.png"
OUT = HERE / "data" / "fig5_profiles_digitized.csv"
REPORT = HERE / "data" / "fig5_profiles_digitization_check.txt"

ROW_Y = [67, 774, 1482, 2189, 2896, 3603]          # top of each image row in the bitmap
X0, X1 = 2900, 3660                                # column band that holds the profile plots
Y_TICKS = {                                        # printed y tick values, bottom to top
    1: [0.2, 0.3, 0.4, 0.5],
    2: [0.20, 0.25, 0.30, 0.35, 0.40, 0.45],
    3: [0.25, 0.30, 0.35],
    4: [0.2, 0.4, 0.6, 0.8],
    5: [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    6: [0.2, 0.4, 0.6, 0.8],
}
X_TICKS = [-10.0, 0.0, 10.0]
CASE = {1: "a", 2: "b", 3: "c", 4: "d", 5: "e", 6: "f"}


def longest_run(mask_1d):
    best = cur = 0
    for v in mask_1d:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def clusters(idx):
    """Centres of runs of consecutive indices."""
    if len(idx) == 0:
        return []
    groups, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i != prev + 1:
            groups.append((start + prev) / 2)
            start = i
        prev = i
    groups.append((start + prev) / 2)
    return groups


def main():
    im = np.asarray(Image.open(SRC).convert("RGB")).astype(int)
    rows, report = [], []
    for r, y_top in enumerate(ROW_Y, start=1):
        sub = im[y_top - 60:y_top + 640, X0:X1]
        R, G, B = sub[..., 0], sub[..., 1], sub[..., 2]
        black = (R < 90) & (G < 90) & (B < 90)

        # spines
        col_runs = np.array([longest_run(black[:, c]) for c in range(black.shape[1])])
        row_runs = np.array([longest_run(black[rr, :]) for rr in range(black.shape[0])])
        sx = int(np.median(np.where(col_runs >= col_runs.max() - 2)[0]))
        sy = int(np.median(np.where(row_runs >= row_runs.max() - 2)[0]))
        top = int(np.where(black[:, sx])[0].min())
        right = int(np.where(black[sy, :])[0].max())
        W, H = right - sx, sy - top

        # tick marks: short black strokes left of the y spine / below the x spine
        ytick_rows = np.where(black[:, sx - 12:sx - 5].all(axis=1))[0]
        xtick_cols = np.where(black[sy + 5:sy + 12, :].all(axis=0))[0]
        yt = sorted(clusters(list(ytick_rows)), reverse=True)       # bottom to top
        xt = sorted(clusters(list(xtick_cols)))
        if len(yt) != len(Y_TICKS[r]) or len(xt) != 3:
            raise SystemExit(f"row {r}: found {len(yt)} y ticks and {len(xt)} x ticks")
        ky = np.polyfit(yt, Y_TICKS[r], 1)
        kx = np.polyfit(xt, X_TICKS, 1)
        res_y = np.abs(np.polyval(ky, yt) - np.array(Y_TICKS[r])).max()
        res_x = np.abs(np.polyval(kx, xt) - np.array(X_TICKS)).max()
        px_of = lambda off: (off - kx[1]) / kx[0]

        # legend handles sit in a fixed box of the axes; keep them out of the colour masks
        yy, xx = np.mgrid[0:sub.shape[0], 0:sub.shape[1]]
        legend = (xx > sx + 0.55 * W) & (xx < sx + 0.72 * W) & (yy > top + 0.04 * H) & (yy < top + 0.19 * H)
        inside = (xx > sx + 2) & (yy < sy - 2) & ~legend

        orange = (R > 180) & (G > 60) & (G < 140) & (B < 70) & inside
        green = (G > 120) & (R < 90) & (B > 80) & (B < 170) & inside

        # restored: the dot at every integer offset, located as the best match of a disk of the
        # dot radius inside a +-2 px column window (robust where a green dash covers part of a dot)
        rad = 6
        dy, dx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
        disk = (dx ** 2 + dy ** 2 <= rad ** 2).astype(float)
        score = ndi.correlate(orange.astype(float), disk, mode="constant")
        restored, weak = [], []
        for k in range(-12, 13):
            c = int(round(px_of(k)))
            win = score[:, c - 2:c + 3]
            cy, cx = np.unravel_index(np.argmax(win), win.shape)
            if win[cy, cx] < 0.30 * disk.sum():
                raise SystemExit(f"row {r}: no restored dot at offset {k}")
            if win[cy, cx] < 0.60 * disk.sum():      # partly hidden by the old panel label or a dash
                weak.append(k)
            # sub-pixel refinement: centroid of the score around the maximum
            y0, y1 = max(cy - 3, 0), cy + 4
            w = win[y0:y1, cx]
            restored.append(np.polyval(ky, (np.arange(y0, y1) * w).sum() / w.sum()))
        restored = np.array(restored)

        # reference: green trace, sampled at the integer offsets
        gcols = np.where(green.any(axis=0))[0]
        trace_x, trace_y = [], []
        for c in gcols:
            ys = np.where(green[:, c])[0]
            if ys.max() - ys.min() <= 40:            # one stroke in this column
                trace_x.append(c)
                trace_y.append(np.median(ys))
        trace_x, trace_y = np.array(trace_x), np.array(trace_y)
        reference, interpolated = [], 0
        for k in range(-12, 13):
            c = px_of(k)
            near = np.abs(trace_x - c) <= 2
            if near.any():
                yv = np.median(trace_y[near])
            else:
                yv = np.interp(c, trace_x, trace_y)
                interpolated += 1
            reference.append(np.polyval(ky, yv))
        reference = np.array(reference)

        for k, a, b in zip(range(-12, 13), restored, reference):
            rows.append((CASE[r], r, k, round(float(a), 4), round(float(b), 4)))
        report.append(
            f"row r{r} (case {CASE[r]}): spines x={sx} y={sy}, {len(yt)} y ticks, tick-fit residual "
            f"x {res_x:.3f} px-offset, y {res_y:.4f}; 25 restored dots, reference interpolated at "
            f"{interpolated} of 25 offsets; partly hidden dots at offsets {weak}; restored peak {restored.max():.3f}, reference peak {reference.max():.3f}")

    with open(OUT, "w") as fh:
        fh.write("case,original_row,offset_px,restored,reference\n")
        for row in rows:
            fh.write(",".join(str(v) for v in row) + "\n")
    text = ("Cross-section profiles digitized from the bitmap of the original Fig. 5 (column e).\n"
            "Resolution of the bitmap: about 0.0005 to 0.0015 intensity units per pixel.\n\n" + "\n".join(report) + "\n")
    REPORT.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
