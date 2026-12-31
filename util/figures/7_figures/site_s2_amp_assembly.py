"""Paper figure: Sentinel-1 backscatter variability above the Sentinel-2 views of each port during
turbine assembly (user, 2026-11-19: merges site_amp_assembly and site_s2_assembly; the mean
backscatter panels are dropped). Since 2026-11-23 (user) Port-la-Nouvelle is one column over the
consecutive EFGL + EolMed window (Jun 2025 - Jan 2026), no longer split into EFGL and EolMed.

  row 1  (a-b) temporal standard deviation of Sentinel-1 backscatter over each campaign window, as
         site_amp_assembly.stats (no speckle filter, 20 m cells, dB relative to a far-land
         reference): EFGL + EolMed at Port-la-Nouvelle (T132), WindFloat Atlantic at Ferrol (T147);
         windows from site_amp_assembly.CASES; one colour bar
  row 2  (c-d) full Sentinel-2 chip (PLN 2025-10-30, Ferrol 2019-10-10), zoom box in red
  row 3  (e-f) the magnified assembly quay

Output: site_s2_amp_assembly.png (600 dpi) and .pdf in FIGURES.
Usage (WSL, insar env):  python site_s2_amp_assembly.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _repo  # noqa: E402,F401  (puts the repository on sys.path)
import site_amp_assembly as amp  # noqa: E402  (puts the repo root on sys.path)
import site_s2_assembly as s2  # noqa: E402
from paths import FIGURES  # noqa: E402

import products as prod  # noqa: E402  (WES_PRODUCTS=crop / crop_ref: panels a-b from the 125 x 500 px crop stacks)
import h5py  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np  # noqa: E402
from pyproj import Transformer  # noqa: E402
import rasterio  # noqa: E402

# one Sentinel-1 window per port: PLN consecutive 2025-06-01..2026-01-31 (user, 2026-11-23)
SAR = list(amp.CASES)
# crop modes (user, 2026-12-02: "for figure 8, amplitude image, use the same cropped slc dataset"): panels a-b
# from the MintPy-subset slcStack.h5 of the paper's 125 x 500 px crop runs (the SARvey case F inputs)
CROP_TRK = {"Port-la-Nouvelle": "T132", "Ferrol": "T147"}
CROP_SLC = str(_repo.REPO and __import__("paths").WORK) + "/miaplpy_{trk}_{stk}_crop125x500_mintpy/inputs"   # stk = prod.stack_of(trk): asm | asmx


def crop_stats(case):
    """Temporal std (dB) of the crop stack's backscatter over the case window, on a 20 m UTM grid.
    Per date: SLC power |slc|^2 averaged in each 20 m cell, in dB, minus a reference = median dB over the crop
    pixels whose temporal median is at or above the crop's median (bright, mostly land), the in-crop version of
    the far-land rule of ops_common.amp_track, whose 1.6-2.6 km ring lies outside the crop. The reference removes
    the uncalibrated per-date gain (S1A/S1B/S1C steps, memory slc-amp-cube-has-an-s1a-s1c-step)."""
    trk, zone = CROP_TRK[case["title"]], case["q"][2]
    w = CROP_SLC.format(trk=trk, stk=prod.stack_of(trk))
    with h5py.File(f"{w}/geometryRadar.h5") as g:
        lat, lon = g["latitude"][()], g["longitude"][()]
    x, y = Transformer.from_crs("EPSG:4326", f"EPSG:326{zone}", always_xy=True).transform(lon, lat)
    x0, x1, y0, y1 = prod.stack_box_extent(trk, zone)
    cell = amp.CELL
    nx, ny = int(np.ceil((x1 - x0) / cell)), int(np.ceil((y1 - y0) / cell))
    bi = np.clip(((x - x0) / cell).astype(int), 0, nx - 1)
    bj = np.clip(((y - y0) / cell).astype(int), 0, ny - 1)
    idx = (bj * nx + bi).ravel()
    cnt = np.bincount(idx, minlength=nx * ny).astype(float)
    with h5py.File(f"{w}/slcStack.h5") as f:
        d = np.array([s.decode() for s in f["date"][()]])
        c = (d >= case["camp"][0]) & (d <= case["camp"][1]) & ~np.isin(d, list(amp.DEAD))
        pw = np.stack([np.maximum(np.abs(f["slc"][k]).astype(np.float64), 1e-6) ** 2 for k in np.flatnonzero(c)])
    dbp = 10 * np.log10(pw.reshape(len(pw), -1))                       # per pixel dB
    pm = np.median(dbp, axis=0)
    ref = np.median(dbp[:, pm >= np.median(pm)], axis=1)               # per-date in-crop reference (dB)
    grid = np.full((len(pw), ny * nx), np.nan)
    for k in range(len(pw)):
        s = np.bincount(idx, weights=pw[k].ravel(), minlength=nx * ny)
        with np.errstate(divide="ignore", invalid="ignore"):
            grid[k] = np.where(cnt > 0, 10 * np.log10(s / np.maximum(cnt, 1)), np.nan)
    rel = grid - ref[:, None]
    std = np.nanstd(rel, 0).reshape(ny, nx)
    raw = np.nanstd(grid, 0).reshape(ny, nx)
    print(f"{case['title']:17s} {trk} crop: {c.sum()} dates {d[c][0]}..{d[c][-1]}; reference range "
          f"{np.ptp(ref):.2f} dB; std median {np.nanmedian(std):.2f} dB (without reference {np.nanmedian(raw):.2f}); "
          f"percentiles 5/50/95 {np.round(np.nanpercentile(std, [5, 50, 95]), 2)} dB")
    return std, (x0, x0 + nx * cell, y0, y0 + ny * cell), int(c.sum()), trk
OPT = [s2.PORTS[1], s2.PORTS[2]]     # PLN 2025-10-30 (EolMed), Ferrol 2019-10-10
NC = len(SAR)

FIG_W = s2.FIG_W
COL_L, MR, CBAR = s2.COL_L, 0.62, 0.10          # MR holds the colour bar of row 1
PANEL = (FIG_W - MR) / 3 - COL_L               # same panel size as the three-column version
FIG_W = NC * (COL_L + PANEL) + MR
MT, MB, VGAP = 0.42, 0.40, 0.62
FIG_H = MT + 3 * PANEL + 2 * VGAP + MB


def main():
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    y = {r: (MB + (2 - r) * (PANEL + VGAP)) / FIG_H for r in range(3)}   # bottom of row r (0 = top)
    col = [COL_L + i * (COL_L + PANEL) for i in range(NC)]                 # panel left edges, inches

    for i, case in enumerate(SAR):
        if prod.CROP:
            std, ext, n, trk = crop_stats(case)
        else:
            _, std, n = amp.stats(case)
            ext = amp.extent(case["q"])
        ax = fig.add_axes([col[i] / FIG_W, y[0], PANEL / FIG_W, PANEL / FIG_H])
        im = ax.imshow(std, origin="lower", extent=ext, cmap="magma", vmin=amp.STD_LIM[0],
                       vmax=amp.STD_LIM[1], interpolation="nearest")
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal")
        amp.axes_style(ax, case["q"][2])
        if prod.CROP:                                   # crop box dashed, panel centred on it
            prod.draw_stack_box(ax, trk, case["q"][2])
            prod.fit_to_stack_box(ax, trk, case["q"][2])
            ax.set_aspect("equal")
        ax.set_title(f"({'ab'[i]}) {case['title']}, Sentinel-1\n"
                     f"{case['label'].replace('--', chr(8211))} (N = {n})", fontsize=8, pad=4)
    cax = fig.add_axes([(col[-1] + PANEL + 0.12) / FIG_W, y[0], CBAR / FIG_W, PANEL / FIG_H])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=7)
    cb.set_label("Std of backscatter (dB)", fontsize=7, labelpad=2)

    for i, port in enumerate(OPT):
        ax_t = fig.add_axes([col[i] / FIG_W, y[1], PANEL / FIG_W, PANEL / FIG_H])
        ax_b = fig.add_axes([col[i] / FIG_W, y[2], PANEL / FIG_W, PANEL / FIG_H])
        with rasterio.open(port["s2"]) as src:
            b = src.bounds
        s2.show(ax_t, port["s2"], (b.left, b.bottom, b.right, b.top), port["zone"], 1000, 250, 500,
                north=False)   # no north arrow (user, 2026-11-19); UTM axes already fix the orientation
        s2.show(ax_b, port["s2"], port["zoom"], port["zone"], 500, 100, 250, north=False)
        ax_t.set_title(f"({'cd'[i]}) {port['title']}, {port['s2'].name[:10]}", fontsize=8, pad=4)
        ax_b.set_title(f"({'ef'[i]})", fontsize=8, pad=4)
        zx0, zy0, zx1, zy1 = port["zoom"]
        ax_t.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec=s2.C_BOX, lw=1.0))
        for spine in ax_b.spines.values():
            spine.set_edgecolor(s2.C_BOX)
            spine.set_linewidth(1.0)

    for ext_ in ("png", "pdf"):
        out = FIGURES / f"site_s2_amp_assembly{prod.SUFFIX}.{ext_}"
        fig.savefig(out, dpi=600)
        print(out)
    print(f"figure width {FIG_W:.3f} in (three-column version {s2.FIG_W:.3f} in)")


if __name__ == "__main__":
    main()
