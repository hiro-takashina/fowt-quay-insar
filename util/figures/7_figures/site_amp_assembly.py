"""Paper figure: Sentinel-1 backscatter during turbine assembly, and its
temporal variability.

One column per port: EFGL and EolMed as one window, since they used the quay back to back,
at Port-la-Nouvelle (T132 ascending), and WindFloat Atlantic at Ferrol (T147
ascending). Top: mean backscatter over the campaign. Bottom: temporal standard
deviation of backscatter over the campaign.

No speckle filter by default (user, 2026-11-18): each date is the 20 m cell
average of the SLC power as stored in the cube, so the std includes speckle.
LEE = True restores the earlier 5 x 5 cell (100 m) Lee filter in linear power,
applied to each date before the statistics.

Reading the std: moving objects (vessels, cranes, floaters, turbines) raise it,
but so do the port's ordinary traffic and stockpiles, and open water is high
everywhere from sea state and speckle. The std alone therefore marks where the
ground is changing, not the assembly itself.

Backscatter is ops_common.amp_track: per-epoch power on a 20 m grid, in dB
relative to a far-land reference of the same epoch. That reference cancels the
S1A/S1C gain step of the uncalibrated SLCs (+1.8 dB), which would otherwise
inflate the std. The cubes are cached next to ops_common:
  pln_amp_T132_no0501.npz   miaplpy_T132_no0501, dead scene 2025-05-01 excluded
  ferrol_amp_T147.npz       miaplpy_T147, written by ferrol_quay_overview.py

Campaign windows (dates inclusive, from sites.py):
  EFGL     2025-06-01 .. 2025-09-05
  EolMed   2025-09-06 .. 2026-01-31
  WFA      2019-06-15 .. 2019-12-31

The grid is a local metric grid centred on each site's quay point; it is
placed in UTM by offsetting from that point's UTM coordinates. Grid
convergence is under 0.5 deg here, a shift of at most ~12 m at the panel
edge, below the 20 m cell.

Output: site_amp_assembly.png (600 dpi) and site_amp_assembly.pdf in FIGURES.

Usage (WSL, insar env):  python site_amp_assembly.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _repo  # noqa: E402,F401  (puts the repository on sys.path)
from paths import FIGURES, PROC_OUTPUTS  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402
import numpy as np  # noqa: E402
from pyproj import Transformer  # noqa: E402
from scipy.ndimage import uniform_filter  # noqa: E402

OPS = PROC_OUTPUTS / "campaign_monitoring" / "ops_signature"
HALF, CELL = 1500.0, 20.0          # ops_common grid
DEAD = {"20250501"}
LEE = False                        # no speckle filter, data as in the cube (user, 2026-11-18)
LEE_WIN = 5                        # Lee speckle filter window, cells (100 m), used only if LEE

# quay point each cube is centred on (ops_common.QLON/QLAT; Ferrol berth)
PLN_Q, FER_Q = (3.0710, 43.0220, 31), (-8.33174, 43.45919, 29)
# EFGL and EolMed used the quay back to back, so they form one window
CASES = [
    dict(title="Port-la-Nouvelle", campaign="EFGL and EolMed", cube="pln_amp_T132_no0501.npz",
         q=PLN_Q, camp=("20250601", "20260131"), label="Jun 2025--Jan 2026"),
    dict(title="Ferrol", campaign="WindFloat Atlantic", cube="ferrol_amp_T147.npz",
         q=FER_Q, camp=("20190615", "20200524"), label="Jun 2019--May 2020"),   # end moved from 20191231 (user, 2026-12-04; sites.py)
]
MEAN_LIM, STD_LIM = (-20.0, 10.0), (0.0, 6.0)

# layout in inches: 180 mm total width, one column per campaign
FIG_W = 7.09
COL_L, MR, CBAR = 0.62, 0.62, 0.10      # MR holds the colour bars
PANEL = (FIG_W - MR) / len(CASES) - COL_L
MT, MB, VGAP = 0.42, 0.40, 0.55
FIG_H = MT + 2 * PANEL + VGAP + MB

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.linewidth": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
})


def lee(power):
    """Lee filter of one date's linear power, NaN-aware.

    w = 1 - Cu^2 / Ci^2 (clipped to [0, 1]), with Ci the local coefficient of
    variation in a LEE_WIN window and Cu^2 the speckle level, taken as the
    median Ci^2 over the scene so that nothing is hand-tuned.
    """
    valid = np.isfinite(power)
    x = np.where(valid, power, 0.0)
    n = uniform_filter(valid.astype(float), LEE_WIN)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = uniform_filter(x, LEE_WIN) / n
        v = uniform_filter(x * x, LEE_WIN) / n - m * m
        ci2 = v / (m * m)
    cu2 = np.nanmedian(ci2[valid])
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.clip(1.0 - cu2 / ci2, 0.0, 1.0)
    out = m + w * (power - m)
    out[~valid] = np.nan
    return out


def stats(case):
    z = np.load(OPS / case["cube"])
    d, rel = z["dates"].astype(str), z["rel"]
    nb = int(round(np.sqrt(rel.shape[1])))
    c = (d >= case["camp"][0]) & (d <= case["camp"][1]) & ~np.isin(d, list(DEAD))
    if LEE:   # filter each date in linear power, then back to dB
        db = np.stack([10 * np.log10(np.maximum(lee(10 ** (r.reshape(nb, nb) / 10)), 1e-6))
                       for r in rel[c]])
        db[~np.isfinite(rel[c].reshape(-1, nb, nb))] = np.nan
    else:     # as stored: 20 m cell average, relative to the far-land reference
        db = rel[c].reshape(-1, nb, nb).astype(float)
    mean = np.nanmean(db, 0)
    std = np.nanstd(db, 0)
    print(f"{case['campaign']:20s} {c.sum():3d} dates, " + (f"Lee {LEE_WIN}x{LEE_WIN}" if LEE else "no filter") +
          f"; std percentiles 5/50/95: {np.round(np.nanpercentile(np.nanstd(db, 0), [5, 50, 95]), 2)} dB")
    return mean, std, int(c.sum())


def extent(q):
    lon, lat, zone = q
    e0, n0 = Transformer.from_crs("EPSG:4326", f"EPSG:326{zone}",
                                  always_xy=True).transform(lon, lat)
    return (e0 - HALF, e0 + HALF, n0 - HALF, n0 + HALF)


def axes_style(ax, zone):
    km = FuncFormatter(lambda v, _: f"{v / 1000:g}")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(1000))
        axis.set_minor_locator(MultipleLocator(250))
        axis.set_major_formatter(km)
    ax.tick_params(labelsize=7)
    ax.set_xlabel("Easting (km)", labelpad=2)   # short labels (user, 2026-11-17)
    ax.set_ylabel("Northing (km)", labelpad=2)


def main():
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    for i, case in enumerate(CASES):
        mean, std, n = stats(case)
        ext = extent(case["q"])
        zone = case["q"][2]
        left = (COL_L + i * (COL_L + PANEL)) / FIG_W
        ax_t = fig.add_axes([left, (MB + PANEL + VGAP) / FIG_H,
                             PANEL / FIG_W, PANEL / FIG_H])
        ax_b = fig.add_axes([left, MB / FIG_H, PANEL / FIG_W, PANEL / FIG_H])

        im_t = ax_t.imshow(mean, origin="lower", extent=ext, cmap="gray",
                           vmin=MEAN_LIM[0], vmax=MEAN_LIM[1], interpolation="nearest")
        im_b = ax_b.imshow(std, origin="lower", extent=ext, cmap="magma",
                           vmin=STD_LIM[0], vmax=STD_LIM[1], interpolation="nearest")
        for ax in (ax_t, ax_b):
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])
            ax.set_aspect("equal")
            axes_style(ax, zone)
        ax_t.set_title(f"({'ab'[i]}) {case['title']}\n"   # campaign named in the caption
                       f"{case['label'].replace('--', chr(8211))} (N = {n})",
                       fontsize=8, pad=4)
        ax_b.set_title(f"({'cd'[i]})", fontsize=8, pad=4)

    # one colour bar per row, right of the last column
    cx = (FIG_W - MR + 0.12) / FIG_W
    for im, bottom, label in ((im_t, MB + PANEL + VGAP, "Mean backscatter (dB)"),
                              (im_b, MB, "Std of backscatter (dB)")):
        cax = fig.add_axes([cx, bottom / FIG_H, CBAR / FIG_W, PANEL / FIG_H])
        cb = fig.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=7)
        cb.set_label(label, fontsize=7, labelpad=2)

    for ext_ in ("png", "pdf"):
        out = FIGURES / f"site_amp_assembly.{ext_}"
        fig.savefig(out, dpi=600)
        print(out)


if __name__ == "__main__":
    main()
