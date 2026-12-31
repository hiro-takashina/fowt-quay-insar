"""Paper figure: Sentinel-2 view of each port during turbine assembly.

One column per assembly campaign, so Port-la-Nouvelle has two: EFGL (floaters
at the quay, 2025-06-22) and EolMed (two ring-shaped floats in the basin,
2025-10-30, the clearest of the cloud-free scenes in the 2025-09-18 to
2025-11-29 window). Top: the full 3 km Sentinel-2 chip, with a box marking the
zoom area. Bottom: that 1.3 km zoom on the assembly quay. All panels are in
UTM with easting and northing in km. True colour (TCI) as delivered, no
stretch.

Output: site_s2_assembly.png (600 dpi) and site_s2_assembly.pdf in FIGURES.

Usage (WSL, insar env):  python site_s2_assembly.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _repo  # noqa: E402,F401  (puts the repository on sys.path)
from paths import FIGURES, RAW_INPUTS  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from rasterio.windows import from_bounds  # noqa: E402

S2 = RAW_INPUTS / "data" / "s2"

# since 2026-11-10 (user): the same boxes as the quay zooms, assembly_quay_zoom.PORTS
PLN_ZOOM = (504900, 4762400, 506000, 4763600)
PORTS = [
    dict(title="Port-la-Nouvelle", campaign="EFGL", zone=31,
         s2=S2 / "port_la_nouvelle_outerquay" / "2025-06-22_TCI.tif",
         zoom=PLN_ZOOM),
    dict(title="Port-la-Nouvelle", campaign="EolMed", zone=31,
         s2=S2 / "port_la_nouvelle_outerquay" / "2025-10-30_TCI.tif",
         zoom=PLN_ZOOM),
    dict(title="Ferrol", campaign="WindFloat Atlantic", zone=29,
         s2=S2 / "ferrol_fene" / "2019-10-10_TCI.tif",
         zoom=(553850, 4811700, 554950, 4812800)),
]
C_BOX = "#C0182A"

# layout in inches: 180 mm total width, one column per campaign,
# overview on top and magnified view below
FIG_W = 7.09
COL_L, MR = 0.62, 0.06      # COL_L holds each column's northing labels
PANEL = (FIG_W - MR) / len(PORTS) - COL_L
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
HALO = [pe.withStroke(linewidth=2.2, foreground="k")]


def show(ax, path, bounds, zone, major, minor, scale_m, north):
    x0, y0, x1, y1 = bounds
    with rasterio.open(path) as src:
        img = src.read(window=from_bounds(x0, y0, x1, y1, src.transform))
    ax.imshow(np.moveaxis(img, 0, -1), extent=(x0, x1, y0, y1),
              interpolation="nearest")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")

    km = FuncFormatter(lambda v, _: f"{v / 1000:g}")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(major))
        axis.set_minor_locator(MultipleLocator(minor))
        axis.set_major_formatter(km)
    ax.tick_params(labelsize=7)
    ax.set_xlabel("Easting (km)", labelpad=2)   # short labels (user, 2026-11-17)
    ax.set_ylabel("Northing (km)", labelpad=2)

    # white with a dark outline reads on both bright pavement and dark water
    w, h = x1 - x0, y1 - y0
    bx, by = x0 + 0.06 * w, y0 + 0.07 * h
    ax.plot([bx, bx + scale_m], [by, by], color="w", lw=2.5,
            solid_capstyle="butt",
            path_effects=[pe.Stroke(linewidth=4, foreground="k"), pe.Normal()])
    ax.text(bx + scale_m / 2, by + 0.03 * h, f"{scale_m:g} m", color="w",
            ha="center", va="bottom", fontsize=7, path_effects=HALO)
    if north:
        arrow = ax.annotate("", xy=(0.93, 0.92), xytext=(0.93, 0.80),
                            xycoords="axes fraction",
                            arrowprops=dict(arrowstyle="-|>", color="w", lw=1.0,
                                            mutation_scale=9, shrinkA=0,
                                            shrinkB=0))
        arrow.arrow_patch.set_path_effects(HALO)
        ax.text(0.93, 0.935, "N", transform=ax.transAxes, color="w",
                ha="center", va="bottom", fontsize=8, weight="bold",
                path_effects=HALO)


def main():
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    for i, port in enumerate(PORTS):
        left = (COL_L + i * (COL_L + PANEL)) / FIG_W
        ax_t = fig.add_axes([left, (MB + PANEL + VGAP) / FIG_H,
                             PANEL / FIG_W, PANEL / FIG_H])
        ax_b = fig.add_axes([left, MB / FIG_H, PANEL / FIG_W, PANEL / FIG_H])
        with rasterio.open(port["s2"]) as src:
            b = src.bounds
        full = (b.left, b.bottom, b.right, b.top)
        date = port["s2"].name[:10]

        show(ax_t, port["s2"], full, port["zone"], 1000, 250, 500, north=True)
        show(ax_b, port["s2"], port["zoom"], port["zone"], port.get("zmajor", 500), port.get("zminor", 100), 250,
             north=False)
        ax_t.set_title(f"({'abc'[i]}) {port['title']}, {date}",   # campaign named in the caption
                       fontsize=8, pad=4)
        ax_b.set_title(f"({'def'[i]})", fontsize=8, pad=4)

        zx0, zy0, zx1, zy1 = port["zoom"]
        ax_t.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False,
                                 ec=C_BOX, lw=1.0))
        for spine in ax_b.spines.values():
            spine.set_edgecolor(C_BOX)
            spine.set_linewidth(1.0)

    for ext_ in ("png", "pdf"):
        out = FIGURES / f"site_s2_assembly.{ext_}"
        fig.savefig(out, dpi=600)
        print(out)


if __name__ == "__main__":
    main()
