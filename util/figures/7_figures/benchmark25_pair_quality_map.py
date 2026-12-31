"""Check figures: per-pair time-series agreement with EGMS, on OpenStreetMap.

PS-PS pairs on the same radar pixel, the same pairs and transform as
benchmark25_colocated.paired_series (each series centred on its own mean over
the common dates, product put on EGMS's datum per date by the median offset).
For each pair, over the common dates:
  RMSE  sqrt(mean((product - EGMS)^2))   (mm)
  r     Pearson correlation of the two series
Points are drawn at the product's geocoded position, the poorest pairs on top.

Output (FIGURES, .png 600 dpi and .pdf):
  benchmark25_pair_rmse_map   coloured by RMSE
  benchmark25_pair_r_map      coloured by r

Usage (WSL, insar env):  python benchmark25_pair_quality_map.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _repo  # noqa: E402,F401  (puts the repository on sys.path)
import benchmark25_colocated as bc  # noqa: E402

from cartopy.io.img_tiles import OSM  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from pyproj import Transformer  # noqa: E402
import rasterio  # noqa: E402

FIGURES = bc.FIGURES
METRICS = {
    "rmse": dict(label="RMSE of the displacement time series against EGMS (mm)", cmap="viridis_r",
                 vmin=0, vmax=5, extend="max", worse_high=True, fmt="median {:.1f} mm"),
    "r": dict(label="Correlation r of the displacement time series with EGMS", cmap="viridis",
              vmin=0, vmax=1, extend="min", worse_high=False, fmt="median r {:.2f}"),
}


def pair_metrics(A, B):
    rmse = np.sqrt(np.mean((B - A) ** 2, axis=1))
    Ac, Bc = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
    r = (Ac * Bc).sum(1) / np.sqrt((Ac ** 2).sum(1) * (Bc ** 2).sum(1))
    return dict(rmse=rmse, r=r)


def main():
    tiler = OSM(user_agent="NTNU-PortSHM-figure/1.0 (research use)", cache=True)
    data = {}
    for site in bc.SITES:
        E, edates = bc.sec.load_egms(site["egms"])
        for proc in bc.PROC:
            P, A, B, common = bc.paired_series(site, proc, "PS", E, edates)
            S, pk = bc.product(site, proc)
            jb = pk.reindex(bc.key(P.row, P["col"])).to_numpy().astype(int)
            m = pair_metrics(A, B)
            data[site["name"], proc] = dict(lon=np.asarray(S["lon"])[jb], lat=np.asarray(S["lat"])[jb], **m)
            print(f"{site['name']:24s} {proc}: {len(P)} PS-PS pairs, {len(common)} dates; per-pair RMSE median "
                  f"{np.median(m['rmse']):.2f} mm, r median {np.median(m['r']):.2f}")

    for name, cfg in METRICS.items():
        fig = plt.figure(figsize=(0.95 + 2.05 * 2, 2.2 * 2 + 0.75), layout="constrained")
        gs = fig.add_gridspec(2, 2)
        for r, site in enumerate(bc.SITES):
            b = bc.frame_bounds(site)
            to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:326{site['zone']}", always_xy=True)
            for c, proc in enumerate(bc.PROC):
                d = data[site["name"], proc]
                v = d[name]
                px, py = to_utm.transform(d["lon"], d["lat"])
                k = (px >= b.left) & (px <= b.right) & (py >= b.bottom) & (py <= b.top) & np.isfinite(v)
                o = np.argsort(v[k] if cfg["worse_high"] else -v[k])
                ax, utm = bc.bpm.osm_axes(fig, gs[r, c], site["zone"], (b.left, b.bottom, b.right, b.top), tiler,
                                          c == 0, r == 1)
                if r == 0:
                    ax.set_title(f"{proc} - EGMS", fontsize=8.5, pad=4)
                sc = ax.scatter(px[k][o], py[k][o], s=bc.spm.MS * 1.6, c=v[k][o], cmap=cfg["cmap"],
                                vmin=cfg["vmin"], vmax=cfg["vmax"], lw=0, rasterized=True, transform=utm)
                bc.draw_box(ax, site, site["zone"])    # crop box (BENCH_PRODUCTS=crop125 only)
                if c == 0:
                    ax.set_ylabel(f"{site['name']}\nNorthing (km, UTM {site['zone']}N)", fontsize=7, labelpad=2)
        cb = fig.colorbar(sc, ax=fig.axes, location="bottom", shrink=0.5, aspect=30, extend=cfg["extend"])
        cb.set_label(cfg["label"], fontsize=7)
        cb.ax.tick_params(labelsize=6)
        for ext in ("png", "pdf"):
            fig.savefig(FIGURES / f"benchmark25_pair_{name}_map{bc.SUFFIX}.{ext}", dpi=600)
        plt.close(fig)
        print(FIGURES / f"benchmark25_pair_{name}_map{bc.SUFFIX}.png")


if __name__ == "__main__":
    main()
