"""Figures: EGMS benchmark per port, map on top and velocity scatter below.

Regroups benchmark25_pair_r_map (pair map) and benchmark25_vel_scatter (velocity
scatter) by port. PS-PS pairs on the same radar pixel, the same pairs and
transform as benchmark25_colocated.paired_series (each series centred on its own
mean over the common dates, product put on EGMS's datum per date by the median
offset); products as in benchmark25_colocated (StaMPS da04_utw365_ug50_drn v-d,
SARvey bc.SARVEY_RUN, sb_p60_nops_aps by default).
  columns = processor (StaMPS, SARvey)
  row 1   = pairs at the product's geocoded position on OpenStreetMap, coloured by
            the correlation r of the two displacement series (lowest r on top)
  row 2   = least-squares LOS velocity of the product against EGMS; n, r, RMSE (no slope, user 2026-11-17)

Output in FIGURES, png (600 dpi) and pdf:
  benchmark25_port_<pln|ferrol>   one figure per port
  benchmark25_port_combined       both ports side by side (paper, user 2026-11-17):
                                  (a) Port-la-Nouvelle left, (b) Ferrol right, one colour bar

Usage (WSL, insar env):  python benchmark25_port.py [combined]
  combined: write only the combined figure
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _repo  # noqa: E402,F401  (puts the repository on sys.path)
import benchmark25_colocated as bc  # noqa: E402
from benchmark25_pair_quality_map import pair_metrics  # noqa: E402
bc.bpm.OSM_ATTRIB = False   # basemap credited in the caption (user, 2026-12-02: in-panel text overlapped)

from cartopy.io.img_tiles import OSM  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from pyproj import Transformer  # noqa: E402
import rasterio  # noqa: E402

import uw_screen as us  # noqa: E402

# exclude the products' unwrapping-error dates (user, 2026-11-25); off since 2026-12-07 (user: simpler text; on the
# crop products it changes velocity r and RMSE by <= 0.006 and the median pair r by <= 0.012)
UW_MASK = False
KEYS = {"Port-la-Nouvelle (T132)": "pln", "Ferrol (T147)": "ferrol"}
LIM = 5.0


def site_data(site):
    """Pairs, pair r, velocities and statistics of both processors at one site."""
    E, edates = bc.sec.load_egms(site["egms"])
    b = bc.frame_bounds(site)
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:326{site['zone']}", always_xy=True)
    D = dict(b=b)
    for proc in bc.PROC:
        P, A, B, common = bc.paired_series(site, proc, "PS", E, edates)
        S, pk = bc.product(site, proc)
        jb = pk.reindex(bc.key(P.row, P["col"])).to_numpy().astype(int)
        if UW_MASK:
            # unwrapping-error dates of the product excluded from r and from the rate (user,
            # 2026-11-25: masked version); EGMS untouched. Detector in uw_screen.
            B, Bm = us.mask(B, common)
            print(f"   {proc}: {Bm.sum()} unwrapping-error dates masked on {Bm.any(1).sum()} of {len(B)} pairs")
            t = us.years(common)
            r = us.r_rows(A, B)
            va, vb = us.rate(A, t), us.rate(B, t)
        else:
            r = pair_metrics(A, B)["r"]
            va, vb = bc.sec.rates(A, common), bc.sec.rates(B, common)
        st = bc.stats(va, vb)
        print(f"{site['name']:24s} {proc}: {len(P)} PS-PS pairs, {len(common)} dates; pair r median "
              f"{np.median(r):.2f}; velocity r {st['r']:.2f} RMSE {st['rmse']:.2f} mm/yr slope {st['slope']:.2f}")
        px, py = to_utm.transform(np.asarray(S["lon"])[jb], np.asarray(S["lat"])[jb])
        D[proc] = dict(px=px, py=py, r=r, va=va, vb=vb, st=st)
    return D


def draw_site(fig, gs, c0, site, D, tiler):
    """Map (row 0) and velocity scatter (row 1) of both processors in columns c0, c0 + 1."""
    b = D["b"]
    map_axes, sc = [], None
    for c, proc in enumerate(bc.PROC):
        d = D[proc]
        px, py, r, va, vb, st = d["px"], d["py"], d["r"], d["va"], d["vb"], d["st"]
        ax, utm = bc.bpm.osm_axes(fig, gs[0, c0 + c], site["zone"], (b.left, b.bottom, b.right, b.top), tiler,
                                  c == 0, True)
        ax.set_title(f"{proc} - EGMS", fontsize=8.5, pad=4)
        map_axes.append(ax)
        k = (px >= b.left) & (px <= b.right) & (py >= b.bottom) & (py <= b.top) & np.isfinite(r)
        o = np.argsort(-r[k])                       # lowest r drawn last, on top
        sc = ax.scatter(px[k][o], py[k][o], s=bc.spm.MS * 1.6, c=r[k][o], cmap="RdYlBu", vmin=-1, vmax=1,
                        lw=0, rasterized=True, transform=utm)   # r scale as assembly_stamps_vs_sarvey_r_map (user, 2026-11-10)
        bc.draw_box(ax, site, site["zone"])            # crop box (BENCH_PRODUCTS=crop125 only)
        if c == 0:
            ax.set_ylabel("Northing (km)", fontsize=7, labelpad=2)

        ax = fig.add_subplot(gs[1, c0 + c])
        ax.scatter(va, vb, s=2.5, c=bc.C_PROC[proc], alpha=0.5, lw=0, rasterized=True)
        ax.plot([-LIM, LIM], [-LIM, LIM], c="k", lw=0.6)   # 1:1 black, red is StaMPS
        ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect("equal")
        ax.tick_params(labelsize=6); ax.set_xticks(np.arange(-4, 5, 2)); ax.set_yticks(np.arange(-4, 5, 2))
        ax.minorticks_on()
        ax.set_xlabel("EGMS velocity (mm/yr)", fontsize=6.5)
        ax.set_ylabel(f"{proc} velocity (mm/yr)", fontsize=6.5)
        ax.text(0.97, 0.03, f"n {st['n']}\nr {st['r']:.2f}\nRMSE {st['rmse']:.2f}",   # short labels (user, 2026-11-17)
                transform=ax.transAxes, ha="right", va="bottom", fontsize=5.8,
                bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="none", alpha=0.85))
    return map_axes, sc


def place_cbar(fig, sc, map_axes, rect, gap, width):
    """Colour bar exactly as tall as the last map box, with a clear gap (user, 2026-11-10): let the
    layout settle, freeze it, then place the bar from the right map's drawn (aspect-fixed) box."""
    cb = fig.colorbar(sc, ax=map_axes, location="right", shrink=0.85, pad=0.01)
    cb.set_label("Time-series r", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    fig.get_layout_engine().set(rect=rect)   # room on the right for the moved bar and its label
    fig.canvas.draw()
    fig.set_layout_engine("none")
    pm = map_axes[-1].get_position()
    cb.ax.set_position([pm.x1 + gap, pm.y0, width, pm.height])


def save(fig, out):
    for ext in ("png", "pdf"):
        fig.savefig(bc.FIGURES / f"{out}.{ext}", dpi=600)
    plt.close(fig)
    print(bc.FIGURES / f"{out}.png")


def main():
    tiler = OSM(user_agent="NTNU-PortSHM-figure/1.0 (research use)", cache=True)
    data = [site_data(site) for site in bc.SITES]

    if "combined" not in sys.argv[1:]:
        for site, D in zip(bc.SITES, data):
            fig = plt.figure(figsize=(5.4, 5.0), layout="constrained")
            fig.get_layout_engine().set(h_pad=0.02, hspace=0.0)
            map_axes, sc = draw_site(fig, fig.add_gridspec(2, 2), 0, site, D, tiler)
            place_cbar(fig, sc, map_axes, (0, 0, 0.95, 1), 0.03, 0.022)
            save(fig, f"benchmark25_port_{KEYS[site['name']]}{bc.SUFFIX}")

    combined(data, tiler)


def combined(data, tiler):
    """Paper figure, laid out as assembly_vel_maps.combined (user, 2026-11-24; was columns StaMPS /
    SARvey over map and scatter rows): (a) Port-la-Nouvelle and (b) Ferrol side by side; in each half
    rows StaMPS / SARvey (row label in the package colour, not bold), columns map of pair r and
    velocity scatter; one horizontal colour bar for r below."""
    fig = plt.figure(figsize=(7.09, 4.0), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 0.15])
    halves = top.subfigures(1, 2, wspace=0.04)
    sc = None
    for half, tag, site, D in zip(halves, "ab", bc.SITES, data):
        half.suptitle(f"({tag}) {site['name']}", fontsize=9)
        gs = half.add_gridspec(2, 2)
        b = D["b"]
        for r_, proc in enumerate(bc.PROC):
            d = D[proc]
            px, py, r, va, vb, st = d["px"], d["py"], d["r"], d["va"], d["vb"], d["st"]
            ax, utm = bc.bpm.osm_axes(half, gs[r_, 0], site["zone"], (b.left, b.bottom, b.right, b.top), tiler,
                                      True, r_ == 1)
            k = (px >= b.left) & (px <= b.right) & (py >= b.bottom) & (py <= b.top) & np.isfinite(r)
            o = np.argsort(-r[k])                       # lowest r drawn last, on top
            sc = ax.scatter(px[k][o], py[k][o], s=bc.spm.MS * 1.6, c=r[k][o], cmap="RdYlBu", vmin=-1, vmax=1,
                            lw=0, rasterized=True, transform=utm)
            bc.draw_box(ax, site, site["zone"])        # crop box (BENCH_PRODUCTS=crop125 only)
            ax.set_ylabel("Northing (km)", fontsize=6.5, labelpad=1)
            ax.annotate(proc, xy=(0, 0.5), xycoords=ax.yaxis.label, xytext=(-7, 0), textcoords="offset points",
                        rotation=90, ha="right", va="center", fontsize=7.5, color=bc.C_PROC[proc])
            if r_ == 0:
                ax.set_title("Time-series r", fontsize=7, pad=3)

            ax = half.add_subplot(gs[r_, 1])
            ax.scatter(va, vb, s=2.5, c=bc.C_PROC[proc], alpha=0.5, lw=0, rasterized=True)
            ax.plot([-LIM, LIM], [-LIM, LIM], c="k", lw=0.6)
            ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect("equal")
            ax.tick_params(labelsize=6); ax.set_xticks(np.arange(-4, 5, 2)); ax.set_yticks(np.arange(-4, 5, 2))
            ax.minorticks_on()
            if r_ == 1:
                ax.set_xlabel("EGMS velocity (mm/yr)", fontsize=6.5)
            ax.set_ylabel(f"{proc} velocity (mm/yr)", fontsize=6.5)
            ax.text(0.97, 0.03, f"n {st['n']}\nr {st['r']:.2f}\nRMSE {st['rmse']:.2f}",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=5.8,
                    bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="none", alpha=0.85))
            if r_ == 0:
                ax.set_title("Velocity", fontsize=7, pad=3)
    cax = bottom.add_axes([0.3, 0.62, 0.4, 0.16])
    cb = bottom.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_label("Time-series r with EGMS", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    save(fig, f"benchmark25_port_combined{bc.SUFFIX}")


if __name__ == "__main__":
    main()
