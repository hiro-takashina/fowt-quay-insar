"""Paper figure (Fig. fig:s2, user and Wenjun, 2026-12-04): Sentinel-1 backscatter variability above the Sentinel-2
views of each port, on the Sentinel-2 background of Fig. quay_zoom. Replaces site_s2_amp_assembly.py in the paper
(that script and its figure are kept).

Row order since 2026-12-07 (user): Sentinel-2 mean on top, the red box magnified in the middle, Sentinel-1 std at the
bottom; the "row" numbers below are the original order.

One column per port, one header per column: "(a) Port-la-Nouvelle", "(b) Ferrol" (no panel letters below it).
  row 1  temporal standard deviation of the crop stack's backscatter over the operation window
         (site_amp_assembly.CASES), computed in radar geometry with RG_LOOKS x AZ_LOOKS looks (about 14 m x 14 m),
         per-date reference as site_s2_amp_assembly.crop_stats; each looked pixel drawn at its geocoded UTM position,
         so the cells follow range and azimuth and the processed area is not parallel to the axes
  row 2  mean of the Sentinel-2 scenes of Fig. quay_zoom (assembly_quay_zoom.PORTS scenes) over the area of row 1
         (stack box extent, user 2026-12-07), the Fig. quay_zoom magnified area in red
  row 3  the red box magnified on the same mean, substructure boxes in yellow (assembly_quay_zoom.turbine_boxes)

Output: site_s2_amp_overlay<SUFFIX>.png (600 dpi) and .pdf in FIGURES. Crop modes only.
Usage (WSL, insar env):  WES_PRODUCTS=crop_ref python site_s2_amp_overlay.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _repo  # noqa: E402,F401  (puts the repository on sys.path)
import site_s2_amp_assembly as base  # noqa: E402  (crop stack paths, layout)
import site_amp_assembly as amp  # noqa: E402
import site_s2_assembly as s2  # noqa: E402
import assembly_quay_zoom as qz  # noqa: E402  (Sentinel-2 scenes, magnified box, substructure boxes)
import products as prod  # noqa: E402
from paths import FIGURES  # noqa: E402

import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402

KEYS = {"Port-la-Nouvelle": "pln", "Ferrol": "ferrol"}
assert prod.CROP, "run with WES_PRODUCTS=crop_ref"


def mean_chip(P, wide=False):
    """Mean of the Fig. quay_zoom scenes over a whole chip (wide: PLN's wider same-date chip)."""
    d = qz.S2 / "port_la_nouvelle" if wide and P["name"] == "Port-la-Nouvelle" else P["s2dir"]
    imgs = []
    for sc in P["scenes"]:
        with rasterio.open(d / f"{sc}_TCI.tif") as src:
            imgs.append(src.read().astype(float) / 255.0)
            b = src.bounds
    assert len({im.shape for im in imgs}) == 1
    return np.moveaxis(np.mean(imgs, axis=0), 0, -1), (b.left, b.right, b.bottom, b.top)


RG_LOOKS, AZ_LOOKS = 4, 1      # about 14 x 14 m on the ground (range 3.3-3.6 m ground, azimuth 13.9-14.2 m)


def radar_stats(case):
    """Temporal std (dB) of the crop stack's backscatter in radar geometry, RG_LOOKS x AZ_LOOKS looks; per-date
    reference as site_s2_amp_assembly.crop_stats (median dB of the pixels whose temporal median is at or above the
    crop median). Returns std (azimuth, range looks), ground spacing ratio (azimuth / range), N, track."""
    import h5py
    from pyproj import Transformer
    trk, zone = base.CROP_TRK[case["title"]], case["q"][2]
    w = base.CROP_SLC.format(trk=trk, stk=prod.stack_of(trk))   # asm | asmx (WES_FERROL_STACK, 2026-12-05)
    with h5py.File(f"{w}/geometryRadar.h5") as g:
        lat, lon = g["latitude"][()], g["longitude"][()]
    x, y = Transformer.from_crs("EPSG:4326", f"EPSG:326{zone}", always_xy=True).transform(lon, lat)
    dr = np.hypot(np.diff(x, axis=1), np.diff(y, axis=1)).mean()
    da = np.hypot(np.diff(x, axis=0), np.diff(y, axis=0)).mean()
    assert y[-1, 0] > y[0, 0] and x[0, -1] > x[0, 0], "expected row 0 south and range increasing east"
    with h5py.File(f"{w}/slcStack.h5") as f:
        d = np.array([s.decode() for s in f["date"][()]])
        c = (d >= case["camp"][0]) & (d <= case["camp"][1]) & ~np.isin(d, list(amp.DEAD))
        pw = np.stack([np.maximum(np.abs(f["slc"][k]).astype(np.float64), 1e-6) ** 2 for k in np.flatnonzero(c)])
    nt, na, nr = pw.shape
    dbp = 10 * np.log10(pw.reshape(nt, -1))
    pm = np.median(dbp, axis=0)
    ref = np.median(dbp[:, pm >= np.median(pm)], axis=1)
    ml = pw[:, : na // AZ_LOOKS * AZ_LOOKS, : nr // RG_LOOKS * RG_LOOKS].reshape(
        nt, na // AZ_LOOKS, AZ_LOOKS, nr // RG_LOOKS, RG_LOOKS).mean(axis=(2, 4))
    rel = 10 * np.log10(ml) - ref[:, None, None]
    std = rel.std(axis=0)
    lk = lambda a: a[: na // AZ_LOOKS * AZ_LOOKS, : nr // RG_LOOKS * RG_LOOKS].reshape(
        na // AZ_LOOKS, AZ_LOOKS, nr // RG_LOOKS, RG_LOOKS).mean(axis=(1, 3))
    xc, yc = lk(x), lk(y)                       # UTM centre of each looked pixel
    print(f"{case['title']:17s} {trk} radar: {c.sum()} dates {d[c][0]}..{d[c][-1]}; {na} x {nr} px, "
          f"{RG_LOOKS} x {AZ_LOOKS} looks, ground {dr * RG_LOOKS:.1f} x {da * AZ_LOOKS:.1f} m; std median "
          f"{np.median(std):.2f} dB, 5/50/95 {np.round(np.percentile(std, [5, 50, 95]), 2)} dB")
    return std, xc, yc, int(c.sum()), trk


def sdr(case):
    return radar_stats(case)


def km_axes(ax, major, minor, ylabel=True):
    km = FuncFormatter(lambda v, _: f"{v / 1000:g}")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(major))
        axis.set_minor_locator(MultipleLocator(minor))
        axis.set_major_formatter(km)
    ax.tick_params(labelsize=7)
    ax.set_xlabel("Easting (km)", labelpad=2)
    ax.set_ylabel("Northing (km)", labelpad=2)


def scale_bar(ax, m, right=False, pad=0.06, yb=0.07):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    w, h = x1 - x0, y1 - y0
    bx, by = (x1 - pad * w - m if right else x0 + pad * w), y0 + yb * h
    ax.plot([bx, bx + m], [by, by], color="w", lw=2.5, solid_capstyle="butt",
            path_effects=[pe.Stroke(linewidth=4, foreground="k"), pe.Normal()], zorder=6)
    ax.text(bx + m / 2, by + 0.03 * h, f"{m:g} m", color="w", ha="center", va="bottom", fontsize=7,
            path_effects=s2.HALO, zorder=6)


NC, PANEL, COL_L, MR, CBAR = base.NC, base.PANEL, base.COL_L, base.MR, base.CBAR
# substructure boxes, quay-area outlines and their legend in row 3; off since 2026-12-07 (user: "remove the yellow
# box and white quay for this figure"); FIG8_OUTLINES=1 restores them
OUTLINES = os.environ.get("FIG8_OUTLINES", "0") == "1"
LEG = 0.42 if OUTLINES else 0.0   # extra right margin for the substructure legend
FIG_W = base.FIG_W + LEG
# one header per port above its column, no panel letters below it (user, 2026-12-04)
MT, MB = base.MT + 0.24, base.MB
VGAP1, VGAP2 = base.VGAP + 0.14, base.VGAP - 0.12   # row 2 has a two-line title, row 3 none
FIG_H = MT + 3 * PANEL + VGAP1 + VGAP2 + MB


def target_outlines(key, P):
    """Outline(s) of the quay area whose points make up Figs. quay_ts and quay_spread_date, as drawn there
    (assembly_quay_ts.draw_port): PLN the substructure boxes grown by BOX_BUF_M, Ferrol the quay AOI cut to that
    figure's map box (user, 2026-12-07: "include targeted area that will be discussed in figure 12 and 13")."""
    import pandas as pd
    import shapely
    from pyproj import Transformer
    import assembly_quay_ts as qt
    S = pd.read_csv(P["sites"])
    Sq = S[qt.QUAY[key][1](S) & ~S.name.isin(qz.DROP[key])]
    sx, sy = Sq.e.to_numpy(), Sq.nn.to_numpy()
    if qt.SELECT[key] == "boxes":
        h = qz.TURB_M / 2
        g = shapely.union_all([shapely.box(e - h, n - h, e + h, n + h).buffer(qt.BOX_BUF_M) for e, n in zip(sx, sy)])
    else:
        lat_, lon_ = np.array(qt.AOI[key]).T
        ax_, ay_ = Transformer.from_crs("EPSG:4326", f"EPSG:326{P['zone']}", always_xy=True).transform(lon_, lat_)
        g = shapely.make_valid(shapely.Polygon(np.c_[ax_, ay_]))
        if qt.AOI_BUF[key]:
            g = shapely.buffer(g, qt.AOI_BUF[key])
        box = qt.original_box(P, sx, sy) if key == "ferrol" else P["box"]
        if key == "ferrol" and qt.FERROL_RECT:   # rectangle along the quay, old extent (2026-12-07)
            return [qt.ferrol_rect(ax_, ay_, box)]
        g = g.intersection(shapely.box(*box))
    return [np.c_[p.exterior.xy] for p in getattr(g, "geoms", [g])]


def mean_dates(P):
    import datetime as dt
    ds = [dt.date.fromisoformat(s) for s in P["scenes"]]
    dl = [f"{d.day} {d:%b}" for d in ds]
    return ", ".join(dl[:-1]) + " and " + dl[-1] + f" {ds[0].year}"


def main():
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    # rows top to bottom (user, 2026-12-07: "move the sentinel-1 image to the bottom"): Sentinel-2 mean (two-line
    # title), the red box magnified (no title), Sentinel-1 std (two-line title); was Sentinel-1 on top
    yin = [MB + 2 * PANEL + VGAP1 + VGAP2, MB + PANEL + VGAP1, MB]   # row bottoms, inches
    y = {r: v / FIG_H for r, v in enumerate(yin)}
    R_S2, R_ZOOM, R_S1 = 0, 1, 2
    col = [COL_L + i * (COL_L + PANEL) for i in range(NC)]
    for i, case in enumerate(base.SAR):
        P = qz.PORTS[KEYS[case["title"]]]
        img, cext = mean_chip(P, wide=True)
        zone = case["q"][2]
        bx0, by0, bx1, by1 = P["box"]

        # row 1: Sentinel-1 standard deviation in radar geometry (user, 2026-12-04: "by range and azimuth"); row 0
        # of the stack is its southern edge, so azimuth runs up and range to the right (ascending, east-looking)
        # each looked radar pixel drawn as a cell at its geocoded UTM position (user, 2026-12-04: "northing and
        # easting should be the axis but do the plot in pixel and azimuth direction"), so the cells follow the
        # range and azimuth directions and the processed area is not parallel to the axes
        std, xc, yc, n, trk = sdr(case)
        ax = fig.add_axes([col[i] / FIG_W, y[R_S1], PANEL / FIG_W, PANEL / FIG_H])
        im = ax.pcolormesh(xc, yc, std, shading="nearest", cmap="magma", vmin=amp.STD_LIM[0],
                           vmax=amp.STD_LIM[1], rasterized=True)
        amp.axes_style(ax, zone)
        prod.fit_to_stack_box(ax, trk, zone)
        ax.set_aspect("equal")
        # centred over the panel column (user, 2026-12-07; was left-aligned at the column margin)
        fig.text((col[i] + PANEL / 2) / FIG_W, (yin[0] + PANEL + 0.42) / FIG_H, f"({'ab'[i]}) {case['title']}",
                 fontsize=9, ha="center", va="bottom")
        ax.set_title(f"Sentinel-1\n{case['label'].replace('--', chr(8211))} (N = {n})", fontsize=8, pad=4)

        # row 2: Sentinel-2 mean of the Fig. 11 scenes over the whole chip, Fig. 11 magnified area in red
        ax1 = fig.add_axes([col[i] / FIG_W, y[R_S2], PANEL / FIG_W, PANEL / FIG_H])
        # same area as row 1 (user, 2026-12-07: "use same area in top and middle row"): the stack box extent, on the
        # wide chip, which covers it at both ports (the PLN outer-quay chip stops 75 m short of its west edge)
        ax1.imshow(img, extent=cext, interpolation="nearest")
        prod.fit_to_stack_box(ax1, trk, zone); ax1.set_aspect("equal")
        km_axes(ax1, 1000, 250)
        # lower and further left: at 0.07 the Ferrol label ran into the red box (user, 2026-12-07)
        scale_bar(ax1, 500, pad=0.04, yb=0.04)
        ax1.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec=qz.C_BOX, lw=1.2, zorder=6))
        ax1.set_title(f"Sentinel-2, mean of\n{mean_dates(P)}", fontsize=8, pad=4)

        # row 3: the red box magnified, substructures in yellow as in Fig. 11
        ax2 = fig.add_axes([col[i] / FIG_W, y[R_ZOOM], PANEL / FIG_W, PANEL / FIG_H])
        ax2.imshow(img, extent=cext, interpolation="nearest")
        if OUTLINES:
            qz.turbine_boxes(ax2, P["sites"], lw=1.0, key=KEYS[case["title"]])
            for p in ax2.patches:
                p.set_zorder(5)
            for o in target_outlines(KEYS[case["title"]], P):   # white dashed as in Figs. quay_ts / quay_spread_date
                ax2.add_patch(plt.Polygon(o, closed=True, fill=False, ec="w", lw=1.2, ls="--", zorder=5.5))
        ax2.set_xlim(bx0, bx1); ax2.set_ylim(by0, by1); ax2.set_aspect("equal")
        km_axes(ax2, 500, 100)
        scale_bar(ax2, 250, pad=0.04, yb=0.04)   # placed as in the overview (user, 2026-12-07: "match too")
        for spine in ax2.spines.values():
            spine.set_edgecolor(qz.C_BOX); spine.set_linewidth(1.2)

    cax = fig.add_axes([(col[-1] + PANEL + 0.12) / FIG_W, y[R_S1], CBAR / FIG_W, PANEL / FIG_H])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=7)
    cb.set_label("Std of backscatter (dB)", fontsize=7, labelpad=2)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    if OUTLINES:
        fig.legend(handles=[Line2D([], [], ls="", marker="s", ms=8, mfc="none", mec=qz.C_TURB, mew=1.2,
                                   label="Substructure")],   # quay-area entry removed (user, 2026-12-07)
                   loc="center left", frameon=False, fontsize=7, handletextpad=0.3,
                   bbox_to_anchor=((col[-1] + PANEL + 0.02) / FIG_W, (y[R_ZOOM] * FIG_H + PANEL / 2) / FIG_H))
    for e in ("png", "pdf"):
        out = FIGURES / f"site_s2_amp_overlay{prod.SUFFIX}.{e}"
        fig.savefig(out, dpi=600)
        print(out)
    print(f"figure {FIG_W:.2f} x {FIG_H:.2f} in")


if __name__ == "__main__":
    main()
