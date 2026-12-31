"""Figures: LOS velocity of the four assembly stacks, one figure per processor.

Rows = ports, columns = ascending / descending:
  Port-la-Nouvelle  T132 (asc, 2025-01..2026-06)  T37 (desc, 2025-01..2026-06)
  Ferrol            T147 (asc, 2019-01..2020-05)  T125 (desc, 2019-01..2020-05)
Products (as exported, no re-referencing, no point filtering):
  StaMPS  04_raw_outputs/stamps/<site>_<trk>_asm_bench/export_vd/ps_velocity.csv
          (DA 0.4, v-d: no orbital-ramp removal, reference = whole network; v-do kept as a check variant)
  SARvey  04_raw_outputs/sarvey/<trk>_asm_pub25_sb/ps_velocity.csv
          (sb_p60_nops_aps, SARvey's own reference; star_p80 kept as a check variant)
Velocity is per track in its own line of sight (positive = towards the
satellite); ascending and descending are not combined. Same 3 km frames as the
benchmark maps; background is the lightened Sentinel-2 true-colour chip that
defines each frame (site_point_maps.background): PLN 2025-10-30, Ferrol
2020-03-28, both inside their stack's span. Largest |v| drawn on top.

Output: assembly_vel_<stamps|sarvey>.png (600 dpi) and .pdf in FIGURES.

Usage (WSL, insar env):  python assembly_vel_maps.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _repo  # noqa: E402,F401  (puts the repository on sys.path)
import products as prod  # noqa: E402  (WES_PRODUCTS=crop: 125 x 500 px crop products, outputs suffixed)
from paths import FIGURES, RAW_OUTPUTS  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark25_points_map as bpm  # noqa: E402
import site_point_maps as spm  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pyproj import Transformer  # noqa: E402
import rasterio  # noqa: E402

RAW = RAW_OUTPUTS
VLIM = 20.0   # colour scale +-VLIM mm/yr; 20 since 2026-12-07 (user: "increase the colour scale range"; PLN moles p5 -16 to -29 mm/yr), was 10
PORTS = [
    dict(name="Port-la-Nouvelle", zone=31, frame=prod.port_frame("Port-la-Nouvelle", bpm.ROWS[0]["frame"]),
         stacks=[("T132", "ascending", "pln"), ("T37", "descending", "pln")]),
    dict(name="Ferrol", zone=29, frame=prod.port_frame("Ferrol", bpm.ROWS[1]["frame"]),
         stacks=[("T147", "ascending", "ferrol"), ("T125", "descending", "ferrol")]),
]
PROC = {
    # paper since 2026-11-09 (user): v-d, DEM error removed, no orbital-ramp removal, no SCN
    "stamps": ("StaMPS", lambda trk, site: prod.stamps_asm(site, trk) / "ps_velocity.csv"),
    # check variant, not in the paper: the earlier v-do export (orbital ramp removed)
    "stamps_vdo": ("StaMPS (v-do)",
                   lambda trk, site: prod.stamps_asm(site, trk, "export_vdo") / "ps_velocity.csv"),
    # paper set since 2026-11-09 (user): sb network (num_ifgs 3, max_tbase 100 d), coherence_p2 0.6,
    # phase linking on, use_ps false, APS on (sb_p60_nops_aps, config_pub25_sb_*)
    "sarvey": ("SARvey", lambda trk, site: prod.sarvey_asm(trk) / "ps_velocity.csv"),
    # check variants, not in the paper: the earlier paper set (star_p80_nops_aps) and star at 0.6
    "sarvey_star_p80": ("SARvey (star, coherence_p2 0.8)",
                        lambda trk, site: RAW / "sarvey" / f"{trk}_asm_pub25_p80" / "ps_velocity.csv"),
    "sarvey_p60": ("SARvey (coherence_p2 0.6)",
                   lambda trk, site: RAW / "sarvey" / f"{trk}_asm_pub25" / "ps_velocity.csv"),
}


def main():
    for key, (label, path) in PROC.items():
        fig = plt.figure(figsize=(0.95 + 2.05 * 2, 2.2 * 2 + 0.75), layout="constrained")
        gs = fig.add_gridspec(2, 2)
        for r, port in enumerate(PORTS):
            with rasterio.open(port["frame"]) as src:
                b = src.bounds
            to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:326{port['zone']}", always_xy=True)
            for c, (trk, direction, site) in enumerate(port["stacks"]):
                d = pd.read_csv(path(trk, site))
                x, y = to_utm.transform(d.lon.to_numpy(), d.lat.to_numpy())
                v = d.vel_mm_yr.to_numpy()
                k = (x >= b.left) & (x <= b.right) & (y >= b.bottom) & (y <= b.top) & np.isfinite(v)
                o = np.argsort(np.abs(v[k]))
                print(f"{label} {port['name']} {trk}: {len(d)} points, {k.sum()} in the frame; velocity median "
                      f"{np.median(v[k]):+.2f}, 5-95 % {np.percentile(v[k], 5):+.2f} .. {np.percentile(v[k], 95):+.2f} mm/yr")
                ax = fig.add_subplot(gs[r, c])
                spm.background(ax, port["frame"])
                spm.axes_style(ax, port["zone"], c == 0, r == 1)
                ax.set_title(f"{port['name']} {trk} ({direction})", fontsize=8, pad=4)
                sc = ax.scatter(x[k][o], y[k][o], s=spm.MS, c=v[k][o], cmap="RdBu_r", vmin=-VLIM, vmax=VLIM, lw=0,
                                rasterized=True)
                prod.draw_stack_box(ax, trk, port["zone"])   # crop box (crop modes only)
                prod.fit_to_stack_box(ax, trk, port["zone"])   # centred on the box (crop modes only)
                if c == 0:
                    ax.set_ylabel(f"Northing (km, UTM {port['zone']}N)", fontsize=7, labelpad=2)
        cb = fig.colorbar(sc, ax=fig.axes, location="bottom", shrink=0.5, aspect=30, extend="both")
        cb.set_label(f"{label} LOS velocity (mm/yr), positive towards the satellite", fontsize=7)
        cb.ax.tick_params(labelsize=6)
        for ext in ("png", "pdf"):
            fig.savefig(FIGURES / f"assembly_vel_{key}{prod.SUFFIX}.{ext}", dpi=600)
        plt.close(fig)
        print(FIGURES / f"assembly_vel_{key}{prod.SUFFIX}.png")
    combined()


# Breakwater tips in UTM metres, from the last SARvey point on each breakwater (T37 for the
# PLN outer breakwater, whose T132 points stop ~170 m short; T147 at Ferrol), 2026-11-19.
TIPS = {"Port-la-Nouvelle": [(506_730.0, 4_762_080.0), (506_300.0, 4_762_200.0)],
        "Ferrol": [(554_210.0, 4_811_345.0)]}
TIP_R = 150.0
SHOW_TIPS = False   # circles removed (user, 2026-11-23)
C_ROW = {"stamps": "#FF1F1F", "sarvey": "#1F4FFF"}   # row label colours, as assembly_quay_zoom.C (user, 2026-11-23)


def combined():
    """Paper figure: (a) Port-la-Nouvelle and (b) Ferrol side by side as in the benchmark figure
    (user, 2026-11-23; was (a) StaMPS / (b) SARvey); in each half rows = StaMPS / SARvey (paper set),
    columns = ascending / descending; one colour bar.
    Output: assembly_vel_combined.png (600 dpi) and .pdf."""
    if prod.CROP:
        return combined_crop()
    fig = plt.figure(figsize=(7.2, 4.6), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 0.17])
    halves = top.subfigures(1, 2, wspace=0.04)
    for half, tag, port in zip(halves, ("(a)", "(b)"), PORTS):
        half.suptitle(f"{tag} {port['name']}", fontsize=9)
        gs = half.add_gridspec(2, 2)
        with rasterio.open(port["frame"]) as src:
            b = src.bounds
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:326{port['zone']}", always_xy=True)
        for r, key in enumerate(("stamps", "sarvey")):
            label, path = PROC[key]
            for c, (trk, direction, site) in enumerate(port["stacks"]):
                d = pd.read_csv(path(trk, site))
                x, y = to_utm.transform(d.lon.to_numpy(), d.lat.to_numpy())
                v = d.vel_mm_yr.to_numpy()
                k = (x >= b.left) & (x <= b.right) & (y >= b.bottom) & (y <= b.top) & np.isfinite(v)
                o = np.argsort(np.abs(v[k]))
                ax = half.add_subplot(gs[r, c])
                spm.background(ax, port["frame"])
                spm.axes_style(ax, port["zone"], c == 0, r == 1)
                ax.tick_params(labelsize=5.5)
                ax.xaxis.label.set_size(6)
                ax.set_title(direction.capitalize(), fontsize=8.5, pad=2)   # direction only, larger (user, 2026-11-25); port in the half title
                sc = ax.scatter(x[k][o], y[k][o], s=spm.MS * 0.6, c=v[k][o], cmap="RdBu_r", vmin=-VLIM,
                                vmax=VLIM, lw=0, rasterized=True)
                # number of points drawn (in the frame), replaces the counts in the text (user, 2026-11-19)
                ax.text(0.03, 0.97, f"n = {k.sum():,}".replace(",", " "), transform=ax.transAxes, va="top",
                        ha="left", fontsize=5.5, bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.85))
                print(f"{label} {port['name']} {trk}: {len(d)} points, {k.sum()} in the frame")
                if SHOW_TIPS:                              # breakwater tips (user, 2026-11-19; off 2026-11-23)
                    for tx, ty in TIPS[port["name"]]:
                        ax.add_patch(plt.Circle((tx, ty), TIP_R, fc="none", ec="k", lw=0.8, zorder=5))
                if c == 0:
                    # row name on the y axis (Wenjun, 2026-11-20: port; processor since the rows are
                    # processors, user 2026-11-23)
                    ax.set_ylabel("Northing (km)", fontsize=6, labelpad=1)
                    # the row name as a bold line outside the Northing label
                    ax.annotate(label, xy=(0, 0.5), xycoords="axes fraction", xytext=(-30, 0),
                                textcoords="offset points", rotation=90, ha="right", va="center",
                                fontsize=7, color=C_ROW[key])   # no bold (user, 2026-11-23)
    fig.canvas.draw()
    for half in halves:                    # title centred over the map columns (user, 2026-11-17)
        inv = half.transSubfigure.inverted()
        xs = [inv.transform(ax.bbox.get_points())[:, 0] for ax in half.axes]
        half._suptitle.set_x(0.5 * (min(x[0] for x in xs) + max(x[1] for x in xs)))
    cax = bottom.add_axes([0.3, 0.68, 0.4, 0.14])
    cb = bottom.colorbar(sc, cax=cax, orientation="horizontal", extend="both")
    cb.set_label("LOS velocity (mm/yr)", fontsize=7)   # short labels (user, 2026-11-17)
    cb.ax.tick_params(labelsize=6)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"assembly_vel_combined{prod.SUFFIX}.{ext}", dpi=600)
    plt.close(fig)
    print(FIGURES / "assembly_vel_combined.png")


def combined_crop():
    """Crop modes (user, 2026-12-02: "figure 9 is not aligned", "use the same size"): the layout of combined()
    on a fixed grid (see the 2026-12-02 note below: one panel height, column width from the box shape)."""
    # 2026-12-02 (user: "the node of the box attached to plot box"): each panel's extent is its own box's
    # bounding rectangle again (corners on the four edges, no stretch). All panels share one height P, and each
    # column (one track, StaMPS above SARvey) takes the width P * w/h of its box (0.98-1.08), so rows and
    # columns stay aligned.
    exts = {t: prod.stack_box_extent(t, p["zone"]) for p in PORTS for t, _, _ in p["stacks"]}
    ratio = {t: (e[1] - e[0]) / (e[3] - e[2]) for t, e in exts.items()}
    W, L, g, G, R = 7.2, 0.62, 0.06, 0.62, 0.05
    P = (W - L - 2 * g - G - R) / sum(ratio.values())           # common panel height, inches
    T_HALF, T_COL, ROW_GAP, B_AX, CB = 0.22, 0.17, 0.32, 0.30, 0.50
    H = T_HALF + T_COL + P + ROW_GAP + P + B_AX + CB
    fig = plt.figure(figsize=(W, H))
    wid = [[P * ratio[t] for t, _, _ in p["stacks"]] for p in PORTS]   # column widths, inches
    x_half = [L, L + sum(wid[0]) + g + G]
    for h, (tag, port) in enumerate(zip(("(a)", "(b)"), PORTS)):
        fig.text((x_half[h] + (sum(wid[h]) + g) / 2) / W, 1 - 0.04 / H, f"{tag} {port['name']}", ha="center",
                 va="top", fontsize=9)
        with rasterio.open(port["frame"]) as src:
            b = src.bounds
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:326{port['zone']}", always_xy=True)
        for r, key in enumerate(("stamps", "sarvey")):
            label, path = PROC[key]
            top = T_HALF + T_COL + r * (P + ROW_GAP)                 # inches from the figure top
            for c, (trk, direction, site) in enumerate(port["stacks"]):
                d = pd.read_csv(path(trk, site))
                x, y = to_utm.transform(d.lon.to_numpy(), d.lat.to_numpy())
                v = d.vel_mm_yr.to_numpy()
                k = (x >= b.left) & (x <= b.right) & (y >= b.bottom) & (y <= b.top) & np.isfinite(v)
                o = np.argsort(np.abs(v[k]))
                ax = fig.add_axes([(x_half[h] + c * (wid[h][0] + g)) / W, 1 - (top + P) / H, wid[h][c] / W, P / H])
                spm.background(ax, port["frame"])
                spm.axes_style(ax, port["zone"], c == 0, r == 1)
                ax.tick_params(labelsize=5.5)
                ax.xaxis.label.set_size(6)
                ax.set_title(direction.capitalize(), fontsize=8.5, pad=2)
                sc = ax.scatter(x[k][o], y[k][o], s=spm.MS * 0.6, c=v[k][o], cmap="RdBu_r", vmin=-VLIM,
                                vmax=VLIM, lw=0, rasterized=True)
                prod.draw_stack_box(ax, trk, port["zone"])
                prod.fit_to_stack_box(ax, trk, port["zone"])   # corners on the four edges
                # point count top-left for ascending, top-right for descending, inset a little from the frame, clear of the
                # dashed box line (user, 2026-12-02)
                ax.text(0.03 if c == 0 else 0.97, 0.978, f"n = {k.sum():,}".replace(",", " "), transform=ax.transAxes,
                        va="top", ha="left" if c == 0 else "right", fontsize=5.25, zorder=6,
                        bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85))
                print(f"{label} {port['name']} {trk}: {len(d)} points, {k.sum()} in the frame")
                if c == 0:
                    ax.set_ylabel("Northing (km)", fontsize=6, labelpad=1)
                    ax.annotate(label, xy=(0, 0.5), xycoords="axes fraction", xytext=(-30, 0),
                                textcoords="offset points", rotation=90, ha="right", va="center",
                                fontsize=7, color=C_ROW[key])
    print(f"   panel height {P:.3f} in, widths " + ", ".join(f"{t} {P * r:.3f}" for t, r in ratio.items()))
    cax = fig.add_axes([0.3, (0.32) / H, 0.4, 0.07 / H * 1.0])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both")
    cb.set_label("LOS velocity (mm/yr)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"assembly_vel_combined{prod.SUFFIX}.{ext}", dpi=600)
    fig.canvas.draw()
    for a in fig.axes[:-1]:
        bb = a.get_window_extent()
        print(f"   axes {a.get_title():10s} x0 {bb.x0:7.1f} y0 {bb.y0:7.1f} w {bb.width:6.1f} h {bb.height:6.1f} px")
    plt.close(fig)
    print(FIGURES / f"assembly_vel_combined{prod.SUFFIX}.png")


if __name__ == "__main__":
    if sys.argv[1:] == ["combined"]:
        combined()
    else:
        main()
