"""Check figure: measurement points of the EGMS 2020-2025 benchmark, by processor.

Rows: Port-la-Nouvelle (isce_T132_egms25, T132 ascending, 2020-12-11..2025-11-27)
and Ferrol (isce_T147_egms25, T147 ascending, 2020-12-06..2025-11-28). Columns:
StaMPS, SARvey and EGMS L2a 2020-2025:
  StaMPS  bench_egms25/<trk>_egms25/da04_utw365_ug50_drn/export_vdo
          (DA 0.4 at the user's request, 2026-11-04, instead of the chosen
          DA 0.6 + weed_standard_dev inf, which put points on water;
          weed_standard_dev default 1 rad, unwrap_time_win 365 days, unwrap grid 50 m; all PS)
  SARvey  sarvey_<trk>_egms25_sweep/star_p80_nops_aps (p2 coh80), split into PS
          and DS by MiaplPy's maskPS
  EGMS    *_egms_<trk>_IW?_2020-2025_r5000.csv, split by mp_type (0 = PS)
Counts are the points inside each 3 km panel.

Background: OpenStreetMap tiles (zoom 15, cartopy, cached), drawn in each
port's UTM zone and lightened. The 3 km frames are those of the Sentinel-2
chips (PLN port_la_nouvelle_outerquay, Ferrol ferrol_fene); only their bounds
are read. OSM shows today's port, including the new PLN quay.

Output: benchmark25_points_map.png (600 dpi) and .pdf in FIGURES.

Usage (WSL, insar env):  python benchmark25_points_map.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _repo  # noqa: E402,F401  (puts the repository on sys.path)
from paths import EGMS_DATA, FIGURES, RAW_INPUTS  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import site_point_maps as spm  # noqa: E402

import cartopy.crs as ccrs  # noqa: E402
from cartopy.io.img_tiles import OSM  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pyproj import Transformer  # noqa: E402
import rasterio  # noqa: E402

D = spm.D
BENCH = Path("/mnt/work/insar/05_stamps/bench_egms25")   # no /home/hiro/data shim for the sweep
S2 = RAW_INPUTS / "data" / "s2"
ROWS = [
    dict(label="Port-la-Nouvelle (T132)", zone=31,
         stamps=BENCH / "T132_egms25" / "da04_utw365_ug50_drn" / "export_vdo" / "ps_velocity.csv",
         sarvey=(f"{D}/sarvey_T132_egms25_sweep/star_p80_nops_aps", "coh80"),
         egms=EGMS_DATA / "port_la_nouvelle_egms_T132_IW3_2020-2025_r5000.csv",
         frame=S2 / "port_la_nouvelle_outerquay" / "2025-10-30_TCI.tif"),
    dict(label="Ferrol (T147)", zone=29,
         stamps=BENCH / "T147_egms25" / "da04_utw365_ug50_drn" / "export_vdo" / "ps_velocity.csv",
         sarvey=(f"{D}/sarvey_T147_egms25_sweep/star_p80_nops_aps", "coh80"),
         egms=EGMS_DATA / "ferrol_fene_egms_T147_IW2_2020-2025_r5000.csv",
         frame=S2 / "ferrol_fene" / "2020-03-28_TCI.tif"),
]

# Benchmark products via BENCH_PRODUCTS (2026-12-01, user: switch the benchmark figures to the 125 x 500 px crop):
#   4km      (default) the 4 km paper products above; output names unchanged
#   crop125  125 x 500 px radar crop of each benchmark stack (MintPy subset.py, no SARvey masks):
#            StaMPS  04_raw_outputs/stamps/<pln|ferrol>_<trk>_egms25_px125x500/export_vd (paper StaMPS settings;
#                    unwrap grid 49 m PLN, 48 m Ferrol, Ferrol filter_grid_size 48 m; see unwrap_grid.txt, filter_grid.txt)
#            SARvey  sarvey_<trk>_egms25_crop125_dam_apsoff_p90_net3_pl, coherence_p2 0.6 (case G: phase linking on,
#                    num_siblings 20; sb, 3 interferograms per date, max 100 days; coherence_p1 0.9 on a 100 m grid;
#                    APS filter off; 2026-12-02, user: "Rerun with APS off"; was case F, dam_apson_p90_net3_pl)
#            EGMS points restricted to the crop box (px125x500_egms25_outlines.json); maps zoomed to the data
#            (frame_bounds) with the box drawn (draw_box); every output name gets SUFFIX "_crop125", so the paper figures are never overwritten.
import json  # noqa: E402
import os  # noqa: E402
import shapely  # noqa: E402
from paths import BOXES, PROC_OUTPUTS, RAW_OUTPUTS  # noqa: E402
BENCH_PRODUCTS = os.environ.get("BENCH_PRODUCTS", "4km")
assert BENCH_PRODUCTS in ("4km", "crop125"), BENCH_PRODUCTS
CROP = BENCH_PRODUCTS == "crop125"
SUFFIX = "_crop125" if CROP else ""
SARVEY_RUN_CROP = "dam_apsoff_p90_net3_pl"   # was dam_apson_p90_net3_pl until 2026-12-02
TAGS = ("T132_egms25", "T147_egms25")
if CROP:
    _box = json.loads((BOXES / "px125x500_egms25_outlines.json").read_text())
    for _row, _tag, _sv in zip(ROWS, TAGS, ("pln", "ferrol")):
        _row.update(tag=_tag, box=shapely.Polygon(np.asarray(_box[_tag]["outline"])),
                    stamps=RAW_OUTPUTS / "stamps" / f"{_sv}_{_tag}_px125x500" / "export_vd" / "ps_velocity.csv",
                    sarvey=(f"{D}/sarvey_{_tag}_crop125_{SARVEY_RUN_CROP}", "coh60"))


def frame_bounds(row):
    """Map frame (left, bottom, right, top) in UTM. 4km: the S2 chip's bounds (3 km). crop125 (user,
    2026-12-01: recentre both ports, zoom in as much as possible, box corners touching the plot box): the
    bounding box of the drawn crop box (box_ring), so its four corners sit on the four plot edges."""
    if not CROP:
        with rasterio.open(row["frame"]) as src:
            return src.bounds
    from rasterio.coords import BoundingBox
    x, y = Transformer.from_crs("EPSG:4326", f"EPSG:326{row['zone']}", always_xy=True).transform(*box_ring(row).T)
    return BoundingBox(x.min(), y.min(), x.max(), y.max())


def in_box(row, lon, lat):
    """True inside the row's crop box in crop125 mode; all True in 4km mode."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    return shapely.contains_xy(row["box"], lon, lat) if CROP else np.ones(len(lon), bool)


# Drawn crop box (user, 2026-12-01): PLN the DEM-geocoded outline (flat, 48-62 m ellipsoidal); Ferrol without the
# height correction, i.e. the box corners geocoded at one height, sea level (px125x500_egms25_outlines_h0.json,
# egms25_outlines_h0.py), so its edges are straight instead of bending along the western cliff. Point selection
# (in_box) always uses the DEM-geocoded outline.
BOX_H0 = {"T147_egms25"}


def box_ring(row):
    """Drawn crop box as a closed lon/lat ring (crop125 mode)."""
    if row["tag"] in BOX_H0:
        h0 = json.loads((BOXES / "px125x500_egms25_outlines_h0.json").read_text())
        return np.asarray(h0[row["tag"]]["corners_h0"])
    return np.asarray(row["box"].exterior.coords)


def draw_box(ax, row, zone):
    """Crop box outline, thin dashed black (crop125 mode only)."""
    if not CROP:
        return
    ring = box_ring(row)
    x, y = Transformer.from_crs("EPSG:4326", f"EPSG:326{zone}", always_xy=True).transform(ring[:, 0], ring[:, 1])
    ax.plot(x, y, c="k", lw=0.6, ls="--", transform=ccrs.UTM(zone), zorder=5)


COLS = ["StaMPS", "SARvey", "EGMS L2a 2020–2025"]
ZOOM = 15
OSM_ALPHA = 0.55                         # lightens the tiles on the white page
# in-panel "© OpenStreetMap contributors"; paper figures switch it off and credit the basemap in the
# caption instead (user, 2026-12-02: the text overlapped the points)
OSM_ATTRIB = True


def osm_axes(fig, spec, zone, bounds, tiler, first_col, last_row):
    utm = ccrs.UTM(zone)
    ax = fig.add_subplot(spec, projection=utm)
    x0, y0, x1, y1 = bounds
    ax.set_extent((x0, x1, y0, y1), crs=utm)
    ax.add_image(tiler, ZOOM, interpolation="bilinear", regrid_shape=2000, alpha=OSM_ALPHA)
    # GeoAxes only draws ticks set through set_xticks/set_yticks with a crs
    ax.set_xticks(np.arange(np.ceil(x0 / 1000) * 1000, x1, 1000), crs=utm)
    ax.set_yticks(np.arange(np.ceil(y0 / 1000) * 1000, y1, 1000), crs=utm)
    ax.set_xticks(np.arange(np.ceil(x0 / 250) * 250, x1, 250), minor=True, crs=utm)
    ax.set_yticks(np.arange(np.ceil(y0 / 250) * 250, y1, 250), minor=True, crs=utm)
    km = FuncFormatter(lambda v, _: f"{v / 1000:g}")
    ax.xaxis.set_major_formatter(km)
    ax.yaxis.set_major_formatter(km)
    ax.tick_params(labelsize=6.5, pad=1.5)
    if not first_col:
        ax.set_yticklabels([])
    if last_row:
        ax.set_xlabel("Easting (km)", fontsize=7, labelpad=1)
    if OSM_ATTRIB:
        ax.text(0.995, 0.008, "© OpenStreetMap contributors", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=4.5, bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.6))
    return ax, utm


def main():
    tiler = OSM(user_agent="NTNU-PortSHM-figure/1.0 (research use)", cache=True)
    fig = plt.figure(figsize=(0.95 + 2.05 * len(COLS), 2.2 * len(ROWS) + 0.55), layout="constrained")
    gs = fig.add_gridspec(len(ROWS), len(COLS))
    for r, row in enumerate(ROWS):
        b = frame_bounds(row)
        bounds = (b.left, b.bottom, b.right, b.top)
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:326{row['zone']}", always_xy=True)
        st = pd.read_csv(row["stamps"])
        sv = spm.load_sarvey(*row["sarvey"], f"EPSG:326{row['zone']}")
        eg = pd.read_csv(row["egms"])
        data = [(st.lon.to_numpy(), st.lat.to_numpy(), np.ones(len(st), bool)),
                (sv["lon"], sv["lat"], sv["ps"]),
                (eg.longitude.to_numpy(), eg.latitude.to_numpy(), eg.mp_type.to_numpy() == 0)]
        for c, (lon, lat, ps) in enumerate(data):
            ax, utm = osm_axes(fig, gs[r, c], row["zone"], bounds, tiler, c == 0, r == len(ROWS) - 1)
            if r == 0:
                ax.set_title(COLS[c], fontsize=8.5, pad=4)
            x, y = to_utm.transform(lon, lat)
            k = (x >= b.left) & (x <= b.right) & (y >= b.bottom) & (y <= b.top)
            if c == 2:
                k &= in_box(row, lon, lat)                 # EGMS restricted to the crop box (crop125 only)
            draw_box(ax, row, row["zone"])
            ax.scatter(x[k & ~ps], y[k & ~ps], s=spm.MS, c=spm.C_DS, lw=0, rasterized=True, transform=utm)
            ax.scatter(x[k & ps], y[k & ps], s=spm.MS, c=spm.C_PS, lw=0, rasterized=True, transform=utm)
            n_ps, n_ds = (k & ps).sum(), (k & ~ps).sum()
            spm.note(ax, f"PS {n_ps}" + (f"\nDS {n_ds}" if n_ds else ""))
            if c == 0:
                spm.row_label(ax, row)
            print(f"{row['label'].splitlines()[0]:16s} {COLS[c]:22s} all {len(lon):6d}  in panel PS {n_ps:6d} DS {n_ds:6d}")
    handles = [Line2D([], [], ls="", marker="o", ms=4, mfc=spm.C_PS, mec="none", label="Persistent scatterer (PS)"),
               Line2D([], [], ls="", marker="o", ms=4, mfc=spm.C_DS, mec="none", label="Distributed scatterer (DS)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"benchmark25_points_map{SUFFIX}.{ext}", dpi=600)
    print(FIGURES / f"benchmark25_points_map{SUFFIX}.png")


if __name__ == "__main__":
    main()
