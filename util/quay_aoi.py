"""Quay area of interest: which points and pixels count as "the quay" in Figs. 8, 11, 12 and 13.

Two selection rules (SELECT, per port):
  boxes  points within BOX_BUF_M of the substructure footprints (squares of turb_m on the Sentinel-2 sites);
         Port-la-Nouvelle
  aoi    the quay polygon AOI; at Ferrol cut to a rectangle along the quay (ferrol_rect)
Points on the Sentinel-2 sea mask are dropped by the callers through on_water.

    from quay_aoi import build_region, on_water
    aoi, outlines, (ax, ay), box = build_region("pln", 31, sx, sy, map_box, turb_m)
    inside = aoi.contains_points(np.c_[x, y])
"""
import os
import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer

for _p in Path(__file__).resolve().parents:
    if (_p / "paths.py").exists():
        sys.path.insert(0, str(_p))
        break
from paths import RAW_INPUTS  # noqa: E402

# AOI drawn by hand (2026-11-16), (lat, lon) vertices
AOI = {"pln": [(43.01605964710353, 3.0654633751897262), (43.016612683455286, 3.0656940451625188),
               (43.01813448829171, 3.064674805738303), (43.0187071164211, 3.063961338148039),
               (43.01917384361746, 3.062223266725139), (43.01710295976259, 3.0612630359081665),
               (43.016063569383306, 3.0654687395981473)],
       "ferrol": [(43.458590648918765, -8.33428079080208), (43.4595874737331, -8.33565408180289),
                  (43.467109855985754, -8.31992560830924), (43.46626889077927, -8.319067301433734)]}
AOI_BUF = {"pln": 25.0, "ferrol": 0.0}   # m, AOI grown outward (PLN +25 m)
# per port: PLN boxes + 100 m, Ferrol the quay AOI polygon
SELECT = {"pln": os.environ.get("QUAY_SELECT_PLN", "boxes"), "ferrol": os.environ.get("QUAY_SELECT_FERROL", "aoi")}
BOX_BUF_M = float(os.environ.get("QUAY_BUF_M", "100"))   # 50 m leaves Ferrol T147 with no StaMPS point
# Ferrol quay area as a rectangle along the quay; QUAY_FERROL_RECT=0 restores the AOI cut by the old map box
FERROL_RECT = os.environ.get("QUAY_FERROL_RECT", "1") == "1"
# Sentinel-2 sea mask over each stack's period (NIR median, Otsu threshold, sea components only); 1 = sea
SEA_MASK = {"pln": RAW_INPUTS / "data" / "s2" / "pln_sea_2025-01_2026-06.tif",
            "ferrol": RAW_INPUTS / "data" / "s2" / "ferrol_sea_2019-01_2020-05.tif"}


def ferrol_rect(ax_, ay_, box):
    """Rectangle along the quay: the AOI strip's width across the quay, and along the quay the extent of the strip
    inside box (the old selection, AOI cut by the map box), so the cut ends become square to the quay."""
    import shapely
    strip = shapely.Polygon(np.c_[ax_, ay_])
    m = np.asarray(strip.minimum_rotated_rectangle.exterior.coords)[:4]
    e = np.diff(np.vstack([m, m[:1]]), axis=0)
    u = e[np.argmax(np.hypot(*e.T))]
    u = u / np.hypot(*u)
    v = np.array([-u[1], u[0]])
    old = np.asarray(strip.intersection(shapely.box(*box)).exterior.coords)
    pu, pv = (old - m[0]) @ u, (m - m[0]) @ v
    return m[0] + np.outer([pu.min(), pu.max(), pu.max(), pu.min()], u) + np.outer([pv.min(), pv.min(), pv.max(), pv.max()], v)


def on_water(key, x, y, zone):
    """True where the Sentinel-2 sea mask says sea (points outside the mask count as land)."""
    import rasterio
    with rasterio.open(SEA_MASK[key]) as src:
        mx, my = Transformer.from_crs(f"EPSG:326{zone}", src.crs, always_xy=True).transform(x, y)
        v = np.array([s_[0] for s_ in src.sample(zip(mx, my))])
    return v == 1


def build_region(key, zone, sx, sy, map_box, turb_m, ferrol_box=None):
    """Quay selection of one port in UTM.

    key        pln | ferrol
    zone       UTM zone number (EPSG:326<zone>)
    sx, sy     substructure sites (UTM), used by the "boxes" rule
    map_box    (x0, y0, x1, y1) of the magnified map; points must also lie inside the returned box
    turb_m     side of a substructure footprint (m)
    ferrol_box (x0, y0, x1, y1) that replaces map_box at Ferrol (the extent of the earlier quay figure)
    Returns (aoi, outlines, (ax, ay), box): aoi has contains_points(N x 2); outlines is a list of closed
    rings for drawing; ax, ay are the outline vertices; box is the final (x0, y0, x1, y1).
    """
    from matplotlib.path import Path as MPath
    lat_, lon_ = np.array(AOI[key]).T
    ax_, ay_ = Transformer.from_crs("EPSG:4326", f"EPSG:326{zone}", always_xy=True).transform(lon_, lat_)
    if AOI_BUF[key]:
        import shapely
        g_ = shapely.buffer(shapely.make_valid(shapely.Polygon(np.c_[ax_, ay_])), AOI_BUF[key])
        g_ = max(getattr(g_, "geoms", [g_]), key=lambda gg: gg.area)
        ax_, ay_ = (np.asarray(v) for v in g_.exterior.xy)
    aoi = MPath(np.c_[ax_, ay_])
    outlines = [np.c_[ax_, ay_]]
    bx0, by0, bx1, by1 = map_box
    if key == "ferrol":   # Ferrol: inside the box of the earlier quay figure, not the whole AOI
        bx0, by0, bx1, by1 = ferrol_box
        if FERROL_RECT and SELECT[key] == "aoi":
            rect = ferrol_rect(ax_, ay_, (bx0, by0, bx1, by1))
            ax_, ay_ = rect[:, 0], rect[:, 1]
            aoi = MPath(rect)
            outlines = [rect]
            bx0, by0 = min(bx0, ax_.min()), min(by0, ay_.min())
            bx1, by1 = max(bx1, ax_.max()), max(by1, ay_.max())
            cx_, cy_, h_ = (bx0 + bx1) / 2, (by0 + by1) / 2, max(bx1 - bx0, by1 - by0) / 2
            bx0, by0, bx1, by1 = cx_ - h_, cy_ - h_, cx_ + h_, cy_ + h_
    if SELECT[key] == "boxes":
        import shapely
        h = turb_m / 2
        reg = shapely.union_all([shapely.box(e - h, n - h, e + h, n + h).buffer(BOX_BUF_M) for e, n in zip(sx, sy)])
        geoms = list(getattr(reg, "geoms", [reg]))
        outlines = [np.c_[g.exterior.xy] for g in geoms]
        paths = [MPath(o) for o in outlines]

        class _Union:                       # contains_points over all parts of the region
            @staticmethod
            def contains_points(pts):
                return np.any([pp.contains_points(pts) for pp in paths], axis=0)
        aoi = _Union()
        ax_, ay_ = np.concatenate([o[:, 0] for o in outlines]), np.concatenate([o[:, 1] for o in outlines])
        if key == "ferrol":                 # map box must hold the whole region
            bx0, by0 = min(bx0, ax_.min()), min(by0, ay_.min())
            bx1, by1 = max(bx1, ax_.max()), max(by1, ay_.max())
    return aoi, outlines, (ax_, ay_), (bx0, by0, bx1, by1)
