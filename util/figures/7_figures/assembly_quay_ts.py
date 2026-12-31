"""Figure: displacement time series of the points closest to the moored turbine units, and
the distribution of their epoch-to-epoch increments.

Quays (user 2026-11-11): Port-la-Nouvelle southern basin only (sites of
campaign_monitoring/s2_presence/s2_sites.csv south of 43.020 N) and the Ferrol outer-port
quay (all three berths of s2_presence_ferrol). Points: per processor and track the N_PTS
points (paper sets, as assembly_quay_zoom) closest to any of those turbine sites.
Transform (labelled): each series minus its own value on the first date, so StaMPS
(referenced to its master date) and SARvey (first date) both start at 0. Always the first date (user, 2026-12-02:
"use first-date reference for figure 11 instead do not ever use this reference to mean"; a mean reference was tried
2026-12-01 and removed).
Increments: d(t_i) - d(t_(i-1)) of those series, every consecutive pair of dates (6 or
12 days apart), pooled per processor and track. No distribution is fitted (user, 2026-11-13);
the printout gives sd, excess kurtosis and the Shapiro-Wilk p-value.

Layout: (a) map of the selected points on the S2 composite of assembly_quay_zoom,
(b, c) time series on the ascending and descending track, campaign windows shaded;
per track: change histogram per processor, change by period (pre / during / post), and the
rate per period (least-squares slope per point, mean over points, bootstrap 95 %). Legend under the map;
campaign windows shaded but not in the legend.

Output: assembly_quay_ts_<pln|ferrol>.png (600 dpi) and .pdf in FIGURES, and the paper figures
assembly_quay_ts_combined / assembly_quay_change_period_combined (both ports, user 2026-11-19).
Usage:  python assembly_quay_ts.py [combined]
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import assembly_quay_zoom as qz  # noqa: E402  (also puts the repo root on sys.path)
from paths import FIGURES, RAW_INPUTS, RAW_OUTPUTS  # noqa: E402
import _repo  # noqa: E402
import products as prod  # noqa: E402  (WES_PRODUCTS=crop: 125 x 500 px crop products, outputs suffixed)
sys.path.insert(0, str(_repo.REPO / "0_sites"))
import sites as site_specs  # noqa: E402

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import AutoMinorLocator  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pyproj import Transformer  # noqa: E402
import rasterio  # noqa: E402
from rasterio.windows import from_bounds  # noqa: E402
from scipy import stats  # noqa: E402

N_PTS = 10          # points per processor and track, closest to a turbine site (user 2026-11-11)
PAD = 40.0          # m, map margin around the selected points
QUAY = {"pln": ("Southern basin", lambda S: S.lat < 43.020),
        "ferrol": ("Outer-port quay", lambda S: S.lat > 0)}
SITE_KEY = {"pln": "port_la_nouvelle", "ferrol": "ferrol_fene"}
C = qz.C
# quay area of interest (AOI polygons, selection rule, sea mask): 6_utils/quay_aoi.py
import os  # noqa: E402
from quay_aoi import (AOI, AOI_BUF, BOX_BUF_M, FERROL_RECT, SEA_MASK, SELECT, build_region,  # noqa: E402,F401
                      ferrol_rect, on_water)
C_AOI = "w"
# time-series style (user, 2026-11-26): "points" (paper default, dodged dots) or "lines" (connected
# series per point, written as assembly_quay_ts_combined_lines)
TS_STYLE = os.environ.get("QUAY_TS_STYLE", "points")
TS_SUFFIX = "" if TS_STYLE == "points" else f"_{TS_STYLE}"
# StaMPS export for the time series (user, 2026-11-26): export_vd (paper) or export_vds1000 (APS removed
# by StaMPS step 8, scn_wavelength 1000 m); a non-default export adds its name to the output file
# WES_PRODUCTS=crop_ref (2026-12-01) makes export_vd_ref (stable-ground reference circle) the default; its name is
# then carried by prod.SUFFIX ("_crop125_ref"), not repeated here
_EXP_DEF = "export_vd_ref" if prod.REF else "export_vd"
# points on water dropped (user, 2026-12-01: "exclude points on water for figure 11"; default on in the crop modes,
# QUAY_DROP_WATER=0 keeps them): Sentinel-2 sea mask over each stack's period (make_s2_water_mask.py, NIR median,
# Otsu threshold, sea components only), sampled at each point; 1 = sea
DROP_WATER = os.environ.get("QUAY_DROP_WATER", "1" if prod.CROP else "0") == "1"
STAMPS_EXPORT = os.environ.get("QUAY_STAMPS_EXPORT", _EXP_DEF)
CP_SUFFIX = "" if STAMPS_EXPORT == _EXP_DEF else f"_{STAMPS_EXPORT.replace('export_', '')}"
TS_SUFFIX += CP_SUFFIX
# QUAY_SARVEY_DERAMP=1 (user, 2026-11-30): SARvey series with a plane removed per date, fitted over all
# exported points of the product (StaMPS-like 'o'); adds _svderamp to the output names
SARVEY_DERAMP = os.environ.get("QUAY_SARVEY_DERAMP", "0") == "1"
if SARVEY_DERAMP:
    CP_SUFFIX += "_svderamp"; TS_SUFFIX += "_svderamp"
# QUAY_SARVEY_RUN (user, 2026-11-30): SARvey product <trk>_asm_pub25_<run>; default "sb" (paper);
# e.g. "sb_aps100" = APS filtering grid_size 100 m. A non-default run adds _sv-<run> to the output names
# WES_PRODUCTS=crop (products.py, 2026-12-01) switches both defaults to the crop products and adds _crop125
_SV_DEF = prod.SARVEY_RUN_CROP if prod.CROP else "sb"
SARVEY_RUN = os.environ.get("QUAY_SARVEY_RUN", _SV_DEF)
if SARVEY_RUN != _SV_DEF:
    CP_SUFFIX += f"_sv-{SARVEY_RUN}"; TS_SUFFIX += f"_sv-{SARVEY_RUN}"
# QUAY_STAMPS_RUN (user, 2026-12-01): StaMPS product <port>_<trk>_<run>; default "asm_bench" (paper);
# "asm_aoi1k" = small-AOI run. The map box still comes from the paper products (original_box)
_ST_DEF = prod.STAMPS_RUN_CROP if prod.CROP else "asm_bench"
STAMPS_RUN = os.environ.get("QUAY_STAMPS_RUN", _ST_DEF)
if STAMPS_RUN != _ST_DEF:
    CP_SUFFIX += f"_st-{STAMPS_RUN}"; TS_SUFFIX += f"_st-{STAMPS_RUN}"
CP_SUFFIX += prod.SUFFIX; TS_SUFFIX += prod.SUFFIX
C_SINK = "#FF00FF"   # sinking-zone outline (user, 2026-11-16)
# histogram colours by scatterer type; DS-like cyan as assembly_quay_sarvey_class
C_TYPE = {"StaMPS": C["StaMPS"], "SARvey": C["SARvey"]}   # SARvey PS-like and DS-like combined (user, 2026-11-16)
MARK = ("o", "^")   # ascending, descending
LS = {"normal": "--", "laplace": ":", "t": "-"}
HLIM = 15.0         # mm, increment histogram range
SHOW_DIST = False   # Q-Q and histogram panels (layout needs a third row when True)
DLIM = 30.0         # mm, period displacement histogram range
PER = ("pre", "during", "post")
C_PER = {"pre": "#BDBDBD", "during": "#D95F02", "post": "#525252"}   # light grey / dark orange / dark grey (user, 2026-11-18)
rng = np.random.default_rng(0)
REGION = {}   # key -> (quay selection with contains_points, (x0, y0, x1, y1) box), filled by draw_port


def load(path, zone):
    T = pd.read_csv(path)
    dc = [c for c in T.columns if c.startswith("d_")]
    x, y = Transformer.from_crs("EPSG:4326", f"EPSG:326{zone}", always_xy=True).transform(
        T.lon.to_numpy(), T.lat.to_numpy())
    Y = T[dc].to_numpy(float)
    return x, y, Y - Y[:, :1], pd.to_datetime([c[2:] for c in dc], format="%Y%m%d")


def deramp(x, y, Y):
    """Remove a plane per date fitted over all points, then the scene mean; shifted to the first date
    (as the SARvey session's cmp_aps_t132.py, 2026-11-27)."""
    A = np.c_[np.ones_like(x), (x - x.mean()) / 1e3, (y - y.mean()) / 1e3]
    out = np.empty_like(Y)
    for j in range(Y.shape[1]):
        ok = np.isfinite(Y[:, j])
        c = np.linalg.lstsq(A[ok], Y[ok, j], rcond=None)[0]
        out[:, j] = Y[:, j] - A @ c
    out -= np.nanmean(out, axis=0)
    return out - out[:, :1]


def background(P, box):
    x0, y0, x1, y1 = box
    imgs = []
    for d in P["scenes"]:
        with rasterio.open(P["s2dir"] / f"{d}_TCI.tif") as src:
            imgs.append(src.read(window=from_bounds(x0, y0, x1, y1, src.transform)).astype(float) / 255.0)
    return np.moveaxis(np.mean(imgs, axis=0), 0, -1)


def fits(v):
    """ML fits of normal, Laplace and Student-t; returns {name: (dist, params, aic)}."""
    out = {}
    for name, dist in (("normal", stats.norm), ("laplace", stats.laplace), ("t", stats.t)):
        p = dist.fit(v)
        ll = np.sum(dist.logpdf(v, *p))
        out[name] = (dist, p, 2 * len(p) - 2 * ll)
    return out


def original_box(P, sx, sy):
    """Map box of the original Figure 16 / 18 (turbine sites plus the N_PTS closest points per processor
    and track, PAD margin, square)."""
    xy = [np.c_[sx, sy]]
    for trk, _ in P["tracks"]:
        for f in (RAW_OUTPUTS / "sarvey" / f"{trk}_asm_pub25_sb" / "ps_timeseries.csv",
                  RAW_OUTPUTS / "stamps" / f"{P['stamps']}_{trk}_asm_bench" / "export_vd" / "ps_timeseries.csv"):
            x, y, _, _ = load(f, P["zone"])
            k = np.argsort(np.min(np.hypot(x[:, None] - sx[None], y[:, None] - sy[None]), axis=1))[:N_PTS]
            xy.append(np.c_[x[k], y[k]])
    xy = np.vstack(xy)
    cx, cy = (xy[:, 0].min() + xy[:, 0].max()) / 2, (xy[:, 1].min() + xy[:, 1].max()) / 2
    half = max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1])) / 2 + PAD
    return cx - half, cy - half, cx + half, cy + half


def draw_port(fig, gs, row0, key, P, L):
    """One port in rows row0, row0 + 1 of gs (columns: map, gap, time series, distribution);
    L = six panel letters, row by row. Returns per_sets and camps for change_by_period."""
    S = pd.read_csv(P["sites"])
    qname, pick = QUAY[key]
    Sq = S[pick(S) & ~S.name.isin(qz.DROP[key])]   # same boxes as Fig. 15 (user, 2026-11-13: F dropped)
    sx, sy = Sq.e.to_numpy(), Sq.nn.to_numpy()
    camps = [(pd.Timestamp(c.start), pd.Timestamp(c.end), c.label.split(" (")[0].replace(" turbine integration", ""))
             for c in site_specs.SITES[SITE_KEY[key]].campaigns]

    aoi, outlines, (ax_, ay_), (bx0, by0, bx1, by1) = build_region(
        key, P["zone"], sx, sy, P["box"], qz.TURB_M, original_box(P, sx, sy) if key == "ferrol" else None)
    REGION[key] = (aoi, (bx0, by0, bx1, by1))   # quay selection, reused by the backscatter row of Fig. 13
    # map left; ascending and descending time series stacked on the right, full width; no
    # distribution or Q-Q panels for now (user, 2026-11-16; SHOW_DIST brings them back)
    # one map per track, left of its time series (user, 2026-11-16)
    ax_ms = [fig.add_subplot(gs[row0, 0]), fig.add_subplot(gs[row0 + 1, 0])]
    per_sets = {}
    sel_xy = [np.c_[np.clip(ax_, bx0, bx1), np.clip(ay_, by0, by1)]]
    ts_axes = []
    for c, (trk, direction) in enumerate(P["tracks"]):
        ax_t = fig.add_subplot(gs[row0 + c, 2])
        ts_axes.append(ax_t)
        # one shade for all campaigns, labelled "Operation" (user, 2026-11-13)
        # a single span from the first start to the last end (PLN: EFGL then EolMed, contiguous)
        a0, b1 = min(c[0] for c in camps), max(c[1] for c in camps)
        ax_t.axvspan(a0, b1, color="0.88", lw=0, zorder=0)
        ax_t.text(a0 + (b1 - a0) / 2, 27, "Operation", ha="center", va="top", fontsize=6.5, color="0.25", zorder=3)
        notes = []
        for proc, f in (("SARvey", RAW_OUTPUTS / "sarvey" / f"{trk}_{prod.stack_of(trk)}_pub25_{SARVEY_RUN}" / "ps_timeseries.csv"),
                        ("StaMPS", RAW_OUTPUTS / "stamps" / f"{P['stamps']}_{trk}_{STAMPS_RUN.replace('asm', prod.stack_of(trk), 1)}" / STAMPS_EXPORT
                                    / "ps_timeseries.csv")):   # stack_of: asm | asmx (WES_FERROL_STACK)
            x, y, Y, dates = load(f, P["zone"])
            if proc == "SARvey" and SARVEY_DERAMP:
                Y = deramp(x, y, Y)
            d = np.min(np.hypot(x[:, None] - sx[None], y[:, None] - sy[None]), axis=1)
            # all points inside the AOI and the magnified view (user, 2026-11-16; replaces N_PTS closest)
            inb = (x >= bx0) & (x <= bx1) & (y >= by0) & (y <= by1)
            sel = inb & aoi.contains_points(np.c_[x, y])
            if DROP_WATER:
                w = on_water(key, x, y, P["zone"]) & sel
                print(f"   {P['name']} {trk} {proc}: {w.sum()} of {sel.sum()} selected points on water, dropped")
                sel &= ~w
            k = np.nonzero(sel)[0]
            if proc == "SARvey":
                # SARvey type per exported point (assembly_sarvey_point_class.py, row order = csv)
                cls = np.full(len(k), "PS")   # PS-like and DS-like combined (user, 2026-11-16); types in point_class.csv
            else:
                cls = np.full(len(k), "PS")
            sel_xy.append(np.c_[x[k], y[k]])
            per_sets.setdefault(trk, []).append((Y[k], dates, cls))
            if os.environ.get("QUAY_DUMP_SETS"):   # point sets for 6_utils/sd_shift_test.py
                _dd = Path(os.environ["QUAY_DUMP_SETS"])
                _dd.mkdir(parents=True, exist_ok=True)
                np.savez(_dd / f"{key}_{trk}_{proc}.npz", Yq=Y[k], xq=x[k], yq=y[k],
                         dates=np.array([str(t_.date()) for t_ in dates]),
                         camps=np.array([[str(c_[0].date()), str(c_[1].date()), c_[2]] for c_ in camps]))
            for ct in np.unique(cls):
                m = cls == ct
                col = C_TYPE[proc]
                ax_ms[c].scatter(x[k][m], y[k][m], s=6, c=col, marker=MARK[c], lw=0.2, ec="w",
                                 zorder=4 if proc == "StaMPS" else 3)
            # all points, no connecting lines (user, 2026-11-13/16); stacked layout gives the width
            # dodge for visibility (user, 2026-11-16): StaMPS drawn 1.5 days left, SARvey 1.5 days right of
            # each acquisition date; StaMPS on top and more opaque (far fewer points)
            if TS_STYLE == "lines":
                # alternative (user, 2026-11-26): each point's series as a connected line, no dodge
                ax_t.plot(dates, Y[k].T, ls="-", lw=0.5 if proc == "StaMPS" else 0.35, c=C_TYPE[proc],
                          alpha=0.6 if proc == "StaMPS" else 0.2, zorder=2 if proc == "StaMPS" else 1, rasterized=True)
            else:
                sh = pd.Timedelta(days=-1.5 if proc == "StaMPS" else 1.5)
                ax_t.plot(dates + sh, Y[k].T, ls="", marker=".", ms=3.0, mew=0, c=C_TYPE[proc],
                          alpha=0.7 if proc == "StaMPS" else 0.3, zorder=2 if proc == "StaMPS" else 1, rasterized=True)
            inc = np.diff(Y[k], axis=1).ravel()
            inc = inc[np.isfinite(inc)]
            sw = stats.shapiro(inc).pvalue
            kurt = stats.kurtosis(inc)
            print(f"{P['name']} {trk} {proc}: {len(k)} pts, distance {d[k].min():.0f}-{d[k].max():.0f} m; "
                  f"increments n {len(inc)}, mean {inc.mean():+.2f}, sd {inc.std():.2f} mm, excess kurtosis {kurt:.2f}, "
                  f"Shapiro p {sw:.1e}")
        if not COMPACT:   # paper figure: pass direction as the map's y label instead (user, 2026-12-02)
            ax_t.set_title(f"({L[3 * c + 1]}) {P['name']}, {direction}", fontsize=8.5, pad=3)   # no track number, larger (user, 2026-11-25)   # full pass direction (user, 2026-11-18)
        ax_t.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
        ax_t.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax_t.set_xlim(dates[0], dates[-1])
        ax_t.axhline(0, c="k", lw=0.4)
        ax_t.set_ylim(-30, 30)                       # fixed for all panels (user, 2026-11-11)
        ax_t.tick_params(labelsize=6); ax_t.minorticks_on(); ax_t.grid(alpha=0.2, lw=0.4)
        ax_t.xaxis.set_minor_locator(mdates.MonthLocator())   # minor ticks on month starts, aligned with the major ones (user, 2026-12-02)
        ax_t.set_ylabel("LOS displacement (mm)", fontsize=7)
        # distribution of all displacement values (first-date shift only), right of the time series,
        # sharing its y axis, with the ML fit that has the lowest AIC among normal, Laplace and
        # Student-t (user, 2026-11-16)
        ax_h = fig.add_subplot(gs[row0 + c, 3], sharey=ax_t)
        ax_t._dist_ax = ax_h
        yy = np.linspace(-30, 30, 601)
        best = []
        for (Yk, _, _), proc in zip(per_sets[trk], ("SARvey", "StaMPS")):
            v = Yk[:, 1:].ravel(); v = v[np.isfinite(v)]
            # off-scale values are left out of the bins instead of piled into the edge bin (user, 2026-12-04)
            ax_h.hist(v, bins=np.arange(-30, 30.5, 1.0), density=True, orientation="horizontal",
                      histtype="stepfilled", color=C_TYPE[proc], alpha=0.25, lw=0)
            F = fits(v)
            name = "t"                                   # Student-t for every set (user, 2026-11-18); AIC still printed
            dist, prm, _ = F[name]
            # fitted curve no longer drawn (Wenjun meeting, 2026-11-27); fit still printed
            best.append(name)
            print(f"{P['name']} {trk} {proc}: AIC " + ", ".join(f"{n} {F[n][2]:.0f}" for n in F) +
                  f" -> {name} {np.round(prm, 2)}")
        ax_h.axhline(0, c="k", lw=0.4)
        ax_h.tick_params(labelsize=6, labelleft=False); ax_h.minorticks_on()
        ax_h.set_xlabel("Density", fontsize=6.5)
        if COMPACT and c == 0:   # top row of a port: no x tick labels or x label (user, 2026-12-02)
            ax_t.tick_params(labelbottom=False); ax_h.tick_params(labelbottom=False); ax_h.set_xlabel("")
        if not COMPACT:
            ax_h.set_title(f"({L[3 * c + 2]}) Distribution",   # fit named in the caption (user, 2026-11-18)
                           fontsize=7, pad=3)
    if SHOW_DIST:
        # normal Q-Q of the displacement values, left of the histograms (user, 2026-11-16);
        # each set centred on its mean and scaled by its sd
        ax_q = fig.add_subplot(gs[row0 + 1, 0])
        for c, (trk, direction) in enumerate(P["tracks"]):
            for (Yk, dates, cls), proc in zip(per_sets[trk], ("SARvey", "StaMPS")):
                v = Yk[:, 1:].ravel(); v = v[np.isfinite(v)]
                (o, rr), _ = stats.probplot(v, dist="norm")
                ax_q.plot(o, (rr - v.mean()) / v.std(), ls="", marker=MARK[c], ms=1.6, c=C_TYPE[proc], alpha=0.5,
                          rasterized=True)
        ax_q.plot([-8, 8], [-8, 8], c="k", lw=0.6)
        ax_q.set_xlim(-5, 5); ax_q.set_ylim(-8, 8)
        ax_q.tick_params(labelsize=6); ax_q.minorticks_on()
        ax_q.set_xlabel("Normal quantile", fontsize=6)
        ax_q.set_ylabel("(Displacement - mean) / sd", fontsize=6.5)
        ax_q.set_title("(d) Normal Q-Q, displacement", fontsize=7, pad=3)
        for c, (trk, direction) in enumerate(P["tracks"]):
            ax_d = fig.add_subplot(gs[row0 + 1, 1 + c])   # under its time series (user, 2026-11-16)
            # per_sets order is SARvey then StaMPS, as loaded above
            # SARvey PS-like and DS-like combined (user, 2026-11-16)
            notes = []
            for (Yk, dates, cls), proc in zip(per_sets[trk], ("SARvey", "StaMPS")):
                for ct in ("PS",):
                    m = cls == ct
                    lab = proc
                    notes.append(f"{lab}: {m.sum()}")
                    if not m.any():
                        continue
                    v = Yk[m][:, 1:].ravel()              # displacement values (first-date shift only)
                    v = v[np.isfinite(v)]
                    ax_d.hist(np.clip(v, -DLIM, DLIM), bins=np.linspace(-DLIM, DLIM, 61), density=True,
                              histtype="step", lw=1.1, color=C_TYPE[lab])
                    print(f"{P['name']} {trk} {lab}: {m.sum()} pts, displacement n {len(v)}, mean {v.mean():+.2f}, "
                          f"sd {v.std():.2f} mm, skew {stats.skew(v):+.2f}, excess kurtosis {stats.kurtosis(v):.2f}")
            # no text in the histogram panels (user, 2026-11-16)
            ax_d.set_ylim(0, ax_d.get_ylim()[1] * 1.05)
            ax_d.set_xlim(-DLIM, DLIM); ax_d.tick_params(labelsize=6); ax_d.minorticks_on()
            ax_d.set_xlabel("LOS displacement (mm)", fontsize=6)
            ax_d.set_ylabel("Density" if c == 0 else "", fontsize=7)
            ax_d.set_title(f"({'ef'[c]}) {trk}: displacement", fontsize=7, pad=3)

    xy = np.vstack(sel_xy)
    cx, cy = (xy[:, 0].min() + xy[:, 0].max()) / 2, (xy[:, 1].min() + xy[:, 1].max()) / 2
    half = max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1])) / 2 + PAD
    box = (cx - half, cy - half, cx + half, cy + half)
    if key == "ferrol":
        box = (bx0, by0, bx1, by1)
        half = (bx1 - bx0) / 2
    img = background(P, box)
    Wf, Hf = fig.get_size_inches()
    bar = 50 if half < 150 else 100
    for c, ((trk, direction), ax_m) in enumerate(zip(P["tracks"], ax_ms)):
        ax_m.imshow(img, extent=(box[0], box[2], box[1], box[3]), interpolation="nearest")
        for o in outlines:
            ax_m.add_patch(plt.Polygon(o, closed=True, fill=False, ec=C_AOI, lw=0.9, ls="--", zorder=2.5))
        for e, n in zip(sx, sy):
            ax_m.add_patch(plt.Rectangle((e - qz.TURB_M / 2, n - qz.TURB_M / 2), qz.TURB_M, qz.TURB_M,
                                         fill=False, ec=qz.C_TURB, lw=1.0, zorder=0.5))
        ax_m.set_xlim(box[0], box[2]); ax_m.set_ylim(box[1], box[3]); ax_m.set_aspect("equal")
        # square map exactly as tall as its time-series panel, right-aligned in its column
        # square map, as tall as its time series where the column allows, right-aligned in its cell
        pt = ts_axes[c].get_position()
        cell = gs[row0 + c, 0].get_position(fig)
        side_w = min(pt.height * Hf / Wf, cell.width)
        side_h = side_w * Wf / Hf
        ax_m.set_position([cell.x1 - side_w, pt.y0 + (pt.height - side_h) / 2, side_w, side_h])
        ax_m.set_xticks([]); ax_m.set_yticks([])
        if COMPACT:   # pass direction where the map's y label would be; no direction legend (user, 2026-12-02)
            ax_m.set_ylabel(direction.capitalize(), fontsize=7.5, labelpad=5)   # further from the frame, larger (user, 2026-12-02)
        if not COMPACT:   # paper figure: no map titles, the port is in the header line (user, 2026-12-02)
            ax_m.set_title(f"({L[3 * c]}) {P['name']}, {direction}", fontsize=8.5, pad=3)   # pass direction in brackets (user, 2026-11-18)
        bx = box[2] - 0.08 * 2 * half - bar            # lower right: water at both ports, clear of points
        ax_m.plot([bx, bx + bar], [box[1] + 0.07 * 2 * half] * 2, c="w", lw=2, solid_capstyle="butt")
        ax_m.text(bx + bar / 2, box[1] + 0.1 * 2 * half, f"{bar} m", c="w", fontsize=6, ha="center")

    if COMPACT:
        # one header line per port: port name over the maps, column names over the time series and the
        # distribution; one shared legend for the figure (combined()); n under each map in the package
        # colours (user, 2026-12-02: "one title indicating pln and ferrol, time series displacement plot and
        # distribution, also use less legend")
        # both rows of a port on one time axis and one density axis, as the top row has no tick labels
        t0 = min(per_sets[t][0][1][0] for t, _ in P["tracks"]); t1 = max(per_sets[t][0][1][-1] for t, _ in P["tracks"])
        dmax = max(a._dist_ax.get_xlim()[1] for a in ts_axes)
        for a in ts_axes:
            a.set_xlim(t0, t1); a._dist_ax.set_xlim(0, dmax)
        pt0, ph0 = ts_axes[0].get_position(), ts_axes[0]._dist_ax.get_position()
        y = pt0.y1 + 0.008
        # port header one line higher; StaMPS / SARvey legend in the map column's title slot, on the line of the
        # column titles, for each port (user, 2026-12-02: "put legend on where the title should be for top figure")
        fig.text(ax_ms[0].get_position().x0, y + 0.028, f"({'ab'[L == 'ghijkl']}) {P['name']}", fontsize=8, ha="left",
                 va="bottom")   # not bold, (a) / (b) per port (user, 2026-12-02)
        pm0 = ax_ms[0].get_position()
        fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=4.5, mfc=C_TYPE[p], mec="w", mew=0.4, label=p)
                            for p in ("StaMPS", "SARvey")],
                   loc="lower center", bbox_to_anchor=((pm0.x0 + pm0.x1) / 2, y - 0.006), ncol=2, frameon=False,
                   fontsize=6.5, handletextpad=0.1, columnspacing=0.8, borderpad=0, borderaxespad=0)
        fig.text((pt0.x0 + pt0.x1) / 2, y, "LOS displacement time series", fontsize=7, ha="center", va="bottom")
        fig.text((ph0.x0 + ph0.x1) / 2, y, "Distribution", fontsize=7, ha="center", va="bottom")
        for c, ax_m in enumerate(ax_ms):
            pm = ax_m.get_position()
            nst, nsv = (len(per_sets[P["tracks"][c][0]][("SARvey", "StaMPS").index(p)][0]) for p in ("StaMPS", "SARvey"))
            xm, ym = pm.x0 + pm.width / 2, pm.y0 - 0.006
            fig.text(xm - 0.006, ym, f"n = {nst}", color=C_TYPE["StaMPS"], fontsize=6, ha="right", va="top")
            fig.text(xm + 0.006, ym, f"n = {nsv}", color=C_TYPE["SARvey"], fontsize=6, ha="left", va="top")
        return per_sets, camps
    # a separate legend under each map, for that map's track (user, 2026-11-16)
    for c, ((_, direction), ax_m) in enumerate(zip(P["tracks"], ax_ms)):
        h = [Line2D([], [], ls="", marker=MARK[c], ms=5, mfc=C_TYPE[proc], mec="w", mew=0.4,
                    label=f"{proc} (n = {len(per_sets[P['tracks'][c][0]][('SARvey', 'StaMPS').index(proc)][0])})")
             for proc in ("StaMPS", "SARvey")]   # asc. / desc.; n = points in the AOI (user, 2026-11-19)
        pm = ax_m.get_position()
        fig.legend(handles=h, loc="upper center", ncol=1 if COMPACT else 2, frameon=False,
                   fontsize=6 if COMPACT else 6.5, handletextpad=0.3, labelspacing=0.2,
                   columnspacing=1.0, bbox_to_anchor=(pm.x0 + pm.width / 2, pm.y0 - 0.005))
    return per_sets, camps


GS = dict(width_ratios=[1, 0.13, 2.0, 0.55], left=0.01, right=0.985, wspace=0.1)
# combined paper figure at 5.3 in wide (2026-12-02): wider spacer for the y label, two-line map titles, one-column
# map legends, so nothing overlaps at the smaller size
GS_COMPACT = dict(width_ratios=[1, 0.3, 2.0, 0.55], left=0.045, right=0.985, wspace=0.1)   # room for the map y label
COMPACT = False


def main():
    for key, P in qz.PORTS.items():
        fig = plt.figure(figsize=(7.09, 5.0))
        # map left; ascending and descending time series stacked on the right, full width; no
        # distribution or Q-Q panels for now (user, 2026-11-16; SHOW_DIST brings them back)
        gs = fig.add_gridspec(2, 4, bottom=0.09, top=0.955, hspace=0.32, **GS)
        per_sets, camps = draw_port(fig, gs, 0, key, P, "abcdef")
        for ext in ("png", "pdf"):
            fig.savefig(FIGURES / f"assembly_quay_ts_{key}.{ext}", dpi=600)
        plt.close(fig)
        print(FIGURES / f"assembly_quay_ts_{key}.png")
        change_by_period(key, P, per_sets, camps)
    combined()


def combined():
    """Paper figures (user, 2026-11-19): both ports in one figure each.
    assembly_quay_ts_combined: rows PLN T132, PLN T37, Ferrol T147, Ferrol T125 (a-l);
    assembly_quay_change_period_combined: rows StaMPS, SARvey; columns the four tracks."""
    # 7.09 x 9.6 in -> 5.3 x 7.2 in (2026-12-02, user: "text too small"): included at its natural width
    # (0.76\textwidth, height fits the page), so the text prints at ~6 pt like the other figures (was 4 pt)
    global COMPACT
    COMPACT = True
    fig = plt.figure(figsize=(5.3, 7.2))
    # rows: PLN asc, PLN desc, spacer for the Ferrol header line, Ferrol asc, Ferrol desc (2026-12-02: panel
    # titles replaced by one header line per port)
    # tighter within a port, since the top row has no x labels (user, 2026-12-02: "reduce spacing")
    gs = fig.add_gridspec(5, 4, bottom=0.055, top=0.94, hspace=0.12, height_ratios=[1, 1, 0.5, 1, 1],
                          **GS_COMPACT)
    sets = {}
    for (key, P), row0, L in zip(qz.PORTS.items(), (0, 3), ("abcdef", "ghijkl")):
        sets[key] = (P, *draw_port(fig, gs, row0, key, P, L))
    # legend moved to the title slot above each port's top map (draw_port, user 2026-12-02); no figure legend
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"assembly_quay_ts_combined{TS_SUFFIX}.{ext}", dpi=600)
    plt.close(fig)
    print(FIGURES / f"assembly_quay_ts_combined{TS_SUFFIX}.png")
    change_by_period_combined(sets)
    sd_monthly_combined(sets)
    sd_monthly_combined(sets, what="disp")
    sd_per_date_combined(sets)


def period_panel(ax, Yk, dates, a0, b1, label):
    """Histogram of the date-to-date change of one point set, split into pre / during / post
    operation (change assigned to the later date of each pair), with per-period mean and SD."""
    bins = np.linspace(-HLIM, HLIM, 49)
    dd = dates[1:]
    pm = {"pre": dd < a0, "during": (dd >= a0) & (dd <= b1), "post": dd > b1}
    D = np.diff(Yk, axis=1)
    txt = []
    for p in PER:
        v = D[:, np.asarray(pm[p])].ravel(); v = v[np.isfinite(v)]
        ax.hist(np.clip(v, -HLIM, HLIM), bins=bins, density=True, histtype="step", lw=1.2, color=C_PER[p])
        txt.append((p, f"mean {v.mean():+.2f}, SD {v.std():.2f}"))
        print(f"{label} change {p}: n {len(v)}, mean {v.mean():+.2f}, sd {v.std():.2f}, "
              f"excess kurtosis {stats.kurtosis(v):.2f}")
    # per-period mean and SD in the panel, replacing the values in the text (user, 2026-11-19)
    for i, (p, t) in enumerate(txt):
        ax.text(0.02, 0.96 - 0.085 * i, t, transform=ax.transAxes, va="top", ha="left", fontsize=5.5,
                color=C_PER[p])
    ax.text(0.98, 0.96, "mm", transform=ax.transAxes, va="top", ha="right", fontsize=5.5, color="0.3")
    ax.axvline(0, ymax=0.66, c="k", lw=0.4)      # stops below the mean / SD lines
    ax.set_xlim(-HLIM, HLIM); ax.tick_params(labelsize=6); ax.minorticks_on()
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)     # headroom so the mean / SD lines clear the peaks


def period_legend(fig):
    h = [Line2D([], [], c=C_PER[p], lw=1.3, label={"pre": "Before", "during": "During",
                                                     "post": "After"}[p]) for p in PER]
    fig.legend(handles=h, loc="outside lower center", ncol=3, frameon=False, fontsize=6.5)


def change_by_period(key, P, per_sets, camps):
    """Separate figure, no map (user, 2026-11-16): distribution of the date-to-date change of the same
    AOI points, split into pre / during / post operation. Rows = processor, columns = track.
    Output: assembly_quay_change_period_<key>.png/.pdf."""
    a0, b1 = min(c[0] for c in camps), max(c[1] for c in camps)
    fig, axs = plt.subplots(2, 2, figsize=(7.09, 4.2), layout="constrained", sharex=True)
    for c, (trk, direction) in enumerate(P["tracks"]):
        for (Yk, dates, _), proc in zip(per_sets[trk], ("SARvey", "StaMPS")):
            r = 0 if proc == "StaMPS" else 1
            ax = axs[r, c]
            period_panel(ax, Yk, dates, a0, b1, f"{P['name']} {trk} {proc}")
            ax.set_title(f"({'abcd'[2 * r + c]}) {proc}, {trk} ({direction})", fontsize=7, pad=3,   # full direction (user, 2026-11-18)
                         color=C_TYPE[proc])
            if r == 1:
                ax.set_xlabel("Displacement change (mm)", fontsize=6.5)
            if c == 0:
                ax.set_ylabel("Density", fontsize=6.5)
    period_legend(fig)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"assembly_quay_change_period_{key}.{ext}", dpi=600)
    plt.close(fig)
    print(FIGURES / f"assembly_quay_change_period_{key}.png")


def change_by_period_combined(sets):
    """Paper figure, laid out as assembly_vel_maps.combined (user, 2026-11-23; was rows StaMPS / SARvey
    over four track columns): (a) Port-la-Nouvelle and (b) Ferrol side by side; in each half rows
    StaMPS / SARvey (row label in the package colour, not bold), columns ascending / descending; each
    port's own operation window. Output: assembly_quay_change_period_combined."""
    fig = plt.figure(figsize=(7.09, 3.9), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 0.07])
    halves = top.subfigures(1, 2, wspace=0.04)
    for half, tag, (key, (P, per_sets, camps)) in zip(halves, ("(a)", "(b)"), sets.items()):
        half.suptitle(f"{tag} {P['name']}", fontsize=9)
        axs = half.subplots(2, 2, sharex=True)
        a0, b1 = min(cc[0] for cc in camps), max(cc[1] for cc in camps)
        for c, (trk, direction) in enumerate(P["tracks"]):
            for (Yk, dates, _), proc in zip(per_sets[trk], ("SARvey", "StaMPS")):
                r = 0 if proc == "StaMPS" else 1
                ax = axs[r, c]
                period_panel(ax, Yk, dates, a0, b1, f"{P['name']} {trk} {proc}")
                ax.set_title(direction.capitalize(), fontsize=8, pad=3)   # direction only, larger (user, 2026-11-25)
                if r == 1:
                    ax.set_xlabel("Displacement change (mm)", fontsize=6.5)
                if c == 0:
                    ax.set_ylabel("Density", fontsize=6.5, labelpad=1)
                    ax.annotate(proc, xy=(0, 0.5), xycoords=ax.yaxis.label, xytext=(-7, 0),   # left of "Density"
                                textcoords="offset points", rotation=90, ha="right", va="center",
                                fontsize=7, color=C_TYPE[proc])
    h = [Line2D([], [], c=C_PER[p], lw=1.3, label={"pre": "Before", "during": "During", "post": "After"}[p])
         for p in PER]
    bottom.legend(handles=h, loc="center", ncol=3, frameon=False, fontsize=6.5)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"assembly_quay_change_period_combined{CP_SUFFIX}.{ext}", dpi=600)
    plt.close(fig)
    print(FIGURES / f"assembly_quay_change_period_combined{CP_SUFFIX}.png")


def sd_monthly_combined(sets, what="change"):
    """Draft replacement for the period histograms (Wenjun meeting, 2026-11-27): SD of the date-to-date
    change in a sliding 30-day window, pooled over the points of each set; change assigned to its later date.
    (a) Port-la-Nouvelle, (b) Ferrol; colour = package, line style = pass direction.
    what="disp": SD of the displacement values themselves (shifted to the first date), first date excluded
    (user, 2026-11-27). Output: assembly_quay_sd_month_combined / assembly_quay_sd_disp_combined."""
    LS = {0: "-", 1: "--"}            # ascending, descending (order of P["tracks"])
    NMIN = 20                          # months with fewer pooled changes are not drawn
    fig, axs = plt.subplots(1, 2, figsize=(7.09, 2.7), layout="constrained", sharey=True)
    for ax, tag, (key, (P, per_sets, camps)) in zip(axs, "ab", sets.items()):
        a0, b1 = min(cc[0] for cc in camps), max(cc[1] for cc in camps)
        ax.axvspan(a0, b1, color="0.88", lw=0, zorder=0)
        t0, t1 = None, None
        for c, (trk, direction) in enumerate(P["tracks"]):
            for (Yk, dates, _), proc in zip(per_sets[trk], ("SARvey", "StaMPS")):
                dd = pd.DatetimeIndex(dates[1:])
                D = np.diff(Yk, axis=1) if what == "change" else Yk[:, 1:]
                # sliding 30-day window centred on each date, every 3 days (user, 2026-11-27; was calendar months)
                xs, ys = [], []
                for tc in pd.date_range(dd[0], dd[-1], freq="3D"):
                    k = np.asarray((dd >= tc - pd.Timedelta(days=15)) & (dd < tc + pd.Timedelta(days=15)))
                    v = D[:, k].ravel(); v = v[np.isfinite(v)]
                    if len(v) >= NMIN:
                        xs.append(tc); ys.append(v.std())
                ax.plot(xs, ys, c=C_TYPE[proc], ls=LS[c], lw=1.0)
                t0 = dd[0] if t0 is None else min(t0, dd[0]); t1 = dd[-1] if t1 is None else max(t1, dd[-1])
                print(f"{P['name']} {trk} {proc}: {what} 30-day SD {np.min(ys):.2f}-{np.max(ys):.2f} mm")
        ax.set_xlim(t0 - pd.Timedelta(days=10), t1 + pd.Timedelta(days=10))
        ax.set_title(f"({tag}) {P['name']}", fontsize=8.5, pad=3)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(labelsize=6); ax.minorticks_on(); ax.grid(alpha=0.2, lw=0.4)
        ax.set_ylim(bottom=0)
    axs[0].set_ylabel("SD of change between\nconsecutive dates (mm)" if what == "change"
                      else "SD of displacement (mm)", fontsize=7)
    h = [Line2D([], [], c=C_TYPE["StaMPS"], lw=1.2, label="StaMPS"),
         Line2D([], [], c=C_TYPE["SARvey"], lw=1.2, label="SARvey"),
         Line2D([], [], c="0.3", ls="-", lw=1.0, label="Ascending"),
         Line2D([], [], c="0.3", ls="--", lw=1.0, label="Descending"),
         plt.Rectangle((0, 0), 1, 1, fc="0.88", lw=0, label="Turbine integration")]
    fig.legend(handles=h, loc="outside lower center", ncol=5, frameon=False, fontsize=6.5)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{'assembly_quay_sd_month_combined' if what == 'change' else 'assembly_quay_sd_disp_combined'}{CP_SUFFIX}.{ext}", dpi=600)
    plt.close(fig)
    print(FIGURES / f"{'assembly_quay_sd_month_combined' if what == 'change' else 'assembly_quay_sd_disp_combined'}{CP_SUFFIX}.png")


# Fig. 13 reference (user, 2026-12-02: "it's better to draw deviation from straight line not the median of the whole data"):
# "line" (default) = each point's deviation from its own least-squares straight line; "median" = the version pushed as
# eb43a22 (values as exported, outliers against the date median), written with the suffix _median
SD_REF = os.environ.get("QUAY_SD_REF", "line")
SD_SUFFIX = "" if SD_REF == "line" else "_median"
SD_YMAX_LINE, OUT_YMAX_LINE = 10.0, 25.0   # user, 2026-12-02: "just use the xtick 10mm and 25 %"
# stacked backscatter/SD version (QUAY_SD_AMP=row, no bottom row). User, 2026-12-08: "don't start or end tick in the
# edge": limits padded so the first and last major ticks sit inside the panel (SD 0.9-4.8 mm, backscatter -1.8..21.8 dB)
# both span 6.5 major-tick steps (1 mm, 5 dB) so a step has the same length in both panels: half a step beyond the
# outer ticks, one step on the junction side (user, 2026-12-08: "give some more space"); the top leaves room for the
# "Operation" label above the 21.8 dB PLN peak
# then (user, 2026-12-08) "try to compress ticks inside so that there will be more space in between and no need for
# line in between now", then "try to reduce spacing a bit" and "reduce further": 1 empty step on the junction side,
# 6.5 steps per panel
SD_YLIM_STACKED, SD_TICKS_STACKED = (0.5, 7.0), (1, 6)
AMP_YLIM_STACKED, AMP_TICKS_STACKED = (-5.0, 27.5), (0, 25)
# Fig. 13 bottom row (user, 2026-12-08: "not sure about this method about outlier", chose "Percentile band"):
# QUAY_SD_OUT "share" (default, the paper version so far) = share of points beyond OUT_K robust SD of the date median;
# "band" = 5-95 % band and 1/99 % lines of the deviations from the date median, written with the suffix _band
# "none" (default since user, 2026-12-08: "figure 13, bottom figure is not necessasary") = no bottom row, plain file
# name; "share" now writes the suffix _share
SD_OUT = os.environ.get("QUAY_SD_OUT", "none")
assert SD_OUT in ("none", "share", "band"), SD_OUT
HAS_OUT = SD_OUT != "none"
BAND_YLIM = float(os.environ.get("QUAY_SD_BAND_YLIM", "14"))   # Ferrol 1/99 % reach -11..13 mm
# backscatter row on top of Fig. 13 (Wenjun meeting, 2026-12-04: "add another time-series plot of amplitude backscatter
# in a quay to identify when the operation was within figure 13"). QUAY_SD_AMP: "twin" (default; user, 2026-12-04:
# "put them in same figure. double axis") = backscatter on a right-hand axis of the SD panel, file _amp; "row" = its own
# top row (pushed as Overleaf 13099ac), file _amprow; "0" = the two-row version under its old name (Overleaf c200c47)
# default "row" since 2026-12-08 (user: backscatter on top, SD below, sharing the axis; with QUAY_SD_OUT none the
# two panels touch): paper Fig. 13 = assembly_quay_sd_date_amprow_combined
SD_AMP_MODE = os.environ.get("QUAY_SD_AMP", "row")
assert SD_AMP_MODE in ("twin", "row", "0"), SD_AMP_MODE
SD_AMP, SD_TWIN = SD_AMP_MODE != "0", SD_AMP_MODE == "twin"
C_AMP = ("#1a1a1a", "#8c8c8c")   # backscatter, ascending / descending
AMP_YLIM = (-5.0, 25.0)          # dB, both ports; the top leaves room for the "Operation" label
AMP_REF_EXCL_M = float(os.environ.get("QUAY_AMP_REF_EXCL_M", "250"))   # m, reference pixels kept this far from the quay


def quay_backscatter(key, P, trk):
    """Backscatter of the quay on each date of the SLC stack the SARvey product of this track was run on (input_path
    of its config, products.sarvey_asm_config), so the dates follow the product when it is rerun or extended.
    Per date: 10 log10 of the mean SLC power |slc|^2 over the pixels inside the quay selection of Figs. 12 and 13
    (REGION, filled by draw_port; pixels on the Sentinel-2 sea mask left out, as the points are), minus that date's
    reference, a fixed reference area that excludes the quay (user, 2026-12-04: "use a fixed reference area that
    excludes the quay"): the crop pixels more than AMP_REF_EXCL_M from every pixel of the quay selection (land and sea
    part, so layover of tall objects, up to ~250 m toward the sensor, stays out) whose temporal median is at or above the
    median of those pixels; per date the median dB over that fixed set. Was the brighter half of the whole crop, quay
    included (the rule of Fig. 8, site_s2_amp_assembly.crop_stats). The reference removes the uncalibrated per-date gain
    of the SLCs (S1A/S1C step, memory slc-amp-cube-has-an-s1a-s1c-step). Mean power, not mean dB, so that the few strong
    reflectors that steel structures, cranes and vessels add carry the value. Pixels at their geocoded ground position,
    no layover shift, no speckle filter. Returns dates, dB, number of pixels."""
    import json
    from backscatter import area_backscatter   # 6_utils
    aoi, (bx0, by0, bx1, by1) = REGION[key]
    w = json.loads(prod.sarvey_asm_config(key, trk).read_text())["general"]["input_path"]
    dates, bs, npx, info = area_backscatter(
        w, P["zone"],
        lambda x, y: (x >= bx0) & (x <= bx1) & (y >= by0) & (y <= by1) & aoi.contains_points(np.c_[x, y]),
        lambda x, y: on_water(key, x, y, P["zone"]), AMP_REF_EXCL_M)
    ref, old = info["ref"], info["ref_whole_crop"]
    print(f"   {trk} reference: {info['n_ref']} px beyond {AMP_REF_EXCL_M:g} m of the quay area; range "
          f"{ref.min() - np.median(ref):+.1f}..{ref.max() - np.median(ref):+.1f} dB about its median; minus the "
          f"whole-crop rule {np.median(ref - old):+.2f} dB (median), {np.ptp(ref - old):.2f} dB peak to peak")
    return dates, bs, npx


def sd_per_date_combined(sets):
    """Fig. 13 (user, 2026-12-02): spread of the quay points on each acquisition date and the points that stand out
    from the rest on that date. "plot time series std or any measure indicating deviation of the value in each time
    stamp (it would be better if i can check if there is any outliers)"; then "comparing mean doesn't really give us
    anything since it's affected by atmosphere, just comparing std and outliers from median", "try to put many datas
    in one plot", "i dont want 8 plot box": so no per-date mean or median is drawn, only quantities that a delay
    common to all points leaves unchanged, and all series of a port share one panel. SARvey only (user, 2026-12-02:
    "let's just use sarvey for this then"): StaMPS has 9-23 points per track, so its per-date SD is uncertain by
    15-25 % and one point is 4-11 % of the outlier share; SARvey has 151-187. Tracks not pooled: the dates, the LOS
    geometry and the scatterers differ between ascending and descending.
    SD_REF "line" (default, user 2026-12-02: "it's better to draw deviation from straight line not the median of the
    whole data"): each point's least-squares straight line over the whole record is removed from its processor-output
    series first (labelled transform), so the spread of steadily diverging points (e.g. the subsiding PLN SE corner)
    no longer grows with time and the first-date reference drops out. Top row: SD over the points of these residuals
    on each date ("Detrended SD"). Bottom row: share of the points whose residual departs from that date's median of
    the residuals by more than OUT_K robust SD (1.4826 x MAD over the points of that date); a shift common to all
    points on a date (atmosphere) changes neither row.
    SD_REF "median" (QUAY_SD_REF=median, file suffix _median): the version pushed as Overleaf eb43a22, values as
    Fig. 12 (each series minus its first-date value, first date not drawn), no trend removed.
    Marker and line style = pass direction (markers as Fig. 12). Columns Port-la-Nouvelle / Ferrol.
    SD_AMP (default; QUAY_SD_AMP=0 drops it): the backscatter of the quay on each date (quay_backscatter), so that the
    operations can be dated from the radar itself; on a right-hand axis of the SD panel (twin, default, written as
    assembly_quay_sd_date_amp_combined) or as its own first row (row, assembly_quay_sd_date_amprow_combined).
    Output: assembly_quay_sd_date_combined (without SD_AMP)."""
    OUT_K = 3.0
    LSD = ("-", "--")                  # ascending, descending (order of P["tracks"])
    C_DIR = (C_TYPE["SARvey"], "#8FB3FF")   # SARvey blue, lighter for descending
    # same y scale for both ports (user, 2026-12-02: "use the same scale")
    # taller than the first version (user, 2026-12-02: "give more vertical space")
    row = SD_AMP and not SD_TWIN
    nr = int(row) + 1 + int(HAS_OUT)
    fig_h = {1: 2.6, 2: 4.4, 3: 6.3}[nr]
    if row and not HAS_OUT:
        # plot block of each port (both panels together) square (user, 2026-12-08: "ideally square", "i meant each
        # figure should be square"): column width from the margins below (left 0.065, right 0.87, wspace 0.12),
        # height = that width + 0.25 in top + 0.25 in bottom
        fig_h = 7.09 * (0.87 - 0.065) / (2 + 0.12) + 0.25 + 0.25
    # margins fixed in inches (as the two-row version: 0.24 in above, 0.48 in below for the legend and dates)
    fig, axs = plt.subplots(nr, 2, figsize=(7.09, fig_h), sharex="col", sharey="row", squeeze=False,
                            gridspec_kw=dict(left=0.065, right=0.945 if SD_TWIN else (0.87 if row and not HAS_OUT else 0.99), top=1 - (0.25 if row else 0.24) / fig_h,
                                             bottom=((0.25 if row and not HAS_OUT else 0.5) if row else 0.48) / fig_h,   # stacked: legend inside, only dates below
                                             wspace=0.2 if SD_TWIN else 0.12,
                                             hspace=0.0 if row and not HAS_OUT else 0.08,
                                             ))   # equal panel heights (user, 2026-12-08: "use same length for each value")
    # backscatter on top, SD below, touching with one shared x axis (user, 2026-12-08: "put top figure as back
    # scatter and bottom as spatial std but try to make it share axis and plot area")
    stacked = row and not HAS_OUT
    i_sd = int(row)   # row index of the SD panel
    for col, (key, (P, per_sets, camps)) in enumerate(sets.items()):
        a0, b1 = min(cc[0] for cc in camps), max(cc[1] for cc in camps)
        t_all = [per_sets[tk][0][1] for tk, _ in P["tracks"]]
        span = (min(t[0] for t in t_all) - pd.Timedelta(days=4), max(t[-1] for t in t_all) + pd.Timedelta(days=4))
        a_sd, a_out = axs[i_sd, col], (axs[-1, col] if HAS_OUT else None)
        ax_b = None
        if SD_TWIN:   # backscatter axis under the SD axis, which is drawn on top with a transparent background
            ax_b = a_sd.twinx()
            a_sd.set_zorder(ax_b.get_zorder() + 1); a_sd.patch.set_visible(False)
        elif SD_AMP:
            ax_b = axs[0, col]
        for ax in axs[:, col]:
            (ax_b if SD_TWIN and ax is a_sd else ax).axvspan(a0, b1, color="0.9", lw=0, zorder=0)
        for ti, (trk, direction) in enumerate(P["tracks"]):
            if SD_AMP:
                da, bs, npx = quay_backscatter(key, P, trk)
                ax_b.plot(da, bs, c=C_AMP[ti], ls=LSD[ti], lw=0.7 if SD_TWIN else 0.8,
                          marker="" if SD_TWIN else MARK[ti], ms=2.0, mec="none", zorder=3 - ti)
                ia = np.asarray((da >= a0) & (da <= b1))
                print(f"{P['name']} {trk} backscatter: {npx} px, {len(da)} dates {da[0]:%Y-%m-%d}..{da[-1]:%Y-%m-%d}; "
                      f"median before/during/after {np.median(bs[np.asarray(da < a0)]):.1f}/{np.median(bs[ia]):.1f}/"
                      + (f"{np.median(bs[np.asarray(da > b1)]):.1f}" if (da > b1).any() else "-")
                      + f" dB, range {bs.min():.1f}..{bs.max():.1f}; "
                      + "; ".join(f"{t:%Y-%m-%d} {v:+.1f}" for t, v in zip(da, bs)))
            for (Yk, dates, _), proc in zip(per_sets[trk][:1], ("SARvey",)):   # per_sets[trk][0] is SARvey
                # per-date spread over the points: 6_utils/spatial_sd.py (line = residual of each point from
                # its own least-squares line; outliers measured from the date median)
                from spatial_sd import spatial_sd
                dd, V, sd, dev, rsd, frac = spatial_sd(Yk, dates, SD_REF, OUT_K)
                st = dict(c=C_DIR[ti], ls=LSD[ti], lw=0.8, marker=MARK[ti], ms=2.0, mec="none", zorder=3 - ti)
                a_sd.plot(dd, sd, **st)
                if SD_OUT == "band":
                    # spread of the deviations from the date median: 5-95 % shaded, 1 and 99 % as thin lines; no
                    # threshold, so a general rise in scatter shows (the per-date robust-SD cut-off of "share" grows
                    # with it)
                    q1, q5, q95, q99 = np.nanpercentile(dev, [1, 5, 95, 99], axis=0)
                    a_out.fill_between(dd, q5, q95, color=C_DIR[ti], alpha=0.35 if ti == 0 else 0.3, lw=0,
                                       zorder=2 - ti)
                    for q in (q1, q99):
                        a_out.plot(dd, q, c=C_DIR[ti], ls=LSD[ti], lw=0.6, zorder=3 - ti)
                    w = q95 - q5
                    ib = np.asarray((dd >= a0) & (dd <= b1))
                    print(f"{P['name']} {trk} band: 5-95 % width median before/during/after "
                          f"{np.median(w[np.asarray(dd < a0)]):.1f}/{np.median(w[ib]):.1f}/"
                          f"{np.median(w[np.asarray(dd > b1)]):.1f} mm; 1/99 % range {q1.min():.1f}..{q99.max():.1f} mm")
                elif HAS_OUT:
                    a_out.plot(dd, frac, **st)
                inn = np.asarray((dd >= a0) & (dd <= b1))
                print(f"{P['name']} {trk} {proc}: n {len(V)}; SD median before/during/after "
                      f"{np.median(sd[np.asarray(dd < a0)]):.1f}/{np.median(sd[inn]):.1f}/"
                      f"{np.median(sd[np.asarray(dd > b1)]):.1f} mm, max {sd.max():.1f} on {dd[np.argmax(sd)]:%Y-%m-%d}; "
                      f"outlier share median {np.median(frac[~inn]):.1f} % outside, {np.median(frac[inn]):.1f} % during; "
                      "top " + ", ".join(f"{dd[j]:%Y-%m-%d} {frac[j]:.0f} %" for j in np.argsort(frac)[::-1][:4]))
        a_sd.set_ylim(bottom=0)
        if SD_OUT == "share":
            a_out.set_ylim(bottom=0)
        elif SD_OUT == "band":
            a_out.axhline(0, c="0.5", lw=0.5, zorder=1)
        for ax in axs[:, col]:
            ax.set_xlim(*span)
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            ax.tick_params(labelsize=6, length=2); ax.minorticks_on(); ax.grid(alpha=0.2, lw=0.4)
            ax.xaxis.set_minor_locator(mdates.MonthLocator())   # month starts, aligned with the major ticks
        if SD_TWIN:
            ax_b.set_ylim(*AMP_YLIM)
            ax_b.tick_params(labelsize=6, length=2, colors="0.3"); ax_b.yaxis.set_minor_locator(AutoMinorLocator())   # y only: minorticks_on() on the twin reset the shared x minor locator, so month ticks fell between months (user, 2026-12-07)
            if col == len(sets) - 1:
                ax_b.set_ylabel("Quay backscatter (dB)", fontsize=6, labelpad=2, color="0.3")
        # "(a) Port-la-Nouvelle", "(b) Ferrol", not bold (user, 2026-12-02)
        axs[0, col].set_title(f"({'ab'[col]}) {P['name']}", fontsize=7.5, pad=4)
        # shade labelled in the plot, not in the legend (user, 2026-12-02), styled as in Fig. 12
        axs[0, col].text(a0 + (b1 - a0) / 2, 0.96, "Operation", transform=axs[0, col].get_xaxis_transform(),
                         ha="center", va="top", fontsize=6.5, color="0.25", zorder=3)
    # fixed limits (user, 2026-12-02): median version "15mm ... and 20 % for percentage", then 0-30 %; line version
    # "just use the xtick 10mm and 25 %"
    if SD_REF == "line":
        axs[i_sd, 0].set_ylim(0, SD_YMAX_LINE)
        axs[i_sd, 0].set_ylabel("Detrended SD of LOS\ndisplacement (mm)", fontsize=6, labelpad=2)
        if SD_OUT == "share":
            axs[-1, 0].set_ylim(0, OUT_YMAX_LINE)
    else:
        axs[i_sd, 0].set_ylim(0, 15)
        axs[i_sd, 0].set_ylabel("SD of LOS\ndisplacement (mm)", fontsize=6, labelpad=2)
        if SD_OUT == "share":
            axs[-1, 0].set_ylim(0, 30)
    if SD_OUT == "share":
        axs[-1, 0].set_ylabel(f"Points beyond {OUT_K:g} robust\nSD of the median (%)", fontsize=6, labelpad=2)
    if SD_OUT == "band":
        axs[-1, 0].set_ylim(-BAND_YLIM, BAND_YLIM)
        from matplotlib.ticker import MultipleLocator
        axs[-1, 0].yaxis.set_major_locator(MultipleLocator(5))   # integer labels: "-10.0" pushed the y labels off the page
        axs[-1, 0].yaxis.set_minor_locator(MultipleLocator(1))
        axs[-1, 0].set_ylabel("Deviation from the\ndate median (mm)", fontsize=6, labelpad=2)
    if row:
        axs[0, 0].set_ylabel("Quay backscatter\n(dB)", fontsize=6, labelpad=2)
        axs[0, 0].set_ylim(*AMP_YLIM)
    if stacked:
        from matplotlib.ticker import FixedLocator
        # ticks only up to the last whole step before the junction, axis lines full height (user, 2026-12-08: "you
        # don't need to use a whole y axis for ticks, just try to give some space of ticks in between two", then
        # "i meant space of ticks, not the yaxis line")
        for ax_row, (lim, (t0, t1), step, minor, outer) in (
                (axs[0, :], (AMP_YLIM_STACKED, AMP_TICKS_STACKED, 5, 1, "top")),
                (axs[i_sd, :], (SD_YLIM_STACKED, SD_TICKS_STACKED, 1, 0.2, "bottom"))):
            for ax in ax_row:
                ax.set_ylim(*lim)
                ax.yaxis.set_major_locator(FixedLocator(np.arange(t0, t1 + step / 2, step)))
                ax.yaxis.set_minor_locator(FixedLocator(np.arange(t0, t1 + minor / 2, minor)))
        for ax in axs[0, :]:
            ax.spines["bottom"].set_visible(False)   # no line between the panels (user, 2026-12-08, last word)
            ax.tick_params(axis="x", which="both", bottom=False)   # no x ticks on the shared edge
        for ax in axs[i_sd, :]:
            ax.spines["top"].set_visible(False)
        for ax in axs.ravel():
            ax.grid(False)   # user, 2026-12-08: "no need for grid in the plot box"
    fig.align_ylabels(axs[:, 0])
    # Ferrol column: tick values shown, no axis label (user, 2026-12-02: "for ferrol case, just add value on ticks not
    # the label")
    for ax in axs[:, 1]:
        ax.tick_params(labelleft=True)
    h = [Line2D([], [], c=C_DIR[i], ls=LSD[i], lw=0.8, marker=MARK[i], ms=2.5, mec="none", label=f"SARvey, {l}")
         for i, l in enumerate(("ascending", "descending"))]
    if SD_AMP:
        h = [Line2D([], [], c=C_AMP[i], ls=LSD[i], lw=0.8, marker="" if SD_TWIN else MARK[i], ms=2.5, mec="none",
                    label=f"Backscatter, {l}") for i, l in enumerate(("ascending", "descending"))] + h
    if row and not HAS_OUT:
        # legend inside the plot boxes (user, 2026-12-08: "move legend inside plot box"): backscatter in the top and
        # SARvey in the bottom panel of Port-la-Nouvelle, upper left, where both are empty
        # top legend lower left and bottom legend upper left, both in the empty band around the junction
        kw = dict(frameon=False, fontsize=6, handlelength=1.8, borderaxespad=0.4, labelspacing=0.3)
        # labels only "Ascending"/"Descending", the panel's y label names the quantity (user, 2026-12-08: "you dont
        # need whole text for legend just one for ascending, descending")
        for hh in h:
            hh.set_label(hh.get_label().split(", ")[1].capitalize())
        # top right of each panel (user, 2026-12-08: "put legend top right corner of each plot area")
        # outside the plot boxes, right of Ferrol, one per row (user, 2026-12-08: "put legend outside of plot box,
        # like right of ferrol"; was top right of every panel)
        axs[0, -1].legend(handles=h[:2], loc="center left", bbox_to_anchor=(1.01, 0.5), **kw)
        axs[i_sd, -1].legend(handles=h[2:], loc="center left", bbox_to_anchor=(1.01, 0.5), **kw)
    else:
        fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(h), frameon=False, fontsize=6,
                   handlelength=1.8, columnspacing=1.5)
    name = (f"assembly_quay_sd_date{('_amp' if SD_TWIN else '_amprow') if SD_AMP else ''}_combined{SD_SUFFIX}"
            f"{'' if SD_OUT == 'none' else '_' + SD_OUT}{CP_SUFFIX}")
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=600)
    plt.close(fig)
    print(FIGURES / f"{name}.png")


def sd_only():
    """Fig. 13 alone (python assembly_quay_ts.py sd): the point sets of combined() without writing its other figures."""
    global COMPACT
    COMPACT = True
    fig = plt.figure(figsize=(5.3, 7.2))
    gs = fig.add_gridspec(5, 4, bottom=0.055, top=0.94, hspace=0.12, height_ratios=[1, 1, 0.5, 1, 1], **GS_COMPACT)
    sets = {key: (P, *draw_port(fig, gs, row0, key, P, L))
            for (key, P), row0, L in zip(qz.PORTS.items(), (0, 3), ("abcdef", "ghijkl"))}
    plt.close(fig)
    sd_per_date_combined(sets)


if __name__ == "__main__":
    {"combined": combined, "sd": sd_only}.get(" ".join(sys.argv[1:]), main)()
