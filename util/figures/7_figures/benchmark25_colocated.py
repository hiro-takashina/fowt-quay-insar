"""Check figures: StaMPS and SARvey against EGMS L2a 2020-2025 on co-located radar pixels.

Pairs are those written by the benchmark comparisons (same radar pixel, EGMS
line/pixel + measured shift: PLN +38/+168, Ferrol +30/+698):
  StaMPS  stamps_2020-2025/<site>/rerank_pairs/pairs_da04_utw365_ug50_drn_vdo_ring.csv
          (DA 0.4 benchmark variant, v-do export)
  SARvey  sarvey_2020-2025/<pln|ferrol>/pairs_<site>_sb_p60_nops_aps.csv (default; see SARVEY_SET)
Series are re-read with each comparison script's own loader, so the pairing
and the SARvey DEM-error removal are identical to the benchmark.
Only like with like is compared (user, 2026-11-04): PS with PS and DS with DS.
StaMPS points are all PS, so StaMPS keeps the pairs on EGMS PS pixels; SARvey
pairs are split by sarvey_class == egms_class. Mixed pairs (mostly SARvey DS
on EGMS PS) are dropped.

Transform (labelled): on the common epochs, every series is centred on its own
mean, and the product is then put on EGMS's datum by subtracting, per epoch,
the median over all pairs of (product - EGMS).
Velocities are least-squares rates of those series, for both sides alike.

Figure 1, benchmark25_colocated_map: all EGMS points (grey) and the co-located
  ones (colour) on OpenStreetMap, rows = ports, columns = processors.
Figure 2, benchmark25_colocated_scatter: rows = port x processor; columns =
  velocity (product vs EGMS), displacement (every pair and epoch, density), and
  the same displacement after a centred 15-date running mean of every series,
  both sides alike (a second, labelled transform: per-date scatter of 1.6-2.7 mm
  on both sides is as large as the 2-3 mm signal); n, r, RMSE and slope.

Output: both figures as .png (600 dpi) and .pdf in FIGURES.

Usage (WSL, insar env):  python benchmark25_colocated.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _repo  # noqa: E402,F401  (puts the repository on sys.path)
from paths import EGMS_DATA, FIGURES, PROC_OUTPUTS, RAW_OUTPUTS  # noqa: E402

HERE = Path(__file__).resolve().parent
VB = PROC_OUTPUTS / "validation_benchmarks" / "egms"
sys.path[:0] = [str(HERE), str(_repo.REPO / "5_egms")]
import benchmark25_points_map as bpm  # noqa: E402
import sarvey_egms_compare as sec  # noqa: E402
import site_point_maps as spm  # noqa: E402
import stamps_egms_compare as stc  # noqa: E402

import cartopy.crs as ccrs  # noqa: E402
from cartopy.io.img_tiles import OSM  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pyproj import Transformer  # noqa: E402
import rasterio  # noqa: E402

D = spm.D
# SARvey set via BENCH25_SARVEY: sb_p60 (paper, default since 2026-11-09, user: sb network
# num_ifgs 3 / max_tbase 100 d, coherence_p2 0.6, phase linking on, use_ps false, APS on),
# or the earlier star sets p80 / p60. Figure scripts add SUFFIX to their output names when it
# is not the default, so paper figures are never overwritten.
import os  # noqa: E402
SARVEY_SET = os.environ.get("BENCH25_SARVEY", "sb_p60")
assert SARVEY_SET in ("sb_p60", "p80", "p60"), SARVEY_SET
SUFFIX = "" if SARVEY_SET == "sb_p60" else f"_{SARVEY_SET}"
SARVEY_RUN = "sb_p60_nops_aps" if SARVEY_SET == "sb_p60" else f"star_{SARVEY_SET}_nops_aps"
SARVEY_P2 = f"coh{SARVEY_SET[-2:]}"
# StaMPS export via BENCH25_STAMPS: vd (paper, default since 2026-11-09, user: DEM error removed,
# no orbital-ramp removal) or vdo (earlier: ramp removed; v-do forces a zero plane over the
# network, which at PLN removes the real east-west subsidence gradient). Pairs are radar
# pixels, the same for both.
STAMPS_SET = os.environ.get("BENCH25_STAMPS", "vd")
assert STAMPS_SET in ("vdo", "vd"), STAMPS_SET
SUFFIX += "" if STAMPS_SET == "vd" else f"_stamps-{STAMPS_SET}"
SITES = [
    dict(name="Port-la-Nouvelle (T132)", zone=31, frame=bpm.ROWS[0]["frame"],
         egms=EGMS_DATA / "port_la_nouvelle_egms_T132_IW3_2020-2025_r5000.csv",
         stamps_pairs=VB / "stamps_2020-2025/port_la_nouvelle/rerank_pairs/pairs_da04_utw365_ug50_drn_vdo_ring.csv",
         stamps_exp=bpm.BENCH / f"T132_egms25/da04_utw365_ug50_drn/export_{STAMPS_SET}",
         sarvey_pairs=VB / f"sarvey_2020-2025/pln/pairs_pln_{SARVEY_RUN}.csv",
         sarvey_run=f"{D}/sarvey_T132_egms25_sweep/{SARVEY_RUN}", mp=f"{D}/miaplpy_T132_egms25"),
    dict(name="Ferrol (T147)", zone=29, frame=bpm.ROWS[1]["frame"],
         egms=EGMS_DATA / "ferrol_fene_egms_T147_IW2_2020-2025_r5000.csv",
         stamps_pairs=VB / "stamps_2020-2025/ferrol_fene/rerank_pairs/pairs_da04_utw365_ug50_drn_vdo_ring.csv",
         stamps_exp=bpm.BENCH / f"T147_egms25/da04_utw365_ug50_drn/export_{STAMPS_SET}",
         sarvey_pairs=VB / f"sarvey_2020-2025/ferrol/pairs_ferrol_{SARVEY_RUN}.csv",
         sarvey_run=f"{D}/sarvey_T147_egms25_sweep/{SARVEY_RUN}", mp=f"{D}/miaplpy_T147_egms25"),
]
# 125 x 500 px crop products via BENCH_PRODUCTS=crop125 (2026-12-01; definition and paths in
# benchmark25_points_map). Pairs: the paper's pairing (stamps_egms_compare.py --reference none and
# sarvey_egms_compare.py, same radar pixel, measured EGMS shift) run on the crop products, then kept
# inside the crop box; EGMS points restricted to the box too.
CROP = bpm.CROP
if CROP:
    assert SARVEY_SET == "sb_p60", "crop125 has SARvey case F only (coherence_p2 0.6)"
    SUFFIX += bpm.SUFFIX
    SARVEY_P2 = "coh60"
    for _s, _row, _st, _sv in zip(SITES, bpm.ROWS, ("port_la_nouvelle", "ferrol_fene"), ("pln", "ferrol")):
        _tag = _row["tag"]
        _s.update(tag=_tag, box=_row["box"],
                  stamps_pairs=VB / f"stamps_2020-2025/{_st}_crop125/pairs_results_vd_none.csv",
                  stamps_exp=RAW_OUTPUTS / "stamps" / f"{_sv}_{_tag}_px125x500" / f"export_{STAMPS_SET}",
                  sarvey_pairs=VB / f"sarvey_2020-2025/{_sv}_crop125/pairs_{_sv}_sarvey_{_tag}_crop125_{bpm.SARVEY_RUN_CROP}.csv",
                  sarvey_run=f"{D}/sarvey_{_tag}_crop125_{bpm.SARVEY_RUN_CROP}",
                  mp=f"{D}/miaplpy_{_tag}_crop125x500_mintpy")
in_box, draw_box, frame_bounds = bpm.in_box, bpm.draw_box, bpm.frame_bounds
PROC = ["StaMPS", "SARvey"]
C_PROC = {"StaMPS": "#FF1F1F", "SARvey": "#1F4FFF"}   # same as assembly_quay_zoom (user, 2026-11-10)
# (processor, class): only PS with PS and DS with DS are compared (user, 2026-11-04)
CASES = [("StaMPS", "PS"), ("SARvey", "PS"), ("SARvey", "DS")]
C_CASE = {("StaMPS", "PS"): "#FF1F1F", ("SARvey", "PS"): "#1F4FFF", ("SARvey", "DS"): "#00135E"}
SMOOTH = 15          # dates in the centred running mean of the smoothed displacement column


def key(row, col):
    return np.asarray(row, np.int64) * 100_000 + np.asarray(col, np.int64)


_PRODUCT = {}


def product(site, proc):
    """Product series and its pixel index, loaded once per site and processor."""
    k = (site["name"], proc)
    if k not in _PRODUCT:
        if proc == "StaMPS":
            S = stc.load_stamps(site["stamps_exp"])
            pk = pd.Series(np.arange(len(S["az"])), index=key(S["az"], S["rg"]))
        else:
            S = sec.load_sarvey(site["sarvey_run"], site["mp"], SARVEY_P2)
            G = sec.load_grid(site["mp"])
            pk = pd.Series(np.arange(len(S["row"])), index=key(S["row"] + G["y0"], S["col"] + G["x0"]))
        _PRODUCT[k] = (S, pk[~pk.index.duplicated()])
    return _PRODUCT[k]


def paired_series(site, proc, cls, E, edates):
    """(EGMS, product) displacement on the common epochs for the pairs whose two
    points are both of class cls (PS with PS, DS with DS), and the pair table.
    StaMPS points are all PS, so StaMPS keeps only pairs on EGMS PS pixels."""
    P = pd.read_csv(site["stamps_pairs"] if proc == "StaMPS" else site["sarvey_pairs"])
    own = "PS" if proc == "StaMPS" else P.sarvey_class
    P = P[(own == cls) & (P.egms_class == cls) & in_box(site, P.lon, P.lat)].reset_index(drop=True)
    S, pk = product(site, proc)
    jb = pk.reindex(key(P.row, P["col"])).to_numpy()
    ja = pd.Series(np.arange(len(E)), index=E.pid.values).reindex(P.egms_pid.values).to_numpy()
    ok = np.isfinite(jb) & np.isfinite(ja)
    if (~ok).sum():
        print(f"  {proc}: {(~ok).sum()} of {len(P)} pairs not found again, dropped")
    P, ja, jb = P[ok].reset_index(drop=True), ja[ok].astype(int), jb[ok].astype(int)
    common = sorted(set(edates) & set(S["dates"]))
    A = E[common].to_numpy(np.float64)[ja]
    B = S["Y"][jb][:, [S["dates"].index(d) for d in common]]
    good = np.isfinite(A).all(1) & np.isfinite(B).all(1)
    P, A, B = P[good].reset_index(drop=True), A[good], B[good]
    # each series centred on its own mean: a first-epoch reference would add that
    # one epoch's noise to every value (it doubled the displacement RMSE)
    A, B = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
    B = B - np.median(B - A, axis=0)[None, :]                # product on EGMS's datum, per epoch
    return P, A, B, common


def stats(a, b):
    return dict(n=len(a), r=np.corrcoef(a, b)[0, 1], rmse=np.sqrt(np.mean((b - a) ** 2)),
                slope=np.polyfit(a, b, 1)[0])


def note(ax, s, unit):
    # lower right: the 1:1 cloud leaves that corner empty
    ax.text(0.97, 0.03, f"n = {s['n']}\nr = {s['r']:.2f}\nRMSE = {s['rmse']:.2f} {unit}\nslope = {s['slope']:.2f}",
            transform=ax.transAxes, va="bottom", ha="right", fontsize=5.8, linespacing=1.2,
            bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.7))


def main():
    tiler = OSM(user_agent="NTNU-PortSHM-figure/1.0 (research use)", cache=True)
    res = {}
    for site in SITES:
        E, edates = sec.load_egms(site["egms"])
        for proc, cls in CASES:
            P, A, B, common = paired_series(site, proc, cls, E, edates)
            va, vb = sec.rates(A, common), sec.rates(B, common)
            res[site["name"], proc, cls] = dict(P=P, A=A, B=B, va=va, vb=vb, E=E)
            sv, sd = stats(va, vb), stats(A.ravel(), B.ravel())
            print(f"{site['name']:24s} {proc} {cls}-{cls}: {sv['n']} pairs, {len(common)} epochs; velocity r {sv['r']:.2f} "
                  f"RMSE {sv['rmse']:.2f} mm/yr slope {sv['slope']:.2f}; displacement r {sd['r']:.2f} "
                  f"RMSE {sd['rmse']:.2f} mm slope {sd['slope']:.2f}")

    # Figure 1: co-located points on OSM
    fig = plt.figure(figsize=(0.95 + 2.05 * 2, 2.2 * 2 + 0.55), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    for r, site in enumerate(SITES):
        b = frame_bounds(site)
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:326{site['zone']}", always_xy=True)
        for c, proc in enumerate(PROC):
            ax, utm = bpm.osm_axes(fig, gs[r, c], site["zone"], (b.left, b.bottom, b.right, b.top), tiler,
                                   c == 0, r == 1)
            if r == 0:
                ax.set_title(f"{proc} and EGMS", fontsize=8.5, pad=4)
            E = res[site["name"], CASES[0][0], CASES[0][1]]["E"]
            ex, ey = to_utm.transform(E.longitude.to_numpy(), E.latitude.to_numpy())
            ke = (ex >= b.left) & (ex <= b.right) & (ey >= b.bottom) & (ey <= b.top)
            ke &= in_box(site, E.longitude, E.latitude)    # crop box (crop125 only)
            draw_box(ax, site, site["zone"])
            ax.scatter(ex[ke], ey[ke], s=spm.MS, c="#9A9A9A", lw=0, rasterized=True, transform=utm)
            lines = []
            for cls in ("PS", "DS"):
                if (proc, cls) not in CASES:
                    continue
                d = res[site["name"], proc, cls]
                px, py = to_utm.transform(d["P"].lon.to_numpy(), d["P"].lat.to_numpy())
                kp = (px >= b.left) & (px <= b.right) & (py >= b.bottom) & (py <= b.top)
                ax.scatter(px[kp], py[kp], s=spm.MS * 1.6, c=C_CASE[proc, cls], lw=0, rasterized=True,
                           transform=utm)
                lines.append(f"{cls}–{cls} {kp.sum()}")
            spm.note(ax, "\n".join(lines + [f"EGMS {ke.sum()}"]))
            if c == 0:
                ax.set_ylabel(f"{site['name']}\nNorthing (km, UTM {site['zone']}N)", fontsize=7, labelpad=2)
    handles = [Line2D([], [], ls="", marker="o", ms=4, mfc="#9A9A9A", mec="none", label="EGMS L2a 2020–2025")]
    handles += [Line2D([], [], ls="", marker="o", ms=4, mfc=C_CASE[p, c], mec="none", label=f"{p} {c}–{c}")
                for p, c in CASES]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=7)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"benchmark25_colocated_map{SUFFIX}.{ext}", dpi=600)
    plt.close(fig)

    # Figure 2: rows = port x case (StaMPS PS-PS, SARvey PS-PS, SARvey DS-DS);
    # columns = velocity, displacement, and displacement on a SMOOTH-date
    # centred running mean (both sides alike)
    rows = [(s, p, c) for s in SITES for p, c in CASES]
    fig, axs = plt.subplots(len(rows), 3, figsize=(5.6, 1.85 * len(rows)), layout="constrained")
    for r, (site, proc, cls) in enumerate(rows):
        d = res[site["name"], proc, cls]
        ax = axs[r, 0]
        lim = np.ceil(np.percentile(np.abs(np.r_[d["va"], d["vb"]]), 99.5))
        ax.scatter(d["va"], d["vb"], s=2, c=C_CASE[proc, cls], lw=0, alpha=0.6, rasterized=True)
        ax.plot([-lim, lim], [-lim, lim], color="k", lw=0.6)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        note(ax, stats(d["va"], d["vb"]), "mm/yr")
        ax.set_xlabel("EGMS velocity (mm/yr)", fontsize=6.5, labelpad=1)
        ax.set_ylabel(f"{site['name']}, {cls}–{cls}\n{proc} velocity (mm/yr)", fontsize=6.5, labelpad=1)
        sm = lambda Y: pd.DataFrame(Y.T).rolling(SMOOTH, center=True, min_periods=1).mean().to_numpy().T
        for c, (A, B) in enumerate(((d["A"], d["B"]), (sm(d["A"]), sm(d["B"]))), start=1):
            ax = axs[r, c]
            a, bb = A.ravel(), B.ravel()
            lim = np.ceil(np.percentile(np.abs(np.r_[d["A"].ravel(), d["B"].ravel()]), 99.5))
            ax.hexbin(a, bb, gridsize=50, extent=(-lim, lim, -lim, lim), cmap="viridis", norm=LogNorm(),
                      mincnt=1, linewidths=0)
            ax.plot([-lim, lim], [-lim, lim], color="w", lw=0.6)
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
            note(ax, stats(a, bb), "mm")
            ax.set_xlabel("EGMS displacement (mm)", fontsize=6.5, labelpad=1)
            ax.set_ylabel(f"{proc} displacement (mm)", fontsize=6.5, labelpad=1)
    for c, t in enumerate(("Velocity", "Displacement", f"Displacement,\n{SMOOTH}-date running mean")):
        axs[0, c].set_title(t, fontsize=7.5, pad=3)
    for ax in axs.flat:
        ax.tick_params(labelsize=6)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"benchmark25_colocated_scatter{SUFFIX}.{ext}", dpi=600)
    print(FIGURES / f"benchmark25_colocated_map{SUFFIX}.png")
    print(FIGURES / f"benchmark25_colocated_scatter{SUFFIX}.png")


if __name__ == "__main__":
    main()
