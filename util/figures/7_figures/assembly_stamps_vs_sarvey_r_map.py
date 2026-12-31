"""Check figure: map of the StaMPS-SARvey time-series correlation r on the Figure 13 data.

Same products as assembly_stamps_vs_sarvey_class.py (paper Figure 13):
  StaMPS  04_raw_outputs/stamps/<site>_<trk>_asm_bench/export_vd
  SARvey  04_raw_outputs/sarvey/<trk>_asm_pub25_sb  (sb_p60_nops_aps)
Pairs are the SAME RADAR PIXEL, not the nearest point:
  StaMPS (az, rg) from ps<psver>.mat ij (stamps_egms_compare.load_stamps)
  == SARvey (row + SUBSET_YMIN, col + SUBSET_XMIN), row/col from coord_xy of the
     exported p2_coh*_ts.h5 and the crop offset of the MiaplPy slcStack.h5.
Both index the same ISCE coregistered stack (isce_<trk>_asm).
Displacement series as exported by each package; r is the Pearson correlation
over the common dates, the StaMPS master date excluded (load_stamps drops it).
The printout also says how many of these pairs coincide with Figure 13's
< 1 m UTM pairs, and gives r per SARvey class (PS-like / DS-like). The map shows
PS-like pairs only, as Figure 13 since 2026-11-10 (user).

Output: assembly_stamps_vs_sarvey_r_map.png (600 dpi) and .pdf in FIGURES. Not in the paper.
Usage (WSL, insar env):  python assembly_stamps_vs_sarvey_r_map.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.argv = sys.argv[:1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _repo  # noqa: E402,F401  (puts the repository on sys.path)
import products as prod  # noqa: E402  (WES_PRODUCTS=crop: 125 x 500 px crop products, outputs suffixed)
import assembly_pl_points as apl  # noqa: E402
import assembly_vel_maps as avm  # noqa: E402
import site_point_maps as spm  # noqa: E402
import uw_screen as us  # noqa: E402
from paths import PROC_OUTPUTS, RAW_OUTPUTS  # noqa: E402

UW_MASK = False  # was True (user, 2026-11-25: exclude unwrapping-error dates of both chains from r); off since 2026-12-07 (user)

sys.path.insert(0, str(_repo.REPO / "5_egms"))
import stamps_egms_compare as stc  # noqa: E402

import h5py  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pyproj import Transformer  # noqa: E402
import rasterio  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402


def key(r, c):
    return np.asarray(r, np.int64) * 100_000 + np.asarray(c, np.int64)


def rowwise_r(A, B):
    A = A - A.mean(1, keepdims=True)
    B = B - B.mean(1, keepdims=True)
    return (A * B).sum(1) / np.sqrt((A * A).sum(1) * (B * B).sum(1))


def sarvey(trk, site):
    d = prod.sarvey_asm(trk)
    T = pd.read_csv(d / "ps_timeseries.csv")
    cfg = json.load(open(prod.sarvey_asm_config(site, trk)))
    ts = sorted(d.glob("p2_coh*_ts.h5"))
    assert len(ts) == 1, ts
    with h5py.File(ts[0]) as h:
        xy = h["coord_xy"][()].astype(np.int64)
    with h5py.File(Path(cfg["general"]["input_path"]) / "slcStack.h5") as f:
        y0, x0 = int(f.attrs["SUBSET_YMIN"]), int(f.attrs["SUBSET_XMIN"])
    with h5py.File(Path(cfg["general"]["input_path"]) / "geometryRadar.h5") as g:
        la, lo = g["latitude"][()], g["longitude"][()]
    assert len(xy) == len(T), (len(xy), len(T))
    # export rows must follow the h5 point order: geocoded position of (row, col) == export lon/lat
    dlat = np.abs(la[xy[:, 0], xy[:, 1]] - T.lat.to_numpy()).max()
    dlon = np.abs(lo[xy[:, 0], xy[:, 1]] - T.lon.to_numpy()).max()
    print(f"   SARvey export vs h5 order: max |dlat| {dlat:.1e}, |dlon| {dlon:.1e} deg; crop offset {y0}/{x0}")
    dc = [c for c in T.columns if c.startswith("d_")]
    return dict(T=T, az=xy[:, 0] + y0, rg=xy[:, 1] + x0, Y=T[dc].to_numpy(float), dates=[c[2:] for c in dc])


def stack_r(port, stack):
    """Same-radar-pixel PS-like pairs of one stack inside the frame: UTM position and series r."""
    trk, direction, site = stack
    print(f"{port['name']} {trk}")
    tu = Transformer.from_crs("EPSG:4326", f"EPSG:326{port['zone']}", always_xy=True)
    with rasterio.open(port["frame"]) as src:
        fb = src.bounds
    S = stc.load_stamps(prod.stamps_asm(site, trk))
    V = sarvey(trk, site)
    if UW_MASK:   # each chain screened on its own series (uw_screen.bad_epochs), flagged dates -> NaN
        S = dict(S, Y=us.mask(S["Y"], S["dates"])[0])
        V = dict(V, Y=us.mask(V["Y"], V["dates"])[0])
    vk = pd.Series(np.arange(len(V["az"])), index=key(V["az"], V["rg"]))
    assert not vk.index.duplicated().any()
    j = vk.reindex(key(S["az"], S["rg"])).to_numpy()
    k = np.isfinite(j)
    js, jv = np.flatnonzero(k), j[k].astype(int)
    common = [d for d in S["dates"] if d in set(V["dates"])]
    ia = [S["dates"].index(d) for d in common]
    ib = [V["dates"].index(d) for d in common]
    r = (us.r_rows if UW_MASK else rowwise_r)(S["Y"][js][:, ia], V["Y"][jv][:, ib])
    # Figure 13's pairing (< 1 m in UTM) for comparison
    sx, sy = tu.transform(S["lon"], S["lat"])
    vx, vy = tu.transform(V["T"].lon.to_numpy(), V["T"].lat.to_numpy())
    dd, jj = cKDTree(np.c_[vx, vy]).query(np.c_[sx, sy], distance_upper_bound=1.0)
    utm_pairs = set(zip(np.flatnonzero(np.isfinite(dd)), jj[np.isfinite(dd)]))
    rad_pairs = set(zip(js, jv))
    gd = np.hypot(sx[js] - vx[jv], sy[js] - vy[jv])
    print(f"   StaMPS {len(S['az'])} PS, SARvey {len(V['az'])} pts; same-pixel pairs {len(rad_pairs)}, "
          f"Fig 13 UTM<1 m pairs {len(utm_pairs)}, in both {len(rad_pairs & utm_pairs)}; "
          f"geocoded distance of radar pairs median {np.median(gd):.2f} m, max {gd.max():.2f} m; "
          f"{len(common)} common dates")
    cfgf = prod.sarvey_asm_config(site, trk)
    cx, cy, tpc, plonly, _ = apl.classify(cfgf)
    # PS = MiaplPy PS flag, as the EGMS benchmark (user, 2026-11-19); was SARvey temporal-coherence selection
    cls = np.where(apl.ps_mask(cfgf), "PS-like", "DS-like")
    dc_, jc = cKDTree(np.c_[cx, cy]).query(np.c_[vx[jv], vy[jv]], distance_upper_bound=1.0)
    pc = np.where(np.isfinite(dc_), cls[np.minimum(jc, len(cls) - 1)], "other")
    # map PS-like pairs only, as Figure 13 (user, 2026-11-10); DS-like printed above for reference
    inf = (pc == "PS-like") & (sx[js] >= fb.left) & (sx[js] <= fb.right) & (sy[js] >= fb.bottom) & (sy[js] <= fb.top)
    print(f"   r all: n {len(r)}, median {np.median(r):.2f}, share r>0.8 {np.mean(r > 0.8):.2f}; in frame n {inf.sum()}")
    for c in ("PS-like", "DS-like", "other"):
        m = pc == c
        if m.any():
            print(f"   r {c:7s}: n {m.sum():5d}, median {np.median(r[m]):.2f}, share r>0.8 {np.mean(r[m] > 0.8):.2f}")
    return dict(x=sx[js][inf], y=sy[js][inf], r=r[inf])


def draw_map(ax, port, D, first_col, last_row, trk=None):
    spm.background(ax, port["frame"])
    spm.axes_style(ax, port["zone"], first_col, last_row)
    o = np.argsort(-D["r"])                       # lowest r drawn on top
    sc = ax.scatter(D["x"][o], D["y"][o], s=spm.MS * 1.5, c=D["r"][o], cmap="RdYlBu", vmin=-1, vmax=1,
                    lw=0, rasterized=True)
    if trk is not None:
        prod.draw_stack_box(ax, trk, port["zone"])   # crop box (crop modes only)
        prod.fit_to_stack_box(ax, trk, port["zone"])   # centred on the box (crop modes only)
        ax.set_anchor("N")                             # panel tops aligned (2026-12-02)
    # n / median r label removed from the map panels (user, 2026-12-02: overlapped the stack box);
    # both values are still printed by stack_r()
    return sc


def main():
    stacks = [(p, s) for p in avm.PORTS for s in p["stacks"]]
    fig = plt.figure(figsize=(0.95 + 2.05 * 2, 2.2 * 2 + 0.75), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    for i, (port, stack) in enumerate(stacks):
        r_, c_ = divmod(i, 2)
        trk, direction, site = stack
        ax = fig.add_subplot(gs[r_, c_])
        sc = draw_map(ax, port, stack_r(port, stack), c_ == 0, r_ == 1, trk=trk)
        ax.set_title(f"{port['name']} {trk} ({direction})", fontsize=8, pad=4)
        if c_ == 0:
            ax.set_ylabel(f"Northing (km, UTM {port['zone']}N)", fontsize=7, labelpad=2)
    cb = fig.colorbar(sc, ax=fig.axes, location="bottom", shrink=0.5, aspect=30)
    cb.set_label("r, StaMPS vs SARvey displacement time series (same radar pixel)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    for ext in ("png", "pdf"):
        fig.savefig(avm.FIGURES / f"assembly_stamps_vs_sarvey_r_map{prod.SUFFIX}.{ext}", dpi=600)
    print(avm.FIGURES / f"assembly_stamps_vs_sarvey_r_map{prod.SUFFIX}.png")


if __name__ == "__main__":
    main()
