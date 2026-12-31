#!/usr/bin/env python3
"""SARvey runs against EGMS L2a 2020-2025 on the same radar pixel.

For the 2020-2025 benchmark stacks (isce_T147_egms25, isce_T132_egms25), whose
epochs are the EGMS L2a 2020-2025 epochs. Scores one or more SARvey output
directories that share one MiaplPy grid (a parameter sweep) in one call.

Pairing (same radar pixel, one to one)
    ours  row/col in the merged ISCE grid = SARvey coord_xy + (SUBSET_YMIN,
          SUBSET_XMIN) of the MiaplPy slcStack.
    EGMS  line/pixel plus a constant shift, measured here, never assumed
          (memory note egms-l2a-radar-pixel-match): each EGMS point goes to our
          nearest geocoded pixel; the azimuth shift is the modal row offset
          (one mode per EGMS burst if the CSV merges bursts with their own line
          numbering); the range shift is the intercept of (our col - pixel)
          regressed on (EGMS height_wgs84 - our DEM height), because a height
          error slides the geocoded position along range.

Epochs: only dates both products hold. No date is dropped otherwise.

Displacement
    EGMS    the CSV time series as published (mm, + towards the satellite,
            zero at its first epoch, relative to its own reference).
    SARvey  as sarvey_export writes it (sweep_tier1.export_csv): phase * lambda
            / 4 pi minus the DEM-error term, mm, + towards the satellite,
            relative to SARvey's own reference point.

Metrics, per run (columns of scores_<site>.csv)
    counts       n_sarvey (all points), n_egms (EGMS points on our grid),
                 n_pairs and its split by product PS/DS and EGMS PS/DS,
                 coverage = n_pairs / n_egms.
    raw          no transform. Rates are least-squares lines over the common
                 epochs for both products. v_bias_raw = median(v_sarvey -
                 v_egms), v_rmse_raw, v_r. The bias is the reference-point
                 difference plus any real disagreement.
    common-ref   LABELLED TRANSFORM: per epoch, the median over all pairs of
                 (SARvey - EGMS) is subtracted from SARvey, i.e. both put on
                 the same datum. This removes whichever reference point each
                 product chose, so variants with different reference points
                 are comparable. v_sigma_cr = RMSE of the rate difference,
                 v_mad_cr = robust (1.4826 MAD) spread, ts_rms_cr = median over
                 pairs of the RMS of the series difference about its mean,
                 ts_r = median over pairs of the series correlation
                 (invariant to datum), within1/within2 = share of pairs with
                 |rate difference| <= 1 / 2 mm/yr.
    shared       the common-ref metrics again, restricted to the EGMS pixels
                 that EVERY run in this call pairs (n_shared). Same scatterers
                 for every variant, so a strict threshold cannot win by
                 keeping only its easiest points.
    height       is the pair the same scatterer? h_sarvey = our DEM height
                 (geometryRadar.h5, ellipsoidal) MINUS SARvey's DEM error:
                 estimateParameters returns DEM - true height, not true - DEM
                 (measured: (h_egms - DEM) on demerr has slope -1.00 at Ferrol;
                 SARvey's own geolocation correction uses the same sign
                 consistently). h_egms = EGMS ellipsoidal height. dh_offset =
                 median(h_sarvey - h_egms), the datum / reference-point
                 difference; dh = the per-pair difference minus that offset.
                 dh_mad = 1.4826 MAD of dh, dh_within3 = share of pairs with
                 |dh| <= 3 m. dh_slope = slope of (h_egms - DEM) regressed on
                 our height correction (-demerr): 1 if both products see the
                 same height correction.
                 ts_rms_dh_le3 / ts_rms_dh_gt10 = median series rms for pairs
                 with |dh| <= 3 m / > 10 m, rho_dh_rms = Spearman correlation
                 of |dh| and series rms: does a height mismatch explain the
                 displacement disagreement.

Usage (WSL, env insar):
    python sarvey_egms_compare.py --site pln \
        --miaplpy /home/hiro/data/miaplpy_T132_egms25 \
        --egms /home/hiro/data/egms/<csv> \
        --runs /home/hiro/data/sarvey_T132_egms25_sweep/* [--plot base]

Output (<data root>/05_processed_outputs/validation_benchmarks/egms/sarvey_2020-2025/<site>/): scores_<site>.csv (one row per run, replaced on
rerun), pairs_<site>_<run>.csv, grid_shift_<site>.json, and with --plot
compare_<site>_<run>.png.
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

for _p in Path(__file__).resolve().parents:
    if (_p / "paths.py").exists():
        sys.path.insert(0, str(_p))
        break
from paths import BENCHMARKS  # noqa: E402

HERE = BENCHMARKS / "egms" / "sarvey_2020-2025"   # default output folder
CENTRE = {"ferrol": (-8.33174, 43.45919), "pln": (3.0615, 43.0177)}   # sites.py berth_point


def xy(lon, lat, c):
    kx = 111_320.0 * np.cos(np.radians(c[1]))
    return (np.asarray(lon) - c[0]) * kx, (np.asarray(lat) - c[1]) * 111_132.0


# ---------------------------------------------------------------- inputs
def load_grid(mp):
    with h5py.File(f"{mp}/inputs/slcStack.h5") as f:
        y0, x0 = int(f.attrs["SUBSET_YMIN"]), int(f.attrs["SUBSET_XMIN"])
    with h5py.File(f"{mp}/inputs/geometryRadar.h5") as g:
        la, lo, hg = g["latitude"][()], g["longitude"][()], g["height"][()]
    with h5py.File(f"{mp}/maskPS.h5") as h:
        mps = h["mask"][()].astype(bool)
    return dict(y0=y0, x0=x0, lat=la, lon=lo, hgt=hg, ps=mps)


def load_egms(csv):
    E = pd.read_csv(csv)
    dates = [c for c in E.columns if len(c) == 8 and c.isdigit()]
    return E, dates


def grid_shift(E, G, site, out):
    """Constant (per EGMS burst) azimuth shift and range shift, EGMS -> our grid."""
    c = CENTRE[site]
    gx, gy = xy(G["lon"], G["lat"], c)
    ok = np.isfinite(gx) & np.isfinite(gy)
    tree = cKDTree(np.column_stack([gx[ok], gy[ok]]))
    flat = np.flatnonzero(ok.ravel())
    ex, ey = xy(E.longitude.values, E.latitude.values, c)
    dist, k = tree.query(np.column_stack([ex, ey]))
    r_, c_ = np.unravel_index(flat[k], G["lat"].shape)
    inside = dist < 10
    daz = r_ + G["y0"] - E.line.values
    vals, cnt = np.unique(daz[inside], return_counts=True)
    modes = vals[cnt >= max(20, 0.05 * inside.sum())]
    modes = modes[np.argsort(-cnt[np.isin(vals, modes)])]
    # each point takes the mode nearest its own nearest-pixel offset
    pick = modes[np.abs(daz[:, None] - modes[None, :]).argmin(1)]
    exact = [(int(m), int(cnt[vals == m][0])) for m in modes]
    # ellipsoidal height: height_wgs84 up to the 2019-2023 release, height_ellipse in 2020-2025
    he = E["height_ellipse"] if "height_ellipse" in E else E["height_wgs84"]
    dh = (he.values - G["hgt"][r_, c_])[inside]
    dcol = (c_ + G["x0"] - E.pixel.values)[inside].astype(float)
    okh = np.isfinite(dh) & (np.abs(dh) < 100)
    slope, icpt = np.polyfit(dh[okh], dcol[okh], 1)
    drg = int(round(icpt))
    info = dict(n_egms=len(E), n_on_grid=int(inside.sum()), azimuth_modes=exact,
                range_intercept=float(icpt), range_shift=drg, range_slope_px_per_m=float(slope),
                range_raw_median=float(np.median(dcol)))
    json.dump(info, open(out / f"grid_shift_{site}.json", "w"), indent=1)
    print(f"grid shift: azimuth modes (shift, n points exact) {exact}; range intercept "
          f"{icpt:.2f} -> {drg} px (raw median {np.median(dcol):.0f}); "
          f"{inside.sum()} of {len(E)} EGMS points within 10 m of our grid")
    return E.line.values + pick, E.pixel.values + drg, inside


def load_sarvey(run, mp, p2=None):
    """Displacement as sweep_tier1.export_csv / sarvey_export: phase*lambda/4pi - DEM error."""
    from sarvey.objects import Points
    import sarvey.utils as ut
    if p2 is None:
        ts = sorted(Path(run).glob("p2_coh*_ts.h5"))
        if len(ts) != 1:
            raise SystemExit(f"{run}: expected one p2_coh*_ts.h5, found {[t.name for t in ts]}; pass --p2")
        ts = ts[0]
    else:
        ts = Path(run) / f"p2_{p2}_ts.h5"
    obj = Points(file_path=str(ts), logger=logging.getLogger("sarvey_egms"))
    obj.open(input_path=f"{mp}/inputs/")
    _, demerr, _, _, _, _ = ut.estimateParameters(obj=obj, ifg_space=False)
    n_img = obj.phase.shape[1]
    phase_m = obj.phase * obj.wavelength / (4 * np.pi)
    pbase = np.asarray(obj.ifg_net_obj.pbase, dtype=np.float64)[:n_img]
    topo = pbase[None, :] / (obj.slant_range * np.sin(obj.loc_inc))[:, None] * demerr[:, None]
    dates = [str(d).replace("-", "")[:8] for d in obj.ifg_net_obj.dates][:n_img]
    cxy = np.asarray(obj.coord_xy).astype(int)
    return dict(file=ts.name, row=cxy[:, 0], col=cxy[:, 1], Y=(phase_m - topo) * 1000.0,
                dates=dates, lat=obj.coord_lalo[:, 0], lon=obj.coord_lalo[:, 1], demerr=demerr)


# ---------------------------------------------------------------- metrics
def rates(Y, dates):
    t = pd.to_datetime(dates, format="%Y%m%d")
    ty = ((t - t[0]).days / 365.25).to_numpy()          # years
    A = np.c_[ty - ty.mean(), np.ones_like(ty)]
    return np.linalg.lstsq(A, Y.T, rcond=None)[0][0]


def common_ref(A, B):
    """B shifted per epoch by the median over pairs of (B - A): same datum as A."""
    return B - np.median(B - A, axis=0)[None, :]


def metrics(A, B, dates, prefix):
    va, vb = rates(A, dates), rates(B, dates)
    dv = vb - va
    d = B - A
    d = d - d.mean(1, keepdims=True)
    Ac, Bc = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
    rr = (Ac * Bc).sum(1) / np.sqrt((Ac ** 2).sum(1) * (Bc ** 2).sum(1))
    return {f"{prefix}v_sigma_cr": float(np.sqrt(np.mean(dv ** 2))),
            f"{prefix}v_mad_cr": float(1.4826 * np.median(np.abs(dv - np.median(dv)))),
            f"{prefix}v_r": float(np.corrcoef(va, vb)[0, 1]),
            f"{prefix}ts_rms_cr": float(np.median(np.sqrt((d ** 2).mean(1)))),
            f"{prefix}ts_r": float(np.median(rr)),
            f"{prefix}within1": float(np.mean(np.abs(dv) <= 1)),
            f"{prefix}within2": float(np.mean(np.abs(dv) <= 2))}, va, vb, rr, np.sqrt((d ** 2).mean(1))


def height_metrics(h_egms, dem, dhc, rms):
    """Scatterer height, ours (DEM + height correction dhc = -SARvey demerr) against EGMS, per pair."""
    from scipy.stats import spearmanr
    raw = dem + dhc - h_egms
    off = float(np.nanmedian(raw))
    dh = raw - off
    ok = np.isfinite(dh)
    small, large = ok & (np.abs(dh) <= 3), ok & (np.abs(dh) > 10)
    return {"dh_offset": off,
            "dh_mad": float(1.4826 * np.median(np.abs(dh[ok]))),
            "dh_within3": float(np.mean(np.abs(dh[ok]) <= 3)),
            "dh_slope": float(np.polyfit(dhc[ok], (h_egms - dem)[ok], 1)[0]),
            "ts_rms_dh_le3": float(np.median(rms[small])) if small.any() else np.nan,
            "ts_rms_dh_gt10": float(np.median(rms[large])) if large.any() else np.nan,
            "n_dh_gt10": int(large.sum()),
            "rho_dh_rms": float(spearmanr(np.abs(dh[ok]), rms[ok])[0])}, dh


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, choices=sorted(CENTRE))
    ap.add_argument("--miaplpy", required=True, help="MiaplPy work dir (inputs/, maskPS.h5)")
    ap.add_argument("--egms", required=True, help="EGMS L2a 2020-2025 CSV, same track and swath")
    ap.add_argument("--runs", nargs="+", required=True, help="SARvey output dirs (globs ok)")
    ap.add_argument("--p2", default=None, help="p2 tag, e.g. coh70 (default: the one p2_coh*_ts.h5)")
    ap.add_argument("--plot", nargs="*", default=[], help="run names to plot")
    ap.add_argument("--out", default=None, help="output dir (default: validation_benchmarks/egms/sarvey_2020-2025/<site> under the data root)")
    a = ap.parse_args()
    out = Path(a.out) if a.out else HERE / a.site
    out.mkdir(parents=True, exist_ok=True)
    runs = sorted({p for r in a.runs for p in (glob.glob(r) or [r]) if Path(p).is_dir()})

    G = load_grid(a.miaplpy)
    E, edates = load_egms(a.egms)
    erow, ecol, on_grid = grid_shift(E, G, a.site, out)
    ekey = erow.astype(np.int64) * 100_000 + ecol
    # CSVs concatenate two bursts; in their overlap one pixel can appear twice.
    # Keep the higher EGMS temporal coherence of each pixel.
    order = np.argsort(-E.temporal_coherence.fillna(-1).values, kind="stable")
    dup = np.zeros(len(E), bool)
    dup[order] = pd.Series(ekey[order]).duplicated().values
    print(f"EGMS: {dup.sum()} duplicate pixels (burst overlap) dropped, {on_grid.sum() - (dup & on_grid).sum()} unique on grid")
    on_grid = on_grid & ~dup
    Ye = E[edates].to_numpy(np.float64)
    eps = E.mp_type.values == 0
    h_egms = (E["height_ellipse"] if "height_ellipse" in E else E["height_wgs84"]).to_numpy(np.float64)
    n_egms = int(on_grid.sum())

    res, pairs = {}, {}
    for run in runs:
        name = Path(run).name
        try:
            S = load_sarvey(run, a.miaplpy, a.p2)
        except Exception as e:                                   # noqa: BLE001
            print(f"{name}: skipped ({e})")
            continue
        common = [d for d in S["dates"] if d in set(edates)]
        A_all = Ye[:, [edates.index(d) for d in common]]
        B_all = S["Y"][:, [S["dates"].index(d) for d in common]]
        skey = pd.Series(np.arange(len(S["row"])),
                         index=(S["row"] + G["y0"]).astype(np.int64) * 100_000 + S["col"] + G["x0"])
        skey = skey[~skey.index.duplicated()]
        jb = skey.reindex(ekey).to_numpy()
        hit = on_grid & np.isfinite(jb) & np.isfinite(A_all).all(1)
        ia, ib = np.flatnonzero(hit), jb[hit].astype(int)
        ok = np.isfinite(B_all[ib]).all(1)
        ia, ib = ia[ok], ib[ok]
        A, B = A_all[ia], B_all[ib]
        sps = G["ps"][S["row"][ib], S["col"][ib]]
        va_raw, vb_raw = rates(A, common), rates(B, common)
        dv_raw = vb_raw - va_raw
        Bc = common_ref(A, B)
        m, va, vb, rr, rms = metrics(A, Bc, common, "")
        dem = G["hgt"][S["row"][ib], S["col"][ib]].astype(np.float64)
        dhc = -S["demerr"][ib].astype(np.float64)        # SARvey demerr is DEM - true height
        mh, dh = height_metrics(h_egms[ia], dem, dhc, rms)
        m.update(mh)
        row = dict(run=name, product=S["file"], n_epochs_sarvey=len(S["dates"]), n_epochs_egms=len(edates),
                   n_common=len(common), first=common[0], last=common[-1],
                   egms_only=",".join(sorted(set(edates) - set(S["dates"]))),
                   n_sarvey=len(S["row"]), n_egms=n_egms, n_pairs=len(ia),
                   coverage=len(ia) / n_egms, pairs_sarvey_ps=int(sps.sum()), pairs_sarvey_ds=int((~sps).sum()),
                   pairs_egms_ps=int(eps[ia].sum()), pairs_egms_ds=int((~eps[ia]).sum()),
                   v_bias_raw=float(np.median(dv_raw)), v_rmse_raw=float(np.sqrt(np.mean(dv_raw ** 2))), **m)
        res[name] = row
        pairs[name] = dict(ia=ia, A=A, Bc=Bc, common=common, va=va, vb=vb, rr=rr, rms=rms, sps=sps,
                           dh=dh, dhc=dhc, hd=h_egms[ia] - dem)
        pd.DataFrame(dict(egms_pid=E.pid.values[ia], row=erow[ia], col=ecol[ia],
                          lon=E.longitude.values[ia], lat=E.latitude.values[ia],
                          egms_class=np.where(eps[ia], "PS", "DS"), sarvey_class=np.where(sps, "PS", "DS"),
                          v_egms=va, v_sarvey_cr=vb, v_sarvey_raw=vb_raw, rms_diff_mm=rms, r_series=rr,
                          h_egms=h_egms[ia], dem=dem, demerr_sarvey=-dhc, dh_m=dh)
                     ).to_csv(out / f"pairs_{a.site}_{name}.csv", index=False, float_format="%.4f")
        print(f"{name}: {len(S['row'])} pts, {len(common)} common epochs, {len(ia)} pairs "
              f"({100 * row['coverage']:.1f} % of {n_egms} EGMS); raw bias {row['v_bias_raw']:+.2f} r {m['v_r']:+.2f}; "
              f"common-ref v sigma {m['v_sigma_cr']:.2f} mm/yr, ts rms {m['ts_rms_cr']:.2f} mm, ts r {m['ts_r']:.2f}; "
              f"height offset {m['dh_offset']:+.1f} m, dh MAD {m['dh_mad']:.1f} m, slope {m['dh_slope']:.2f}, "
              f"rms |dh|<=3 {m['ts_rms_dh_le3']:.2f} / >10 {m['ts_rms_dh_gt10']:.2f} mm")

    # same EGMS pixels for every run
    if len(pairs) > 1:
        shared = set.intersection(*(set(p["ia"]) for p in pairs.values()))
        for name, p in pairs.items():
            sel = np.isin(p["ia"], sorted(shared))
            res[name]["n_shared"] = int(sel.sum())
            if sel.sum() >= 10:
                Bc = common_ref(p["A"][sel], p["Bc"][sel])
                ms, *_ = metrics(p["A"][sel], Bc, p["common"], "shared_")
                res[name].update(ms)
        print(f"shared pixels across {len(pairs)} runs: {len(shared)}")

    f = out / f"scores_{a.site}.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    new = pd.DataFrame(res.values())
    if len(old):
        old = old[~old.run.isin(new.run)]
    allr = pd.concat([old, new], ignore_index=True).sort_values("run")
    allr.to_csv(f, index=False, float_format="%.4f")
    show = ["run", "n_sarvey", "n_pairs", "coverage", "v_bias_raw", "v_sigma_cr", "v_r", "ts_rms_cr", "ts_r",
            "n_shared", "shared_v_sigma_cr", "shared_ts_rms_cr", "dh_offset", "dh_mad", "dh_within3", "dh_slope",
            "ts_rms_dh_le3", "ts_rms_dh_gt10", "rho_dh_rms"]
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(allr[[c for c in show if c in allr]].round(3).to_string(index=False))
    print("wrote", f)

    for name in a.plot:
        if name in pairs:
            plot(pairs[name], E, a.site, name, res[name], out)


def plot(p, E, site, name, row, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = CENTRE[site]
    ex, ey = xy(E.longitude.values, E.latitude.values, c)
    fig, ax = plt.subplots(1, 6, figsize=(31, 5))
    ax[0].scatter(ex, ey, s=1, color="#ccc", lw=0)
    sc = ax[0].scatter(ex[p["ia"]], ey[p["ia"]], s=3, c=p["rms"], cmap="viridis_r", vmin=0, vmax=8, lw=0)
    fig.colorbar(sc, ax=ax[0], shrink=0.8, label="rms of series difference, mm")
    ax[0].set(aspect="equal", xlabel="m east of berth", ylabel="m north",
              title=f"{row['n_pairs']} same-pixel pairs (grey: all EGMS)")
    lim = np.percentile(np.abs(np.r_[p["va"], p["vb"]]), 99.5) * 1.1
    ax[1].hexbin(p["va"], p["vb"], gridsize=50, bins="log", cmap="Greys", extent=(-lim, lim, -lim, lim), mincnt=1)
    ax[1].plot([-lim, lim], [-lim, lim], "r--", lw=0.8)
    ax[1].set(aspect="equal", xlabel="EGMS rate, mm/yr", ylabel="SARvey rate, mm/yr (common datum)",
              title=f"r {row['v_r']:+.2f}, sigma {row['v_sigma_cr']:.2f} mm/yr")
    ax[2].hist(p["rms"], np.linspace(0, 15, 61), color="#0072B2")
    ax[2].set(xlabel="rms of series difference, mm", title=f"median {row['ts_rms_cr']:.2f} mm, {len(p['common'])} epochs")
    ax[3].hist(p["rr"], np.linspace(-0.5, 1, 61), color="#0072B2")
    ax[3].set(xlabel="correlation of the two series", title=f"median {row['ts_r']:.2f}")
    hl = np.nanpercentile(np.abs(np.r_[p["dhc"], p["hd"] - row["dh_offset"]]), 99) * 1.1
    ax[4].hexbin(p["dhc"], p["hd"] - row["dh_offset"], gridsize=50, bins="log", cmap="Greys",
                 extent=(-hl, hl, -hl, hl), mincnt=1)
    ax[4].plot([-hl, hl], [-hl, hl], "r--", lw=0.8)
    ax[4].set(aspect="equal", xlabel="SARvey height correction (-DEM error), m",
              ylabel=f"EGMS height - our DEM, m (offset {row['dh_offset']:+.1f} removed)",
              title=f"slope {row['dh_slope']:.2f}, |dh| <= 3 m: {100 * row['dh_within3']:.0f} %")
    adh = np.clip(np.abs(p["dh"]), 0, 40)
    ax[5].hexbin(adh, np.clip(p["rms"], 0, 15), gridsize=40, bins="log", cmap="Greys",
                 extent=(0, 40, 0, 15), mincnt=1)
    ax[5].set(xlabel="|dh|, scatterer height difference, m", ylabel="rms of series difference, mm",
              title=f"Spearman {row['rho_dh_rms']:+.2f}; rms {row['ts_rms_dh_le3']:.2f} (|dh|<=3) / "
                    f"{row['ts_rms_dh_gt10']:.2f} mm (>10 m)")
    fig.suptitle(f"{site}: SARvey {name} vs EGMS L2a 2020-2025, same radar pixel "
                 f"(SARvey put on EGMS datum by the per-epoch median pair difference)", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / f"compare_{site}_{name}.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
