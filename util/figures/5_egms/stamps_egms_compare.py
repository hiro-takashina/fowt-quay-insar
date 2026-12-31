#!/usr/bin/env python3
"""StaMPS runs against EGMS L2a 2020-2025 on the same radar pixel.

One row per StaMPS run (a sweep variant, exported as v-dso and v-do), scored
against the EGMS L2a 2020-2025 product of the same track and swath:
Ferrol T147 IW2 (bursts 0255/0256), PLN T132 IW3 (bursts 0252/0253).

Pairing (same pixel, one to one)
    StaMPS  ps<psver>.mat ij (az, rg) on the full-resolution merged ISCE grid.
            The ij convention is checked, not assumed: the offset (-1/0/+1)
            that puts ps.lonlat on the project's own lat.raw/lon.raw is used.
    EGMS    line/pixel of its own grid, a constant integer shift from ours,
            measured per input CSV (and per burst column if there is one):
            every EGMS point goes to our nearest geocoded pixel; azimuth is
            the modal row offset; range is the intercept of
            (our col - EGMS pixel) regressed on (EGMS height_wgs84 - our
            dem.raw), since a height error moves a point along range.
            Same method as ferrol_egms_radar_match.py, re-measured here.
            The shift is then confirmed on the first run: median series r
            must peak at it against +-1 px in each direction.
    Several EGMS points on one pixel (burst overlap): the one with the
    highest temporal_coherence is kept.

Epochs: dates both have, minus the StaMPS master (its column is the master
atmospheric screen, not displacement). PLN: EGMS 2025-04-01 has no T132
pass, so it is not in the stack and drops out here.

Reference (stated in every output, never silent)
    ring  (default) each product's series minus its per-point mean, then
          minus the per-epoch median of its OWN points 800-2000 m from the
          site centre (Ferrol berth; PLN outer mole corner with 400 m round
          the yard excluded), as in all earlier benchmark work. Needed
          because EGMS and StaMPS have different reference points.
    none  products as written. Velocities keep each product's own reference;
          series rms and r still remove each pair's mean difference (a datum
          offset, not a displacement).

Metrics per run
    n_ps, n_egms_aoi (EGMS points inside the StaMPS AOI box), n_pairs,
    coverage = n_pairs / n_egms_aoi, n_epochs
    velocity (least squares over the common epochs, mm/yr): bias (median
    StaMPS - EGMS), RMSE, robust sd (1.4826 MAD), Pearson r
    series: median over pairs of the rms difference (mm) and of the
    correlation, and the 90th percentile of the rms difference
    core_*: the same on the pixels paired in EVERY run of the site, so runs
    with different point sets are compared on identical scatterers.

Output (--out, default ./<site>/): sweep_<site>_<ref>.csv, and with --pairs
one pairs_<run>.csv per run.

Usage (WSL, env insar):
    python stamps_egms_compare.py --site ferrol_fene \
        --egms ../data/<egms csv> [--egms ...] \
        --runs /mnt/work/insar/05_stamps/bench_egms25/T147_egms25/*
A run argument is an export dir (ps_timeseries.csv + ps_summary.txt) or a
variant dir holding export_vdso/ and export_vdo/.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.spatial import cKDTree

for _p in Path(__file__).resolve().parents:
    if (_p / "paths.py").exists():
        sys.path.insert(0, str(_p))
        break
from paths import BENCHMARKS  # noqa: E402

SITES = {
    # centre, ring (m), excluded disc (centre, radius m) or None
    "ferrol_fene": dict(centre=(-8.33174, 43.45919), ring=(800.0, 2000.0), excl=None),
    "port_la_nouvelle": dict(centre=(3.0710, 43.0220), ring=(800.0, 2000.0),
                             excl=((3.064109, 43.017236), 400.0)),
}


class XY:
    def __init__(self, lon0, lat0):
        self.lon0, self.lat0 = lon0, lat0
        self.kx, self.ky = 111_320.0 * np.cos(np.radians(lat0)), 111_132.0

    def __call__(self, lon, lat):
        return (np.asarray(lon, float) - self.lon0) * self.kx, (np.asarray(lat, float) - self.lat0) * self.ky


# ---------------------------------------------------------------- inputs
def expand_runs(paths):
    runs = []
    for p in map(Path, paths):
        if (p / "ps_timeseries.csv").exists():
            if p.name == "export":
                name = p.parent.name
            elif p.name.startswith("export_"):
                name = f"{p.parent.name}/{p.name[7:]}"
            else:
                name = p.name
            runs.append((name, p))
        else:
            for ty in ("vdso", "vdo"):
                if (p / f"export_{ty}" / "ps_timeseries.csv").exists():
                    runs.append((f"{p.name}/{ty}", p / f"export_{ty}"))
    if not runs:
        raise SystemExit("no StaMPS exports found in --runs")
    return runs


def summary(exp: Path):
    s = (exp / "ps_summary.txt").read_text()
    get = lambda k: re.search(rf"^{k}\s*:\s*(.+)$", s, re.M).group(1).strip()
    return dict(project=get("project directory"), psver=int(get("psver")),
                master=get("master").replace("-", ""), vtype=re.search(r"ps_plot\('([^']+)'\)", s).group(1))


def load_mat(path, names):
    try:
        return sio.loadmat(path, variable_names=names)
    except NotImplementedError:                       # -v7.3
        import h5py
        with h5py.File(path) as f:
            return {n: f[n][()].T for n in names}


def load_stamps(exp: Path):
    sm = summary(exp)
    df = pd.read_csv(exp / "ps_timeseries.csv")
    dcols = [c for c in df.columns if c.startswith("d_") and c[2:] != sm["master"]]
    mat = exp / f"ps{sm['psver']}.mat"
    if not mat.exists():                               # product folder (collect_data.sh copies it there)
        mat = exp.parent / f"ps{sm['psver']}.mat"
    if not mat.exists():
        mat = Path(sm["project"]) / f"ps{sm['psver']}.mat"
    m = load_mat(mat, ["ij", "lonlat"])
    ij, ll = m["ij"].astype(np.int64), m["lonlat"].astype(float)
    lon, lat = df.lon.to_numpy(), df.lat.to_numpy()
    if len(ll) == len(df) and np.abs(ll[:, 0] - lon).max() < 1e-5 and np.abs(ll[:, 1] - lat).max() < 1e-5:
        j = np.arange(len(df))
    else:                                              # fall back to matching on coordinates
        key = lambda a, b: np.round(a, 5) * 1e6 + np.round(b, 5)
        idx = pd.Series(np.arange(len(ll)), index=key(ll[:, 0], ll[:, 1]))
        idx = idx[~idx.index.duplicated()]
        j = idx.reindex(key(lon, lat)).to_numpy()
        if np.isnan(j).any():
            raise SystemExit(f"{exp}: {np.isnan(j).sum()} export rows not found in {mat.name}")
        j = j.astype(int)
    return dict(sm=sm, lon=lon, lat=lat, az=ij[j, 1], rg=ij[j, 2],
                Y=df[dcols].to_numpy(np.float64), dates=[c[2:] for c in dcols])


class Grid:
    """The StaMPS project's full-resolution geometry, cropped to the AOI box."""

    def __init__(self, proj: Path, xy: XY):
        import json
        W = int((proj / "width.txt").read_text().split()[0])
        L = int((proj / "len.txt").read_text().split()[0])
        box = json.loads((proj / "aoi_mask.json").read_text())
        self.a0, self.a1 = box["azimuth_px"]
        self.r0, self.r1 = box["range_px"]
        sl = (slice(self.a0, self.a1 + 1), slice(self.r0, self.r1 + 1))
        rd = lambda n: np.asarray(np.memmap(proj / n, np.float32, "r", shape=(L, W))[sl], float)
        self.lon, self.lat, self.hgt = rd("lon.raw"), rd("lat.raw"), rd("dem.raw")
        self.gx, self.gy = xy(self.lon, self.lat)
        self.tree = cKDTree(np.column_stack([self.gx.ravel(), self.gy.ravel()]))

    def inside(self, az, rg):
        return (az >= self.a0) & (az <= self.a1) & (rg >= self.r0) & (rg <= self.r1)

    def lonlat_at(self, az, rg):
        a, r = az - self.a0, rg - self.r0
        ok = (a >= 0) & (a < self.lon.shape[0]) & (r >= 0) & (r < self.lon.shape[1])
        lo, la = np.full(az.shape, np.nan), np.full(az.shape, np.nan)
        lo[ok], la[ok] = self.lon[a[ok], r[ok]], self.lat[a[ok], r[ok]]
        return lo, la


def ij_offset(P, G: Grid, xy: XY):
    """Offset that puts StaMPS ij on the pixel whose lat/lon is ps.lonlat."""
    best = None
    for da in (-1, 0, 1):
        for dr in (-1, 0, 1):
            lo, la = G.lonlat_at(P["az"] + da, P["rg"] + dr)
            x0, y0 = xy(lo, la)
            x1, y1 = xy(P["lon"], P["lat"])
            d = np.nanmedian(np.hypot(x0 - x1, y0 - y1))
            if best is None or d < best[0]:
                best = (d, da, dr)
    return best


def egms_shift(E, G: Grid, xy: XY):
    ex, ey = xy(E.longitude.values, E.latitude.values)
    dist, k = G.tree.query(np.column_stack([ex, ey]))
    a, r = np.unravel_index(k, G.lon.shape)
    near = dist < 10
    if near.sum() < 20:
        raise SystemExit(f"only {near.sum()} EGMS points within 10 m of the StaMPS grid; wrong track or AOI?")
    daz = (a + G.a0 - E.line.values)[near]
    az = int(np.bincount(daz - daz.min()).argmax() + daz.min())
    # 2019-2023 CSVs call the ellipsoidal height height_wgs84, 2020-2025 ones height_ellipse
    h_ell = E["height_wgs84" if "height_wgs84" in E else "height_ellipse"].values
    dh = (h_ell - G.hgt[a, r])[near]
    dcol = (r + G.r0 - E.pixel.values)[near].astype(float)
    ok = np.isfinite(dh) & (np.abs(dh) < 100)
    slope, icpt = np.polyfit(dh[ok], dcol[ok], 1)
    return az, int(round(icpt)), dict(n_near=int(near.sum()), az_exact=float((daz == az).mean()),
                                      rg_intercept=float(icpt), rg_slope=float(slope),
                                      rg_raw_median=float(np.median(dcol)))


def load_egms(paths, G: Grid, xy: XY):
    parts, shifts = [], []
    for p in paths:
        E = pd.read_csv(p)
        gcol = next((c for c in E.columns if c.lower() in ("burst", "burst_id", "burstid")), None)
        groups = E.groupby(gcol) if gcol else [(None, E)]
        for g, Eg in groups:
            az, rg, info = egms_shift(Eg, G, xy)
            Eg = Eg.assign(row=Eg.line.values + az, col=Eg.pixel.values + rg)
            shifts.append(dict(file=Path(p).name, group=g, az_shift=az, rg_shift=rg, **info))
            parts.append(Eg)
    E = pd.concat(parts, ignore_index=True)
    dates = sorted({c for c in E.columns if c.isdigit() and len(c) == 8})
    E = E[G.inside(E.row.values, E["col"].values)]
    # A point must land on a pixel that is geocoded near it. In the 2020-2025
    # CSVs the burst-overlap points appear twice, the copy 1344 lines away in
    # the other burst's frame (Ferrol 0255/0256); this drops any such copy that
    # would fall inside the box on the wrong pixel, about 19 km out. Real
    # points sit up to tens of metres off our DEM-geocoded pixel (height
    # error moves them along range; a 30 m cut removed 500 genuine Ferrol
    # points), so the cut only catches gross misframing.
    glo, gla = G.lonlat_at(E.row.values, E["col"].values)
    gap = np.hypot(*(np.subtract(xy(glo, gla), xy(E.longitude.values, E.latitude.values))))
    n_far = int((gap > 200).sum())
    if n_far:
        print(f"dropped {n_far} EGMS points whose shifted pixel is > 200 m from them")
    E = E[gap <= 200]
    tc =E.temporal_coherence if "temporal_coherence" in E else pd.Series(0, index=E.index)
    E = E.assign(_tc=tc).sort_values("_tc", ascending=False)
    n_dup = int(E.duplicated(["row", "col"]).sum())
    E = E.drop_duplicates(["row", "col"]).reset_index(drop=True)
    return E, dates, pd.DataFrame(shifts), n_dup


# ---------------------------------------------------------------- scoring
def years(dates):
    t = pd.to_datetime(dates, format="%Y%m%d")
    return ((t - t[0]).days / 365.25).to_numpy()


def ring_reference(Y, x, y, site, xy):
    d0 = np.hypot(x, y)
    ring = (d0 >= site["ring"][0]) & (d0 <= site["ring"][1]) & np.isfinite(Y).all(1)
    if site["excl"]:
        (lo, la), rad = site["excl"]
        cx, cy = xy(lo, la)
        ring &= np.hypot(x - cx, y - cy) > rad
    if ring.sum() < 20:
        raise SystemExit(f"only {ring.sum()} ring points; cannot reference")
    Yd = Y - np.nanmean(Y, 1, keepdims=True)
    return Yd - np.median(Yd[ring], 0)[None, :], int(ring.sum())


def pair_metrics(A, B, ty):
    va, vb = np.polyfit(ty, A.T, 1)[0], np.polyfit(ty, B.T, 1)[0]
    d = (B - A) - (B - A).mean(1, keepdims=True)
    rms = np.sqrt((d ** 2).mean(1))
    Ac, Bc = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
    r = (Ac * Bc).sum(1) / np.sqrt((Ac ** 2).sum(1) * (Bc ** 2).sum(1))
    return va, vb, rms, r


def stats(va, vb, rms, r, prefix=""):
    if len(va) < 3:
        return {f"{prefix}n": len(va)}
    dv = vb - va
    return {f"{prefix}n": len(va),
            f"{prefix}v_bias": np.median(dv), f"{prefix}v_rmse": np.sqrt(np.mean(dv ** 2)),
            f"{prefix}v_rsd": 1.4826 * np.median(np.abs(dv - np.median(dv))),
            f"{prefix}v_r": np.corrcoef(va, vb)[0, 1],
            f"{prefix}ts_rms_med": np.median(rms), f"{prefix}ts_rms_p90": np.percentile(rms, 90),
            f"{prefix}ts_r_med": np.median(r)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, choices=sorted(SITES))
    ap.add_argument("--egms", nargs="+", required=True, help="EGMS L2a CSV(s) with line, pixel, date columns")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--geom", type=Path, help="StaMPS project with lat/lon/dem.raw (default: first run's project)")
    ap.add_argument("--reference", choices=("ring", "none"), default="ring")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--pairs", action="store_true", help="also write one pairs CSV per run")
    a = ap.parse_args(argv)

    site = SITES[a.site]
    xy = XY(*site["centre"])
    out = a.out or BENCHMARKS / "egms" / "stamps_2020-2025" / a.site
    out.mkdir(parents=True, exist_ok=True)

    runs = expand_runs(a.runs)
    P0 = load_stamps(runs[0][1])
    G = Grid(a.geom or Path(P0["sm"]["project"]), xy)
    E, edates, shifts, n_dup = load_egms(a.egms, G, xy)
    print(f"reference: {a.reference}  ({'ring-referenced, per-point mean removed' if a.reference == 'ring' else 'as written'})")
    print(f"EGMS: {len(E)} points in the AOI box after {n_dup} same-pixel duplicates dropped; {len(edates)} epochs")
    print(shifts.to_string(index=False))
    shifts.to_csv(out / f"egms_shift_{a.site}.csv", index=False)
    ex, ey = xy(E.longitude.values, E.latitude.values)
    Ye_all = E[edates].to_numpy(np.float64)
    ekey = E.row.to_numpy(np.int64) * 100_000 + E["col"].to_numpy(np.int64)
    eps = (E.mp_type.values == 0) if "mp_type" in E else np.zeros(len(E), bool)

    def match(P, dshift=(0, 0), off=(0, 0)):
        common = [d for d in P["dates"] if d in set(edates)]
        A = Ye_all[:, [edates.index(d) for d in common]]
        B = P["Y"][:, [P["dates"].index(d) for d in common]]
        if a.reference == "ring":
            A, nra = ring_reference(A, ex, ey, site, xy)
            B, nrb = ring_reference(B, *xy(P["lon"], P["lat"]), site, xy)
        else:
            nra = nrb = 0
        pk = pd.Series(np.arange(len(P["az"])),
                       index=(P["az"] + off[0]).astype(np.int64) * 100_000 + (P["rg"] + off[1]))
        pk = pk[~pk.index.duplicated()]
        jb = pk.reindex(ekey + dshift[0] * 100_000 + dshift[1]).to_numpy()
        hit = np.isfinite(jb) & np.isfinite(A).all(1)
        ia, ib = np.where(hit)[0], jb[hit].astype(int)
        ok = np.isfinite(B[ib]).all(1)
        return common, A, B, ia[ok], ib[ok], nra, nrb

    off = ij_offset(P0, G, xy)
    print(f"StaMPS ij offset: az {off[1]:+d}, rg {off[2]:+d} (median {off[0]:.2f} m from ps.lonlat)")
    off = off[1:]

    # confirm the EGMS shift on the first run: r must peak at (0, 0)
    chk = {}
    for s in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]:
        common, A, B, ia, ib, *_ = match(P0, s, off)
        chk[s] = (np.median(pair_metrics(A[ia], B[ib], years(common))[3]) if len(ia) > 10 else np.nan, len(ia))
    print("shift check (median series r, pairs) at +0/+-1 px:",
          "  ".join(f"{k}: {v[0]:.2f}/{v[1]}" for k, v in chk.items()))
    if not all(chk[(0, 0)][0] >= v[0] for v in chk.values() if np.isfinite(v[0])):
        print("WARNING: series r does not peak at the measured shift -- check the pairing before using these numbers")

    rows, matched = [], {}
    for name, exp in runs:
        P = P0 if exp == runs[0][1] else load_stamps(exp)
        common, A, B, ia, ib, nra, nrb = match(P, (0, 0), off)
        ty = years(common)
        va, vb, rms, r = pair_metrics(A[ia], B[ib], ty)
        matched[name] = dict(keys=ekey[ia], va=va, vb=vb, rms=rms, r=r)
        row = dict(run=name, series=P["sm"]["vtype"], reference=a.reference, master=P["sm"]["master"],
                   n_ps=len(P["az"]), n_egms_aoi=len(E), n_epochs=len(common), ring_egms=nra, ring_stamps=nrb)
        row.update(stats(va, vb, rms, r))
        row["coverage"] = row["n"] / len(E)
        row["n_pairs_egms_ps"] = int(eps[ia].sum())
        rows.append(row)
        print(f"{name:28s} PS {len(P['az']):6d}  pairs {len(ia):5d}  v_rmse {row.get('v_rmse', np.nan):.2f}  "
              f"v_bias {row.get('v_bias', np.nan):+.2f}  v_r {row.get('v_r', np.nan):.2f}  "
              f"ts_rms {row.get('ts_rms_med', np.nan):.2f}  ts_r {row.get('ts_r_med', np.nan):.2f}")
        if a.pairs:
            pd.DataFrame(dict(egms_pid=E.pid.values[ia], row=E.row.values[ia], col=E["col"].values[ia],
                              egms_class=np.where(eps[ia], "PS", "DS"), lon=E.longitude.values[ia],
                              lat=E.latitude.values[ia], v_egms=va, v_stamps=vb, rms_diff_mm=rms, r_series=r)
                         ).to_csv(out / f"pairs_{name.replace('/', '_')}_{a.reference}.csv", index=False)

    core = set.intersection(*(set(m["keys"]) for m in matched.values()))
    for row in rows:
        m = matched[row["run"]]
        s = np.isin(m["keys"], list(core))
        row.update(stats(m["va"][s], m["vb"][s], m["rms"][s], m["r"][s], prefix="core_"))
    T = pd.DataFrame(rows)
    f = out / f"sweep_{a.site}_{a.reference}.csv"
    T.to_csv(f, index=False, float_format="%.4f")
    print(f"core set: {len(core)} pixels paired in all {len(rows)} runs")
    print(f"wrote {f}")


if __name__ == "__main__":
    raise SystemExit(main())
