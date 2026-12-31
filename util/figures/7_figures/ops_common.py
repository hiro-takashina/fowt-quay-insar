"""Is there any trace of the assembly operations in the displacement results? (v2)

v1 scored points by amplitude brightening within 150 m. That classified the
breakwaters as control (speckle alone breaks a 3 dB bar on land) and centred
"active" on single bright cells, not on the assembly quay. v2 uses the zones
the repo already defines instead.

Original v1 notes follow.

Where the operations are is taken from the data, not from a polygon: every PS
point is scored by how much the backscatter within 150 m of it brightened
between the quiet window (2025-01..05, basin empty in S2) and the campaigns
(2025-06..2026-01). 150 m absorbs the layover shift of a tall crane or tower.
Points next to >= 10 dB of brightening are "active"; points with < 3 dB within
300 m are "control". Everything else is left out.

Two kinds of trace are tested:

  value    the displacement itself: a step or a slope change at the onset,
           from d = a + b t + s H(t-t0) + c (t-t0) H(t-t0)
  quality  the epoch-to-epoch scatter of the series, which moving steel and
           partial decorrelation would raise without any ground motion

Significance is field-level, never per point (neighbouring points share their
errors). The onset date t0 is scanned across the whole stack, and the real
onsets are ranked against every other date: a response to the campaigns has to
stand out at 2025-06-01 or 2025-09-06 and nowhere else.
"""
import os, re, h5py, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.spatial import cKDTree

SP = os.path.dirname(os.path.abspath(__file__))
D = os.environ.get("WES_WORK", "/home/hiro/data")   # stack work directories, see paths.WORK
QLON, QLAT = 3.0710, 43.0220
MLAT, MLON = 111_132.0, 111_320.0 * np.cos(np.radians(QLAT))
LAMBDA_MM = 55.466
HALF, CELL = 1500.0, 20.0
NB = int(2 * HALF / CELL)
LON0, LAT0 = QLON - HALF / MLON, QLAT - HALF / MLAT
QUIET = ("20250101", "20250531")
CAMP = ("20250601", "20260131")
ONSETS = {"EFGL": "20250601", "EolMed": "20250906"}
DEAD = {"20250501"}                       # total decorrelation, see memory
ACT_DB, CTRL_DB, R_ACT, R_CTRL = 10.0, 3.0, 150.0, 300.0

INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#dcdcdc"
C_ACT, C_CTRL, C_AMP = "#D55E00", "#0072B2", "#009E73"


def xy(lon, lat):
    return (np.asarray(lon) - QLON) * MLON, (np.asarray(lat) - QLAT) * MLAT


# ---------------------------------------------------------------- amplitude
def amp_track(w):
    """Per-epoch dB on a 20 m grid, normalised by a far land reference."""
    with h5py.File(f"{w}/inputs/geometryRadar.h5") as f:
        glat, glon = f["latitude"][()], f["longitude"][()]
    gx, gy = xy(glon, glat)
    bi = ((gx + HALF) / CELL).astype(int)
    bj = ((gy + HALF) / CELL).astype(int)
    inb = (bi >= 0) & (bi < NB) & (bj >= 0) & (bj < NB)
    ri, rj = np.where(inb)
    cell = (bj[ri, rj] * NB + bi[ri, rj]).astype(np.int64)
    d = np.hypot(gx, gy)
    si, sj = np.where((d >= 1600) & (d <= 2600))
    if si.size > 15000:
        k = np.linspace(0, si.size - 1, 15000).astype(int)
        si, sj = si[k], sj[k]
    with h5py.File(f"{w}/inputs/slcStack.h5") as f:
        dates = [x.decode() for x in f["date"][()]]
        slc = f["slc"]
        cnt = np.bincount(cell, minlength=NB * NB).astype(np.float64)
        out = np.full((len(dates), NB * NB), np.nan, np.float32)
        rall = np.empty((len(dates), si.size), np.float32)
        for k in range(len(dates)):
            a = np.abs(slc[k])
            pw = np.maximum(a[ri, rj], 1e-6).astype(np.float64) ** 2
            s = np.bincount(cell, weights=pw, minlength=NB * NB)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[k] = np.where(cnt > 0, 10 * np.log10(s / np.maximum(cnt, 1)), np.nan)
            rall[k] = 20 * np.log10(np.maximum(a[si, sj], 1e-6))
    pm = np.median(rall, axis=0)
    ref = np.median(rall[:, pm >= np.median(pm)], axis=1)
    rel = out - ref[:, None]
    dd = np.array(dates)
    q = (dd >= QUIET[0]) & (dd <= QUIET[1]) & ~np.isin(dd, list(DEAD))
    c = (dd >= CAMP[0]) & (dd <= CAMP[1])
    bright = np.nanmedian(rel[c], axis=0) - np.nanmedian(rel[q], axis=0)
    print("  %-14s %d dates (%d quiet, %d campaign); brightening max %.1f dB, "
          "%d cells >= %.0f dB" % (os.path.basename(w), len(dates), q.sum(), c.sum(),
                                   np.nanmax(bright), (bright >= ACT_DB).sum(), ACT_DB))
    cx = (np.arange(NB) + 0.5) * CELL - HALF
    CX, CY = np.meshgrid(cx, cx)
    return {"dates": dates, "rel": rel, "bright": bright.reshape(NB, NB),
            "cx": CX.ravel(), "cy": CY.ravel()}


def local_max(A, px, py, r):
    """Largest brightening within r metres of each point."""
    tree = cKDTree(np.column_stack([A["cx"], A["cy"]]))
    b = A["bright"].ravel()
    out = np.full(len(px), np.nan)
    for i, nb in enumerate(tree.query_ball_point(np.column_stack([px, py]), r)):
        if nb:
            v = b[nb]
            out[i] = np.nanmax(v) if np.isfinite(v).any() else np.nan
    return out


# ---------------------------------------------------------------- PS points
def load_stamps(base):
    df = pd.read_csv(f"{base}/results_vdo/ps_timeseries.csv")
    dc = [c for c in df.columns if c.startswith("d_")]
    return df.lon.to_numpy(), df.lat.to_numpy(), df[dc].to_numpy(np.float32), [c[2:] for c in dc]


def load_sarvey(d, epsg="EPSG:32631", p2="coh60"):
    from pyproj import Transformer
    tr = Transformer.from_crs(epsg, "EPSG:4326", always_xy=True)
    with h5py.File(f"{d}/p2_{p2}_ts.h5") as h:
        cxy, ph = h["coord_xy"][()], h["phase"][()]
    with h5py.File(f"{d}/coordinates_utm.h5") as h:
        utm = h["coord_utm"][()]
    with h5py.File(f"{d}/ifg_network.h5") as h:
        dts = [x.decode() if isinstance(x, bytes) else str(x) for x in h["dates"][()]]
    r, c = cxy[:, 0].astype(int), cxy[:, 1].astype(int)
    ok = (r >= 0) & (r < utm.shape[1]) & (c >= 0) & (c < utm.shape[2])
    e, n = utm[0][r[ok], c[ok]], utm[1][r[ok], c[ok]]
    if np.nanmedian(e) > 1e6 and np.nanmedian(n) < 1e6:
        e, n = n, e
    lon, lat = tr.transform(e, n)
    # +phase: positive towards the satellite, matched to StaMPS empirically
    return lon, lat, (ph[ok] * LAMBDA_MM / (4 * np.pi)).astype(np.float32), \
        [x.replace("-", "") for x in dts]


def load_stamps_csv(csv):
    df = pd.read_csv(csv)
    dc = [c for c in df.columns if c.startswith("d_")]
    summ = open(os.path.join(os.path.dirname(csv), "ps_summary.txt")).read()
    m = re.search(r"master\s*:\s*(\d{4})-(\d\d)-(\d\d)", summ)
    master = "".join(m.groups()) if m else None
    # the master column of these exports is the master atmospheric screen
    dc = [c for c in dc if c[2:] != master]
    return df.lon.to_numpy(), df.lat.to_numpy(), df[dc].to_numpy(np.float32), [c[2:] for c in dc]


CASES = [("C1 StaMPS T132 v-do", "T132", lambda: load_stamps(f"{D}/stamps_T132_no0501")),
         ("A2 SARvey T132",      "T132", lambda: load_sarvey(f"{D}/sarvey_T132_useps_coh60")),
         ("B1 StaMPS T37 v-do",  "T37",  lambda: load_stamps(f"{D}/stamps_T37")),
         ("B1 SARvey T37",       "T37",  lambda: load_sarvey(f"{D}/sarvey_T37_useps_coh60"))]


def years(dates):
    t = pd.to_datetime(dates, format="%Y%m%d")
    return t, ((t - t[0]).days / 365.25).to_numpy()


def onset_fit(ty, Y, t0y):
    """Step s and slope change c at t0 for every point at once (OLS)."""
    H = (ty >= t0y).astype(float)
    X = np.column_stack([np.ones_like(ty), ty, H, (ty - t0y) * H])
    coef, *_ = np.linalg.lstsq(X, Y.T, rcond=None)
    return coef[2], coef[3]


def noise_ratio(Y, before, after):
    """log ratio of first-difference scatter after vs before, per point."""
    dY = np.diff(Y, axis=1)
    b, a = before[1:] & before[:-1], after[1:] & after[:-1]
    sb = np.std(dY[:, b], axis=1)
    sa = np.std(dY[:, a], axis=1)
    return np.log(np.maximum(sa, 1e-3) / np.maximum(sb, 1e-3))




MIN_SIDE = 10


def point_amp(stack, lon, lat, dates):
    """dB of each point's own pixel at each epoch (nearest radar pixel)."""
    with h5py.File(f"{stack}/inputs/geometryRadar.h5") as f:
        glat, glon = f["latitude"][()], f["longitude"][()]
    gx, gy = xy(glon.ravel(), glat.ravel())
    near = np.hypot(gx, gy) < 2600
    idx = np.where(near)[0]
    tree = cKDTree(np.column_stack([gx[idx], gy[idx]]))
    px, py = xy(lon, lat)
    _, k = tree.query(np.column_stack([px, py]))
    flat = idx[k]
    W = glat.shape[1]
    ri, rj = flat // W, flat % W
    with h5py.File(f"{stack}/inputs/slcStack.h5") as f:
        sd = [x.decode() for x in f["date"][()]]
        row = {d: i for i, d in enumerate(sd)}
        slc = f["slc"]
        out = np.empty((len(lon), len(dates)), np.float32)
        for j, d in enumerate(dates):
            a = np.abs(slc[row[d]])
            out[:, j] = 20 * np.log10(np.maximum(a[ri, rj], 1e-6))
    return out


def noise_cp(dY):
    """Best noise-drop split per point: log(rms before / rms after) and index."""
    n = dY.shape[1]
    c2 = np.cumsum(dY.astype(np.float64) ** 2, axis=1)
    tot = c2[:, -1:]
    k = np.arange(MIN_SIDE, n - MIN_SIDE)
    before = np.sqrt(c2[:, k - 1] / k)
    after = np.sqrt((tot - c2[:, k - 1]) / (n - k))
    lr = np.log(np.maximum(before, 1e-3) / np.maximum(after, 1e-3))
    j = np.argmax(lr, axis=1)
    return lr[np.arange(len(j)), j], k[j] + 1            # +1: diff index -> epoch


def amp_cp(A):
    """Best upward backscatter step per point as a t statistic, and index."""
    n = A.shape[1]
    c1 = np.cumsum(A.astype(np.float64), axis=1)
    c2 = np.cumsum(A.astype(np.float64) ** 2, axis=1)
    k = np.arange(MIN_SIDE, n - MIN_SIDE)
    m1 = c1[:, k - 1] / k
    m2 = (c1[:, -1:] - c1[:, k - 1]) / (n - k)
    v1 = c2[:, k - 1] / k - m1 ** 2
    v2 = (c2[:, -1:] - c2[:, k - 1]) / (n - k) - m2 ** 2
    t = (m2 - m1) / np.sqrt(np.maximum(v1 / k + v2 / (n - k), 1e-6))
    j = np.argmax(t, axis=1)
    return t[np.arange(len(j)), j], k[j], (m2 - m1)[np.arange(len(j)), j]


