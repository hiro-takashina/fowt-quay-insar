"""Unwrapping-error screen of a displacement time series, and NaN-aware rate and correlation.

Used by the paper figures benchmark (benchmark25_port) and asm_stamps_sarvey
(assembly_stamps_vs_sarvey_r_map / _class) since 2026-11-25 (user: masked version).

bad_epochs: on each point's own series (never the other chain, so a comparison is not forced to
agree): remove a robust trend (median of the lag-5..20 slopes), take the 15-date running median
of the detrended series, and flag a date whose residual exceeds half a phase cycle
(lambda/4 = 13.9 mm of LOS for Sentinel-1). Between consecutive 6/12-day dates a larger jump is
ambiguous by construction. Flagged dates are set to NaN and left out of r and of the rate.
Effect on the paper numbers: scratchpad studies uw_mask.py / uw_preview.py (session 32b0e5f5).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as swv

H = 0.05546576 / 2 * 1000.0     # mm of LOS per phase cycle
W = 15                          # running-median window, dates


def years(dates):
    t = pd.to_datetime(list(dates), format="%Y%m%d")
    return ((t - t[0]).days / 365.25).to_numpy()


def bad_epochs(Y, t):
    Y = np.asarray(Y, float)
    sl = [(Y[:, L:] - Y[:, :-L]) / (t[L:] - t[:-L]) for L in range(5, 21)]
    slope = np.nanmedian(np.concatenate(sl, axis=1), axis=1)
    Yd = Y - slope[:, None] * t[None, :]
    P = np.pad(Yd, ((0, 0), (W // 2, W // 2)), constant_values=np.nan)
    R = Yd - np.nanmedian(swv(P, W, axis=1), axis=2)
    return np.abs(R) > H / 2


def mask(Y, dates):
    """Y with the flagged dates set to NaN, and the flag array."""
    Y = np.asarray(Y, float)
    B = bad_epochs(Y, years(dates))
    return np.where(B, np.nan, Y), B


def rate(Y, t):
    """Least-squares rate of [t - mean(t), 1] per row; NaN dates skipped (rows need > 5 dates)."""
    Y = np.asarray(Y, float)
    out = np.full(len(Y), np.nan)
    ok = np.isfinite(Y)
    full = ok.all(1)
    A = np.c_[t - t.mean(), np.ones_like(t)]
    if full.any():
        out[full] = np.linalg.lstsq(A, Y[full].T, rcond=None)[0][0]
    for i in np.flatnonzero(~full):
        m = ok[i]
        if m.sum() > 5:
            out[i] = np.linalg.lstsq(A[m], Y[i, m], rcond=None)[0][0]
    return out


def r_rows(A, B):
    """Pearson r per row over the dates finite in both."""
    m = np.isfinite(A) & np.isfinite(B)
    A = np.where(m, A, np.nan)
    B = np.where(m, B, np.nan)
    Ac = A - np.nanmean(A, 1, keepdims=True)
    Bc = B - np.nanmean(B, 1, keepdims=True)
    return np.nansum(Ac * Bc, 1) / np.sqrt(np.nansum(Ac ** 2, 1) * np.nansum(Bc ** 2, 1))


def masked_velocity_table(ts_csv):
    """lon, lat, vel_mm_yr refitted on the masked series of an exported ps_timeseries.csv."""
    T = pd.read_csv(ts_csv)
    dc = [c for c in T.columns if c.startswith("d_")]
    dates = [c[2:] for c in dc]
    Ym, _ = mask(T[dc].to_numpy(float), dates)
    v = rate(Ym, years(dates))
    k = np.isfinite(v)
    return pd.DataFrame(dict(lon=T.lon.to_numpy()[k], lat=T.lat.to_numpy()[k], vel_mm_yr=v[k]))
