"""Spatial standard deviation of a set of points on each acquisition date, and the
time-shift test of whether it is larger inside a time window.

    from spatial_sd import spatial_sd, shift_test
    dd, V, sd, dev, rsd, frac = spatial_sd(Y, dates)          # Y: points x dates, mm
    obs, p, n_shifts = shift_test(sd, (dd >= a0) & (dd <= b1))
"""
import numpy as np
import pandas as pd

OUT_K = 3.0   # outlier: residual beyond OUT_K robust SD of the residuals on that date


def detrend(Y, dates):
    """Residual of each point from its own least-squares straight line over the whole record (NaN kept)."""
    dd = pd.DatetimeIndex(dates)
    tt = (dd - dd[0]).days.to_numpy() / 365.25
    A = np.c_[np.ones_like(tt), tt]
    V = np.full_like(Y, np.nan)
    for i in range(len(Y)):
        ok = np.isfinite(Y[i])
        V[i] = Y[i] - A @ np.linalg.lstsq(A[ok], Y[i, ok], rcond=None)[0]
    return dd, V


def spatial_sd(Y, dates, ref="line", out_k=OUT_K):
    """Per-date spread over the points.

    ref = "line" (paper): the displacement is first detrended per point (detrend), so that points subsiding at
    different rates do not drift apart with time. Any other value: the displacement itself, first date dropped.
    Returns dd (dates), V (points x dates, the values the spread is taken over), sd (standard deviation over the
    points per date), dev (V minus its date median), rsd (robust SD of dev per date, 1.4826 MAD) and frac (share
    of points, in %, with |dev| > out_k * rsd; measured from the date median, so a shift common to all points,
    such as atmosphere, does not count)."""
    if ref == "line":
        dd, V = detrend(Y, dates)
    else:
        dd = pd.DatetimeIndex(dates[1:])
        V = Y[:, 1:]
    sd = np.nanstd(V, axis=0)
    dev = V - np.nanmedian(V, axis=0)
    rsd = 1.4826 * np.nanmedian(np.abs(dev), axis=0)
    frac = 100 * (np.abs(dev) > out_k * rsd).sum(0) / np.isfinite(V).sum(0)
    return dd, V, sd, dev, rsd, frac


def shift_test(s, inside):
    """Is the per-date series s larger inside the window than outside it?

    Statistic: mean of s over the dates inside the window minus the mean over the other dates. Null: the window
    shifted along the record by every whole number of acquisitions that keeps it in one piece (not wrapped around
    the ends). One-sided p = (shifts with a difference >= observed + 1) / (shifts + 1). The shift keeps the serial
    correlation of s, which a permutation of the dates would destroy.
    Returns observed difference, p, number of shifts."""
    s, inside = np.asarray(s, float), np.asarray(inside, bool)
    obs = s[inside].mean() - s[~inside].mean()
    shifts = [np.roll(inside, k) for k in range(1, len(s))]
    shifts = [m for m in shifts if not (m[0] and m[-1])]
    cs = np.array([s[m].mean() - s[~m].mean() for m in shifts])
    return obs, (np.sum(cs >= obs) + 1) / (len(cs) + 1), len(cs)
