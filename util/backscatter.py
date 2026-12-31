"""Backscatter of an area on each date of a coregistered SLC stack.

Input is a MiaplPy / MintPy "inputs" directory holding slcStack.h5 (dataset slc, dates in date) and
geometryRadar.h5 (latitude, longitude): the same cropped stack the SARvey run reads.

Per date: 10 log10 of the mean SLC power |slc|^2 over the area pixels, minus that date's reference. The
reference is a fixed set of pixels: those farther than excl_m from every pixel of the area (land and sea part,
so layover of tall objects stays out) whose temporal median is at or above the median of those pixels; per date
the median dB over that set. It removes the uncalibrated per-date gain of the SLCs (for example the S1A/S1C
step). Mean power, not mean dB, so that the few strong reflectors that steel structures, cranes and vessels add
carry the value. Pixels sit at their geocoded ground position; no layover shift, no speckle filter.

    from backscatter import area_backscatter
    dates, db, npx, info = area_backscatter(inputs_dir, zone, inside, water, excl_m=250)
"""
import numpy as np
import pandas as pd
from pyproj import Transformer


def area_backscatter(inputs_dir, zone, inside, water=None, excl_m=250.0):
    """inputs_dir: directory with slcStack.h5 and geometryRadar.h5.
    zone: UTM zone number. inside(x, y) -> bool array, the area (UTM). water(x, y) -> bool array of pixels to
    leave out of the area mean (optional). excl_m: reference pixels are kept this far from the area.
    Returns dates (DatetimeIndex), dB relative to the reference (one per date), number of area pixels, and
    info = dict(n_ref, ref, ref_whole_crop) with the per-date reference and, for comparison, the reference of
    the earlier rule (brighter half of the whole crop)."""
    import h5py
    from scipy.spatial import cKDTree
    with h5py.File(f"{inputs_dir}/geometryRadar.h5") as g:
        lat, lon = g["latitude"][()], g["longitude"][()]
    x, y = Transformer.from_crs("EPSG:4326", f"EPSG:326{zone}", always_xy=True).transform(lon.ravel(), lat.ravel())
    reg = np.asarray(inside(x, y), bool)
    m = reg & ~np.asarray(water(x, y), bool) if water is not None else reg
    far = cKDTree(np.c_[x[reg], y[reg]]).query(np.c_[x, y])[0] > excl_m
    with h5py.File(f"{inputs_dir}/slcStack.h5") as f:
        dates = pd.to_datetime([s_.decode() for s_ in f["date"][()]], format="%Y%m%d")
        pw = np.maximum(np.abs(f["slc"][()]).astype(np.float64), 1e-6) ** 2
    pw = pw.reshape(len(pw), -1)
    db = 10 * np.log10(pw)
    pm = np.median(db, axis=0)
    refpx = far & (pm >= np.median(pm[far]))
    ref = np.median(db[:, refpx], axis=1)
    old = np.median(db[:, pm >= np.median(pm)], axis=1)
    return (dates, 10 * np.log10(pw[:, m].mean(axis=1)) - ref, int(m.sum()),
            dict(n_ref=int(refpx.sum()), ref=ref, ref_whole_crop=old))
