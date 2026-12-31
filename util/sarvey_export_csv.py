"""Export a SARvey time series file to the CSV layout the notebook reads (same as 2_stamps/stamps_export.m).

    python sarvey_export_csv.py outputs_T132/p2_coh60_ts.h5 inputs_T132/ export_T132/

Writes ps_velocity.csv (lon, lat, height_m, vel_mm_yr, coherence), ps_timeseries.csv (lon, lat, height_m,
d_<date> in mm, DEM error removed) and ps_dates.csv. Positive is motion towards the satellite.
"""
import logging
import sys
from pathlib import Path

import numpy as np
import sarvey.utils as ut
from sarvey.objects import Points

ts_file, input_path, dest = sys.argv[1], sys.argv[2], Path(sys.argv[3])
dest.mkdir(parents=True, exist_ok=True)
obj = Points(file_path=ts_file, logger=logging.getLogger("export"))
obj.open(input_path=input_path)
vel, demerr, _, coherence, _, _ = ut.estimateParameters(obj=obj, ifg_space=False)

n = obj.phase.shape[1]
phase_m = obj.phase * obj.wavelength / (4 * np.pi)
pbase = np.asarray(obj.ifg_net_obj.pbase, dtype=np.float64)[:n]
topo = pbase[None, :] / (obj.slant_range * np.sin(obj.loc_inc))[:, None] * demerr[:, None]
defo_mm = (phase_m - topo) * 1000.0
dates = [str(d).replace("-", "")[:8] for d in obj.ifg_net_obj.dates][:n]
is_ref = np.all(phase_m == 0, axis=0)
lat, lon, hgt = obj.coord_lalo[:, 0], obj.coord_lalo[:, 1], obj.height

np.savetxt(dest / "ps_velocity.csv", np.column_stack([lon, lat, hgt, vel * 1000.0, coherence]), delimiter=",",
           comments="", header="lon,lat,height_m,vel_mm_yr,coherence", fmt=["%.7f", "%.7f", "%.2f", "%.4f", "%.4f"])
np.savetxt(dest / "ps_timeseries.csv", np.column_stack([lon, lat, hgt, defo_mm]), delimiter=",", comments="",
           header=",".join(["lon", "lat", "height_m"] + [f"d_{d}" for d in dates]),
           fmt=["%.7f", "%.7f", "%.2f"] + ["%.3f"] * n)
with open(dest / "ps_dates.csv", "w") as f:
    f.write("index,date,is_master\n")
    for i, d in enumerate(dates):
        f.write(f"{i + 1},{d[:4]}-{d[4:6]}-{d[6:]},{int(is_ref[i])}\n")
print(f"{dest}: {obj.num_points} points, {n} dates")
