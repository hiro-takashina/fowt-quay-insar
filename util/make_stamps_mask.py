"""Write the StaMPS mask that keeps only the study area: uint8 on the full ISCE merged grid,
0 = keep, 1 = exclude. Rows and columns are inclusive (see the header of 2_stamps/<case>/stamps_parms_*.m).

    python make_stamps_mask.py <stack>/merged/geom_reference/lat.rdr.full r0 r1 c0 c1 INSAR_<ref>/aoi_mask.bin

then add a line "maskfile <path to aoi_mask.bin>" to INSAR_<ref>/input_file before mt_prep_isce.
"""
import sys

import numpy as np
from osgeo import gdal

grid, r0, r1, c0, c1, out = sys.argv[1], *map(int, sys.argv[2:6]), sys.argv[6]
ds = gdal.Open(grid)
mask = np.ones((ds.RasterYSize, ds.RasterXSize), np.uint8)
mask[r0:r1 + 1, c0:c1 + 1] = 0
mask.tofile(out)
print(f"{out}: {ds.RasterYSize} x {ds.RasterXSize}, {int((mask == 0).sum())} px kept")
