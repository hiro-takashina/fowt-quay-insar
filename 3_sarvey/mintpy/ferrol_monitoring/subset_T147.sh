# MintPy subset to the 125 x 500 px study area, ferrol T147:
# rows 313-437 and columns 15522-16021 of the full ISCE grid (inclusive).
# subset.py counts from the MiaplPy window, so subtract its origin (SUBSET_YMIN, SUBSET_XMIN
# in the attributes of the MiaplPy inputs/geometryRadar.h5). inputs_crop/ becomes SARvey's inputs_<trk>/.
Y0=$(info.py inputs/geometryRadar.h5 --compact | awk '/^SUBSET_YMIN/{print $2}')
X0=$(info.py inputs/geometryRadar.h5 --compact | awk '/^SUBSET_XMIN/{print $2}')
SUB="--sub-y $((313 - Y0)) $((438 - Y0)) --sub-x $((15522 - X0)) $((16022 - X0))"
subset.py inputs/slcStack.h5     $SUB -o inputs_crop/slcStack.h5
subset.py inputs/geometryRadar.h5 $SUB -o inputs_crop/geometryRadar.h5
subset.py maskPS.h5              $SUB -o inputs_crop/maskPS.h5
# inverted/phase_series.h5 is cut to the same window by slicing its last two axes (subset.py does
# not handle it): inputs_crop/inverted/phase_series.h5
