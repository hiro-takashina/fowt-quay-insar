"""Locations used by every script in this repository.

Code lives in the numbered stage directories next to this file. Data does not: products, Sentinel-2
chips and EGMS extracts sit under DATA, which is ``$WES_DATA`` if set and ``<repo>/data`` otherwise.
DATA keeps the tier names of the working tree the code came from (01_raw_inputs, 04_raw_outputs,
05_processed_outputs), so a product path in a script reads the same here as in the paper notes.

Import it by walking up to the directory that contains this file:

    import sys
    from pathlib import Path
    for _p in Path(__file__).resolve().parents:
        if (_p / "paths.py").exists():
            sys.path.insert(0, str(_p))
            break
    from paths import RAW_OUTPUTS, BOXES

The Sentinel-1 stacks themselves (ISCE, MiaplPy, SARvey and StaMPS work directories) are reached
through WORK, ``$WES_WORK`` or /home/hiro/data: one directory holding isce_<stack>, miaplpy_<stack>,
sarvey_<stack>, stamps_<stack>, orbits, dem. See README, "Where the data lives".
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent
DATA = Path(os.environ.get("WES_DATA", REPO.parents[1] / "data"))   # <repository root>/data
WORK = Path(os.environ.get("WES_WORK", "/home/hiro/data"))
ROOT = DATA  # scripts build data paths as ROOT / "01_raw_inputs" / ...

# --- code -------------------------------------------------------------
SITES_DIR = REPO / "0_sites"
BOXES = SITES_DIR / "boxes"            # crop boxes, quay polygons, StaMPS reference circles
ASF_ISCE = REPO / "1_asf_isce2"
CROP_MIAPLPY = REPO / "2_crop_miaplpy"
SARVEY_EXEC = REPO / "3_sarvey"
SARVEY_CONFIG = SARVEY_EXEC / "config"
STAMPS_EXEC = REPO / "4_stamps"
STAMPS_SCRIPTS = STAMPS_EXEC / "scripts"
STAMPS_MATLAB = STAMPS_EXEC / "matlab"
STAMPS_CONFIG = STAMPS_EXEC / "config"
EGMS_CODE = REPO / "5_egms"
UTILS = REPO.parent
FIG_CODE = REPO / "7_figures"

# --- data tiers -------------------------------------------------------
RAW_INPUTS = DATA / "01_raw_inputs"
RAW_OUTPUTS = DATA / "04_raw_outputs"
PROC_OUTPUTS = DATA / "05_processed_outputs"
METADATA = RAW_INPUTS / "metadata"     # EGMS token.jwt, track tables (not in git)
S2_DIR = RAW_INPUTS / "data" / "s2"    # Sentinel-2 chips and sea masks
STAMPS_OUT = RAW_OUTPUTS / "stamps"
SARVEY_OUT = RAW_OUTPUTS / "sarvey"
LOGS = RAW_OUTPUTS / "logs"
FIGURES = PROC_OUTPUTS / "figures"     # every figure script writes here
CAMPAIGN = PROC_OUTPUTS / "campaign_monitoring"
PARAM_ASSESS = PROC_OUTPUTS / "parameter_assessment"
BENCHMARKS = PROC_OUTPUTS / "validation_benchmarks"
GIS_LAYERS = PROC_OUTPUTS / "gis" / "layers"
VIEWERS = PROC_OUTPUTS / "viewers"
# EGMS L2a extracts: the WORK copy when present, the DATA copy otherwise.
EGMS_DATA = WORK / "egms" if (WORK / "egms").is_dir() else BENCHMARKS / "egms" / "data"
