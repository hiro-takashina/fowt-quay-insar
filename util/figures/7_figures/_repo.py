"""Put this repository on sys.path for the figure scripts.

REPO is the repository root (paths.py). Appended to sys.path: the root, 0_sites (sites.py), 5_egms
(stamps_egms_compare, sarvey_egms_compare), util/ (backscatter, spatial_sd, quay_aoi) and
2_crop_miaplpy (make_aoi_mask). Modules in this folder take precedence because every script inserts
its own directory first.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if not (REPO / "paths.py").exists():
    raise SystemExit(f"paths.py not found in {REPO}")
for _d in (REPO, REPO / "0_sites", REPO / "5_egms", REPO.parent, REPO / "2_crop_miaplpy", REPO / "7_figures"):
    if str(_d) not in sys.path:
        sys.path.append(str(_d))
