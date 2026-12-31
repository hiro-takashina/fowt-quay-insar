"""Which products the paper figures read: the 4 km paper products (default) or the 125 x 500 px crop products.

    WES_PRODUCTS=crop python <figure script>.py

crop (2026-12-01, user: "can you also start switching figure to original draft with AOI changes?"):
  StaMPS  04_raw_outputs/stamps/<site>_<trk>_asm_px125x500/export_vd   (paper StaMPS settings on the 125 x 500 px
          crop; unwrap_grid_size the largest whole metre passing check_unwrap_grid where 50 m fails, see
          unwrap_grid.txt next to each product)
  SARvey  04_raw_outputs/sarvey/<trk>_asm_pub25_crop125_dam_apsoff_p90_net3_pl   (case G: crop by MintPy subset.py,
          phase linking on with num_siblings 20 and use_ps false, sb network with 3 interferograms per date and
          max_tbase 100 d, coherence_p1 0.9 on a 100 m grid, coherence_p2 0.6, APS filtering off; 2026-12-02, user:
          "Rerun with APS off". Was case F, crop125_dam_apson_p90_net3_pl, identical except APS filtering on)
Every figure written in crop mode carries SUFFIX ("_crop125") in its file name, so the paper figures are never
overwritten by a crop run. Default (unset or "4km"): the paper products and no suffix.

crop_ref (2026-12-01, WES: StaMPS on a stable-ground reference matching SARvey's histogram-peak rule): as crop, but
  StaMPS reads export_vd_ref (same v-d export, referenced to a 150 m circle on town / port land chosen by
  05_processed_outputs/parameter_assessment/px125x500/stamps_ref_area.py instead of the mean of all PS; see
  reference_area.txt in each product). SUFFIX "_crop125_ref". This is the crop set for the paper figures (user,
  2026-12-01: "use the ref version for the paper figures"; files keep the _crop125_ref names until approved).
In both crop modes the map figures draw each stack's 125 x 500 px box (draw_stack_box; user, 2026-12-01: "add box
same as other figure", "box of the stack"): the quadrilateral of the four corner pixels, as in the study-area figure,
thin dashed black as in the benchmark maps. Each map panel's extent is then the bounding rectangle of its stack box, so
the box is centred and its four corners touch the four panel edges, as in benchmark25_points_map.frame_bounds (fit_to_stack_box; user,
2026-12-01: "center box with corner attaching to the plot box", "same for other plots"). PLN uses the wider
2025-10-30 Sentinel-2 chip (port_la_nouvelle/, same date as the paper frame) because the boxes reach ~100 m past the
paper frame (port_frame).
"""
import os
from pathlib import Path

import _repo  # noqa: F401  (puts the repository on sys.path)
from paths import RAW_OUTPUTS, SARVEY_CONFIG

MODE = os.environ.get("WES_PRODUCTS", "4km")
assert MODE in ("4km", "crop", "crop_ref"), MODE
CROP = MODE.startswith("crop")
REF = MODE == "crop_ref"
SUFFIX = {"crop": "_crop125", "crop_ref": "_crop125_ref"}.get(MODE, "")
SARVEY_RUN_CROP = "crop125_dam_apsoff_p90_net3_pl"   # was crop125_dam_apson_p90_net3_pl until 2026-12-02
STAMPS_RUN_CROP = "asm_px125x500"
# WES_FERROL_STACK=asmx (2026-12-04, monitoring window = operation window +/- 5 months): the Ferrol tracks read the
# extended stacks (2019-01-15 .. 2020-10-31, isce_T147_asmx / isce_T125_asmx, ferrol_asmx_chain.sh) instead of
# the _asm ones (to 2020-05-28). Crop modes only. Default asmx since 2026-12-05 (user: "Apply and push", Overleaf
# fab10b2); WES_FERROL_STACK=asm gives the old stacks, with the suffix _fasm.
FERROL_STACK = os.environ.get("WES_FERROL_STACK", "asmx")
assert FERROL_STACK in ("asm", "asmx"), FERROL_STACK
if CROP and FERROL_STACK == "asm":
    SUFFIX += "_fasm"


def stack_of(trk):
    """asm | asmx: which assembly stack a track reads (asmx only for Ferrol in crop modes)."""
    return FERROL_STACK if CROP and trk.split("_")[0] in ("T147", "T125") else "asm"


def stamps_asm(site, trk, export="export_vd"):
    """StaMPS export dir of an assembly stack; site = pln | ferrol."""
    if REF and export == "export_vd":
        export = "export_vd_ref"
    run = STAMPS_RUN_CROP.replace("asm", stack_of(trk), 1) if CROP else "asm_bench"
    return RAW_OUTPUTS / "stamps" / f"{site}_{trk}_{run}" / export


def sarvey_asm(trk):
    """SARvey export dir of an assembly stack."""
    return RAW_OUTPUTS / "sarvey" / f"{trk}_{stack_of(trk)}_pub25_{SARVEY_RUN_CROP if CROP else 'sb'}"


def sarvey_asm_config(site, trk):
    """SARvey config of an assembly stack; site = pln | ferrol."""
    return Path(SARVEY_CONFIG) / (f"config_pub25_{SARVEY_RUN_CROP}_{site}_{trk}_{stack_of(trk)}.json" if CROP
                                  else f"config_pub25_sb_{site}_{trk}_asm.json")


_BOXES = None


def stack_box_lonlat(trk):
    """Closed lon/lat ring of the 125 x 500 px box of an assembly stack (T132 | T37 | T147 | T125): the four corner
    pixels geocoded at one height (px125x500/px125x500_asm_outlines_h0.json, asm_outlines_h0.py), so every box is a
    rectangle (user, 2026-12-02: "why aren't the box rectangular"). Was the DEM-geocoded corners of
    aoi1k/px125x500_outlines.json, which bend with the Ferrol terrain (86-94 deg corners)."""
    global _BOXES
    if _BOXES is None:
        import json
        from paths import BOXES
        _BOXES = json.loads((Path(BOXES) / "px125x500_asm_outlines_h0.json").read_text())
    import numpy as np
    key = trk.split("_")[0] + ("_asmx" if stack_of(trk) == "asmx" else "")
    return np.asarray(_BOXES[key]["corners_h0"])


def draw_stack_box(ax, trk, zone):
    """Draw the stack's crop box on a UTM map axis (crop modes only)."""
    if not CROP:
        return
    from pyproj import Transformer
    ring = stack_box_lonlat(trk)
    x, y = Transformer.from_crs("EPSG:4326", f"EPSG:326{zone}", always_xy=True).transform(ring[:, 0], ring[:, 1])
    ax.plot(x, y, c="k", lw=0.6, ls="--", zorder=5)


def port_frame(name, frame):
    """Background chip of a port: in crop modes PLN takes the wider same-date chip covering both stack boxes."""
    if CROP and name == "Port-la-Nouvelle":
        from paths import ROOT
        return Path(ROOT) / "01_raw_inputs" / "data" / "s2" / "port_la_nouvelle" / "2025-10-30_TCI.tif"
    return frame


def stack_box_extent(trk, zone):
    """UTM extent (x0, x1, y0, y1) = bounding rectangle of the stack box (its four corners on the four edges)."""
    import numpy as np
    from pyproj import Transformer
    ring = stack_box_lonlat(trk)
    x, y = Transformer.from_crs("EPSG:4326", f"EPSG:326{zone}", always_xy=True).transform(ring[:, 0], ring[:, 1])
    return float(np.min(x)), float(np.max(x)), float(np.min(y)), float(np.max(y))


def fit_to_stack_box(ax, trk, zone):
    """Centre a map panel on the stack box, corners touching the frame (crop modes only)."""
    if not CROP:
        return
    x0, x1, y0, y1 = stack_box_extent(trk, zone)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
