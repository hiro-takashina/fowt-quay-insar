"""Check figure: which SARvey points exist only because of phase linking.

For each assembly stack, the second-order (p2) points of the SARvey run are
split with SARvey 1.3.0's own selection rule (processing.py, step 3):
  TPC     SARvey temporal phase coherence > coherence_p2; selected without
          phase linking, keeps its original interferogram phase
  PL      MiaplPy phase-linking coherence > coherence_p2 and more than
          num_siblings SHPs (use_ps false), but TPC below the threshold:
          selected only because of phase linking, carries phase-linked phase
  (points passing both are counted with TPC and noted in the printout; their
  phase is replaced by the phase-linked one)
Positions from the run's coordinates_utm.h5. Background: the lightened
Sentinel-2 chips of the other assembly figures.

Usage (WSL, insar env):  python assembly_pl_points.py [p80|p60]
Output: assembly_pl_points_<set>.png (600 dpi) and .pdf in FIGURES. Not in the paper.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

for _p in Path(__file__).resolve().parents:
    if (_p / "paths.py").exists():
        sys.path.insert(0, str(_p))
        break
from paths import FIGURES, SARVEY_CONFIG  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark25_points_map as bpm  # noqa: E402
import site_point_maps as spm  # noqa: E402

import h5py  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SET = sys.argv[1] if len(sys.argv) > 1 else "p80"
assert SET in ("p80", "p60")
PFX = "config_pub25_p80_" if SET == "p80" else "config_pub25_"
PORTS = [
    dict(name="Port-la-Nouvelle", zone=31, frame=bpm.ROWS[0]["frame"],
         stacks=[("T132", "ascending", "pln"), ("T37", "descending", "pln")]),
    dict(name="Ferrol", zone=29, frame=bpm.ROWS[1]["frame"],
         stacks=[("T147", "ascending", "ferrol"), ("T125", "descending", "ferrol")]),
]
C_TPC, C_PL = "#0072B2", "#E69F00"


def classify(cfg):
    c = json.load(open(cfg))
    p2 = c["filtering"]["coherence_p2"]
    inv, out = c["phase_linking"]["inverted_path"], c["general"]["output_path"]
    with h5py.File(f"{inv}/phase_series.h5") as h:
        pl = (h["temporalCoherence"][1] > p2) & (h["shp"][()] > c["phase_linking"]["num_siblings"])
    with h5py.File(f"{out}/p2_coh{int(round(p2 * 100))}_ts.h5") as h:
        xy = h["coord_xy"][()].astype(int)
    with h5py.File(f"{out}/temporal_coherence.h5") as h:
        tpc = h["temp_coh"][()][xy[:, 0], xy[:, 1]] > p2
    with h5py.File(f"{out}/coordinates_utm.h5") as h:
        utm = h["coord_utm"][()]
    x, y = utm[0][xy[:, 0], xy[:, 1]], utm[1][xy[:, 0], xy[:, 1]]
    inpl = pl[xy[:, 0], xy[:, 1]]
    return x, y, tpc, inpl & ~tpc, inpl & tpc


def ps_mask(cfg):
    """MiaplPy PS flag (maskPS.h5) of each SARvey p2 point, in classify()'s order. Same PS definition
    as the EGMS benchmark (sarvey_egms_compare.load_grid): <= PsNumShp SHPs, amplitude dispersion
    < 0.42, leading coherence-matrix eigenvalue > 95 % of the norm; such pixels keep their own phase."""
    from pathlib import Path
    c = json.load(open(cfg))
    p2 = c["filtering"]["coherence_p2"]
    with h5py.File(f"{c['general']['output_path']}/p2_coh{int(round(p2 * 100))}_ts.h5") as h:
        xy = h["coord_xy"][()].astype(int)
    with h5py.File(Path(c["phase_linking"]["inverted_path"].rstrip("/")).parent / "maskPS.h5") as h:
        return h["mask"][()].astype(bool)[xy[:, 0], xy[:, 1]]


def main():
    fig = plt.figure(figsize=(0.95 + 2.05 * 2, 2.2 * 2 + 0.6), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    for r, port in enumerate(PORTS):
        for c, (trk, direction, site) in enumerate(port["stacks"]):
            x, y, tpc, plonly, both = classify(SARVEY_CONFIG / f"{PFX}{site}_{trk}_asm.json")
            ax = fig.add_subplot(gs[r, c])
            b = spm.background(ax, port["frame"])
            spm.axes_style(ax, port["zone"], c == 0, r == 1)
            k = (x >= b.left) & (x <= b.right) & (y >= b.bottom) & (y <= b.top)
            print(f"{SET} {port['name']} {trk}: {len(x)} p2 points, {k.sum()} in the frame: TPC {(tpc & k).sum()} "
                  f"(of which also PL {(both & k).sum()}), PL only {(plonly & k).sum()} "
                  f"(+{100 * (plonly & k).sum() / max((tpc & k).sum(), 1):.0f} %)")
            ax.scatter(x[k & tpc], y[k & tpc], s=spm.MS, c=C_TPC, lw=0, rasterized=True)
            ax.scatter(x[k & plonly], y[k & plonly], s=spm.MS, c=C_PL, lw=0, rasterized=True)
            ax.set_title(f"{port['name']} {trk} ({direction})", fontsize=8, pad=4)
            spm.note(ax, f"TPC {(tpc & k).sum()}\n+ PL only {(plonly & k).sum()}")
            if c == 0:
                ax.set_ylabel(f"Northing (km, UTM {port['zone']}N)", fontsize=7, labelpad=2)
    h = [Line2D([], [], ls="", marker="o", ms=4, mfc=C_TPC, mec="none",
                label="selected by SARvey temporal coherence (original phase)"),
         Line2D([], [], ls="", marker="o", ms=4, mfc=C_PL, mec="none",
                label="added only by phase linking (phase-linked phase)")]
    fig.legend(handles=h, loc="outside lower center", ncol=1, frameon=False, fontsize=7,
               title=f"SARvey coherence_p2 0.{SET[1]}", title_fontsize=7)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"assembly_pl_points_{SET}.{ext}", dpi=600)
    print(FIGURES / f"assembly_pl_points_{SET}.png")


if __name__ == "__main__":
    main()
