"""Check figure: StaMPS v-d against SARvey (paper sets) on the assembly stacks, SARvey split by point class.

SARvey second-order points are classified with SARvey's own selection rule
(assembly_pl_points.classify on config_pub25_sb_<site>_<trk>_asm.json):
  TPC  selected by SARvey's temporal phase coherence (original phase; PS-like)
  PL   selected only through phase linking (phase-linked phase; DS-like)
Classes are attached to the exported SARvey points by UTM position (< 1 m), and
StaMPS / SARvey pairs are the same pixel (< 1 m), as assembly_stamps_vs_sarvey.py.
Velocities as exported; the scatter shows SARvey minus the median difference over
all pairs of that stack (labelled), since the two packages use different
references. Since 2026-11-10 (user) only PS-like pairs are drawn and counted: a
DS-like SARvey point is not the same scattering mechanism as a StaMPS PS. Printout: per stack and class, n, r, RMSE, and the share of all
SARvey points in the 3 km frame that have no StaMPS partner.

Output: assembly_stamps_vs_sarvey_class.png (600 dpi) and .pdf in FIGURES. Not in the paper.
Usage (WSL, insar env):  python assembly_stamps_vs_sarvey_class.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# "raw" as first argument: no offset removed (velocities as exported), output suffix _raw.
# Read before importing assembly_pl_points, which parses sys.argv itself.
RAW = sys.argv[1:] == ["raw"]
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _repo  # noqa: E402,F401  (puts the repository on sys.path)
import products as prod  # noqa: E402  (WES_PRODUCTS=crop: 125 x 500 px crop products, outputs suffixed)
import assembly_pl_points as apl  # noqa: E402
import assembly_vel_maps as avm  # noqa: E402
import uw_screen as us  # noqa: E402

# velocities refitted (least squares [t, 1]) on the series with unwrapping-error dates excluded,
# instead of the exported velocities (user, 2026-11-25); False = exported velocities as before
UW_MASK = False   # off since 2026-12-07 (user: no unwrapping screen in Fig. 10 either; exported velocities)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pyproj import Transformer  # noqa: E402
import rasterio  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

LIM = 30.0
NEAR_M = 20.0
# SARvey PS/DS rule: "maskps" = MiaplPy PS flag, as the EGMS benchmark (paper since 2026-11-19);
# "tpc" = SARvey temporal-coherence selection (PS-like) vs added only by phase linking (DS-like), before
CLASS_RULE = "maskps"
# pairs belong to both chains, so neither StaMPS red nor SARvey blue: purple (user, 2026-11-10)
C = {"TPC": "#8E3BB5", "PL": "#3E1450"}
NAME = {"TPC": "PS-like", "PL": "DS-like"}


def stats(a, b):
    return len(a), np.corrcoef(a, b)[0, 1], np.sqrt(np.mean((b - a) ** 2))


def stack_vel(port, stack):
    """PS-like same-pixel pairs of one stack: StaMPS velocity a, SARvey velocity b, median offset."""
    trk, direction, site = stack
    tu = Transformer.from_crs("EPSG:4326", f"EPSG:326{port['zone']}", always_xy=True)
    with rasterio.open(port["frame"]) as src:
        fb = src.bounds
    cfgf = prod.sarvey_asm_config(site, trk)
    cx, cy, tpc, plonly, _ = apl.classify(cfgf)
    if CLASS_RULE == "maskps":
        # same PS definition as the EGMS benchmark (user, 2026-11-19): pixel flagged PS by MiaplPy
        # (maskPS.h5: <= PsNumShp SHPs, amplitude dispersion < 0.42, leading eigenvalue > 95 %)
        cls = np.where(apl.ps_mask(cfgf), "TPC", "PL")   # labels kept: TPC = PS, PL = DS
    else:
        cls = np.where(tpc, "TPC", np.where(plonly, "PL", ""))
    if UW_MASK:
        S = us.masked_velocity_table(Path(avm.PROC["stamps"][1](trk, site)).with_name("ps_timeseries.csv"))
        V = us.masked_velocity_table(Path(avm.PROC["sarvey"][1](trk, site)).with_name("ps_timeseries.csv"))
    else:
        S = pd.read_csv(avm.PROC["stamps"][1](trk, site))
        V = pd.read_csv(avm.PROC["sarvey"][1](trk, site))
    vx, vy = tu.transform(V.lon.to_numpy(), V.lat.to_numpy())
    dc, jc = cKDTree(np.c_[cx, cy]).query(np.c_[vx, vy], distance_upper_bound=1.0)
    vcls = np.where(np.isfinite(dc), cls[np.minimum(jc, len(cls) - 1)], "")
    sx, sy = tu.transform(S.lon.to_numpy(), S.lat.to_numpy())
    d, j = cKDTree(np.c_[vx, vy]).query(np.c_[sx, sy], distance_upper_bound=1.0)
    k = np.isfinite(d)
    a, b, pc = S.vel_mm_yr.to_numpy()[k], V.vel_mm_yr.to_numpy()[j[k]], vcls[j[k]]
    # PS-like pairs only (user, 2026-11-10): a DS-like SARvey point is a phase-linked
    # distributed-scatterer estimate, not the same reflection as the StaMPS PS on that pixel
    keep = pc == "TPC"
    print(f"   dropped {np.sum(~keep)} DS-like pairs of {len(pc)}")
    a, b, pc = a[keep], b[keep], pc[keep]
    off = 0.0 if RAW else np.median(b - a)
    inf = (vx >= fb.left) & (vx <= fb.right) & (vy >= fb.bottom) & (vy <= fb.top)
    paired = np.zeros(len(V), bool)
    paired[j[k]] = True
    print(f"{port['name']} {trk}: SARvey export {len(V)} pts, classified {np.isin(vcls, ['TPC', 'PL']).sum()}; "
          f"in frame TPC {(inf & (vcls == 'TPC')).sum()}, PL {(inf & (vcls == 'PL')).sum()}; "
          f"in frame without a StaMPS partner: TPC {(inf & (vcls == 'TPC') & ~paired).sum()}, "
          f"PL {(inf & (vcls == 'PL') & ~paired).sum()}; pairs {k.sum()}, median offset {off:+.2f} mm/yr")
    # neighbour test for points without a same-pixel partner: nearest StaMPS PS within NEAR_M,
    # both classes alike, in the frame, offset removed as above
    dn, jn = cKDTree(np.c_[sx, sy]).query(np.c_[vx, vy], distance_upper_bound=NEAR_M)
    sv = S.vel_mm_yr.to_numpy()
    for c in ("TPC", "PL"):
        m = inf & (vcls == c) & ~paired & np.isfinite(dn)
        if m.sum() >= 5:
            n, r, e = stats(sv[jn[m]], V.vel_mm_yr.to_numpy()[m] - off)
            print(f"   neighbour {c:3s} (no same-pixel partner, StaMPS PS within {NEAR_M:.0f} m): n {n:5d}, "
                  f"r {r:.2f}, RMSE {e:.2f} mm/yr, median distance {np.median(dn[m]):.1f} m")
    n, r, e = stats(a, b - off)
    print(f"   TPC: n {n:5d}, r {r:.2f}, RMSE {e:.2f} mm/yr")
    return dict(a=a, b=b, off=off, n=n, r=r, rmse=e)


def draw_scatter(ax, D):
    ax.scatter(D["a"], D["b"] - D["off"], s=2, c=C["TPC"], alpha=0.4, lw=0, rasterized=True, zorder=1)
    ax.plot([-LIM, LIM], [-LIM, LIM], c="k", lw=0.6)   # 1:1 black, red is StaMPS
    ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect("equal"); ax.minorticks_on()
    ax.tick_params(labelsize=6)


def main():
    stacks = [(p, s) for p in avm.PORTS for s in p["stacks"]]
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 6.6), layout="constrained")
    for ax, (port, stack) in zip(axs.ravel(), stacks):
        trk, direction, site = stack
        D = stack_vel(port, stack)
        draw_scatter(ax, D)
        ax.set_title(f"{port['name']} {trk} ({direction})", fontsize=7.5, pad=3)
        ax.set_xlabel("StaMPS velocity (mm/yr)", fontsize=6.5)
        ax.set_ylabel("SARvey velocity" + ("" if RAW else ", offset removed") + " (mm/yr)", fontsize=6.5)
        ax.text(0.03, 0.97, (f"as exported; median difference {np.median(D['b'] - D['a']):+.2f} mm/yr" if RAW
                             else f"offset {D['off']:+.2f} mm/yr removed"),
                transform=ax.transAxes, va="top", fontsize=5.5)
        # stacked, as benchmark25_port (user, 2026-11-10); a single class, named in the caption, so no legend
        ax.text(0.97, 0.03, f"n {D['n']}\nr {D['r']:.2f}\nRMSE {D['rmse']:.2f} mm/yr", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=5.5,
                bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.85))
    for ext in ("png", "pdf"):
        fig.savefig(avm.FIGURES / f"assembly_stamps_vs_sarvey_class{'_raw' if RAW else ''}{prod.SUFFIX}.{ext}", dpi=600)
    print(avm.FIGURES / f"assembly_stamps_vs_sarvey_class{'_raw' if RAW else ''}{prod.SUFFIX}.png")


if __name__ == "__main__":
    main()
