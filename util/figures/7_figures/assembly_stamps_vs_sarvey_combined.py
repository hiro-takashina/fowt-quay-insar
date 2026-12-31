"""Paper figure: StaMPS against SARvey on the four assembly stacks, map on top and velocity scatter below.

Merges assembly_stamps_vs_sarvey_r_map (row 1) and assembly_stamps_vs_sarvey_class (row 2) in the
layout of benchmark25_port_combined (user, 2026-11-17). Data, pairs and transforms are those of
the two scripts, unchanged:
  row 1  correlation r of the StaMPS and SARvey displacement series on the same radar pixel,
         PS-like pairs in the frame, series as exported (stack_r); panel text: n, median r
  row 2  LOS velocity of SARvey against StaMPS for the PS-like same-pixel pairs; the median
         difference of each stack (different references) is removed from SARvey and printed in
         the panel (stack_vel); n, r, RMSE
  columns: (a) Port-la-Nouvelle T132, T37; (b) Ferrol T147, T125
Titles carry the full pass direction (user, 2026-11-18). This is the version in the paper; a
variant with shorter panel text from another session is kept in that session's scratchpad.

Output: assembly_stamps_vs_sarvey_combined.png (600 dpi) and .pdf in FIGURES.
Usage (WSL, insar env):  python assembly_stamps_vs_sarvey_combined.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _repo  # noqa: E402,F401  (puts the repository on sys.path)
import products as prod  # noqa: E402  (WES_PRODUCTS=crop: 125 x 500 px crop products, outputs suffixed)
import assembly_stamps_vs_sarvey_class as cls  # noqa: E402
import assembly_stamps_vs_sarvey_r_map as rmap  # noqa: E402
import assembly_vel_maps as avm  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

# velocities compared as estimated, the median difference (different references) NOT removed
# (user, 2026-11-27; was removed from SARvey and printed as "offset")
cls.RAW = True


def main():
    fig = plt.figure(figsize=(7.09, 3.45), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.02, hspace=0.0, w_pad=0.02, wspace=0.0)
    gs = fig.add_gridspec(2, 4)
    groups, sc = [], None
    for i, port in enumerate(avm.PORTS):
        maps = []
        for c, stack in enumerate(port["stacks"]):
            trk, direction, site = stack
            print(f"{port['name']} {trk}")
            ax = fig.add_subplot(gs[0, 2 * i + c])
            sc = rmap.draw_map(ax, port, rmap.stack_r(port, stack), c == 0, True, trk=trk)
            ax.set_title(direction.capitalize(), fontsize=9, pad=3)   # direction only, larger (user, 2026-11-25)
            ax.tick_params(labelsize=6)
            ax.xaxis.label.set_size(6.5)
            if c == 0:
                ax.set_ylabel("Northing (km)", fontsize=6.5, labelpad=2)
            maps.append(ax)

            D = cls.stack_vel(port, stack)
            ax = fig.add_subplot(gs[1, 2 * i + c])
            cls.draw_scatter(ax, D)
            ax.set_xlabel("StaMPS velocity (mm/yr)", fontsize=6.5)
            if c == 0:
                ax.set_ylabel("SARvey velocity (mm/yr)", fontsize=6.5)
            else:
                ax.set_yticklabels([])
            # no "median difference" text in the panel (user, 2026-11-30)
            ax.text(0.97, 0.03, f"n {D['n']}\nr {D['r']:.2f}\nRMSE {D['rmse']:.2f}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=5.8,
                    bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="none", alpha=0.85))
        groups.append((port, maps))

    # colour bar as tall as the last map box: let the layout settle, freeze it, then place the bar
    all_maps = [a for _, maps in groups for a in maps]
    cb = fig.colorbar(sc, ax=all_maps, location="right", shrink=0.85, pad=0.01)
    cb.set_label("Time-series r", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    fig.get_layout_engine().set(rect=(0, 0, 0.955, 0.93))
    fig.canvas.draw()
    fig.set_layout_engine("none")
    pm = all_maps[-1].get_position()
    cb.ax.set_position([pm.x1 + 0.012, pm.y0, 0.012, pm.height])
    top = max(a.get_position().y1 for a in all_maps)
    for i, (port, maps) in enumerate(groups):       # port header centred over its two columns
        x = 0.5 * (maps[0].get_position().x0 + maps[1].get_position().x1)
        fig.text(x, top + 0.065, f"({'ab'[i]}) {port['name']}", ha="center", va="bottom", fontsize=8.5)
    for ext in ("png", "pdf"):
        fig.savefig(avm.FIGURES / f"assembly_stamps_vs_sarvey_combined{prod.SUFFIX}.{ext}", dpi=600)
    plt.close(fig)
    print(avm.FIGURES / "assembly_stamps_vs_sarvey_combined.png")


if __name__ == "__main__":
    main()
