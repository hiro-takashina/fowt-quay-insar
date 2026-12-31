"""Figure: magnified view of the assembly quays, with StaMPS and SARvey point locations.

Background: equal-weight mean of the Sentinel-2 true-colour scenes (TCI as
delivered) on which the user picked the turbine components (campaign_monitoring/
s2_presence*/s2_picks_sites.csv), so that every component site shows at once:
  PLN     2025-06-30 (sites A-F), 2025-09-18 (E-G), 2025-10-30 (E, H, I)
  Ferrol  2019-10-10 (A, B), 2019-12-26 (B, C)
Each scene therefore carries weight 1/3 (PLN) or 1/2 (Ferrol). No site labels
(user, 2026-11-10: the units are visible in the image).

Points: locations only, as exported (no filtering), paper sets:
  StaMPS  04_raw_outputs/stamps/<site>_<trk>_asm_bench/export_vd
  SARvey  04_raw_outputs/sarvey/<trk>_asm_pub25_sb
One figure per port: (c) overview of the whole 3 km Sentinel-2 chip (last scene of the list)
with the magnified box in red, on the right; (a) ascending and (b) descending track, StaMPS and SARvey
overlaid: SARvey as open rings below, StaMPS as dots the size of the ring hole on top, so a
co-located pair shows as a dot inside a ring. Crop modes (paper): SARvey rings split into PS (MiaplPy maskPS,
assembly_pl_points.ps_mask, as Fig. 10) and DS (every other point), DS drawn first so PS stay visible (user,
2026-12-03). The per-point class is cached by parameter_assessment/px125x500/psds_crop_classify.py (WSL) in
psds_crop_<trk>.csv (UTM x, y, ps) and attached to the export by UTM position (<= 1 m).

Output: assembly_quay_zoom_<pln|ferrol>.png (600 dpi) and .pdf in FIGURES, and
assembly_quay_zoom_combined (paper, both ports, user 2026-11-19).
Usage:  python assembly_quay_zoom.py [combined]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _repo  # noqa: E402,F401  (puts the repository on sys.path)
import products as prod  # noqa: E402  (WES_PRODUCTS=crop: 125 x 500 px crop products, outputs suffixed)
from paths import FIGURES, PROC_OUTPUTS, RAW_INPUTS, RAW_OUTPUTS  # noqa: E402

import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import os  # noqa: E402

# quay area of interest (the time-series point selection of Fig. quay_ts) drawn on the magnified panels and in the
# legend (user, 2026-12-07: "add another box indicating identified quay area of interest"); QUAY_ZOOM_AOI=0 drops it
QUAY_AOI = os.environ.get("QUAY_ZOOM_AOI", "1") == "1" and prod.CROP
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pyproj import Transformer  # noqa: E402
import rasterio  # noqa: E402
from rasterio.windows import from_bounds  # noqa: E402

S2 = RAW_INPUTS / "data" / "s2"
CM = PROC_OUTPUTS / "campaign_monitoring"
PORTS = {
    "pln": dict(name="Port-la-Nouvelle", zone=31, s2dir=S2 / "port_la_nouvelle_outerquay",
                scenes=["2025-06-30", "2025-09-18", "2025-10-30"], sites=CM / "s2_presence" / "s2_sites.csv",
                box=(504900, 4762400, 506000, 4763600), major=500, minor=100, stamps="pln",
                tracks=[("T132", "ascending"), ("T37", "descending")]),
    "ferrol": dict(name="Ferrol", zone=29, s2dir=S2 / "ferrol_fene",
                   scenes=["2019-10-10", "2019-12-26"], sites=CM / "s2_presence_ferrol" / "s2_sites.csv",
                   box=(553850, 4811700, 554950, 4812800), major=500, minor=100, stamps="ferrol",
                   tracks=[("T147", "ascending"), ("T125", "descending")]),
}
C = {"StaMPS": "#FF1F1F", "SARvey": "#1F4FFF"}
C_PSDS = {"PS": "#00E5FF", "DS": "#1F4FFF"}   # SARvey PS cyan, DS the former SARvey blue (user, 2026-12-03)
PSDS_DIR = PROC_OUTPUTS / "parameter_assessment" / "px125x500"   # psds_crop_<trk>.csv, case G (apsoff) run
# SARvey: open ring; StaMPS: filled dot exactly the size of the ring's hole, so a co-located
# pair reads as a red dot inside a blue ring (user, 2026-11-13). The ring edge is centred on the
# marker path, so the hole diameter is D_RING - LW_RING.
D_RING, LW_RING = 2.8, 0.6                 # pt
MS = {"SARvey": D_RING ** 2, "StaMPS": (D_RING - LW_RING) ** 2}   # marker area, pt^2
ALPHA = {"StaMPS": 0.9, "SARvey": 0.85}
C_BOX = "#FF1F1F"
HALO = [pe.withStroke(linewidth=1.8, foreground="k")]
C_TURB = "#FFD400"   # turbine-site boxes (user, 2026-11-12)
TURB_M = 70.0        # m, side of the axis-parallel box around each picked turbine site


# sites not drawn (user, 2026-11-13): PLN F is not a structure; D and G sit on the north deck,
# where no substructure was onshore. The two semisubmersibles at the north quay are H and E.
DROP = {"pln": {"F", "D", "G"}, "ferrol": set()}
# corrections (user, 2026-11-13), UTM 31N, read on the 2025-06-30 and 2025-09-30..11-27 scenes:
#   E: centred on the EolMed barge at the north deck tip, read off the ring-shaped barge on the
#   2025-09-18 and 2025-10-30 scenes (user, 2026-11-13: the box must align with the barge). The site
#   mean also held June-September picks 43 m further south on the deck.
#   Two semisubmersibles on 2025-06-30, not in the picks: just east of H, and just north-east of the
#   barge berth (overlaps the E box; kept separate, user 2026-11-13).
MOVE = {"pln": {"E": (505725.0, 4763322.0)}, "ferrol": {}}
ADD = {"pln": [(505580.0, 4763418.0), (505750.0, 4763348.0)], "ferrol": []}
SEMI_M = 100.0       # m, side of the ADD (semisubmersible) boxes: TURB_M did not cover the whole unit (user, 2026-11-13)


def site_xy(sites_csv, key):
    """Turbine-site centres for a port after DROP, MOVE and ADD."""
    S = pd.read_csv(sites_csv)
    if "name" in S:
        S = S[~S.name.isin(DROP[key])]
        mv = MOVE[key]
        e = [mv.get(nm, (x, y))[0] for nm, x, y in zip(S.name, S.e, S.nn)]
        n = [mv.get(nm, (x, y))[1] for nm, x, y in zip(S.name, S.e, S.nn)]
    else:
        e, n = list(S.e), list(S.nn)
    for x, y in ADD[key]:
        e.append(x); n.append(y)
    return np.array(e), np.array(n)


def turbine_boxes(ax, sites_csv, lw=1.0, key=None):
    """Axis-parallel TURB_M boxes centred on the user's Sentinel-2 turbine sites."""
    E, N = site_xy(sites_csv, key)
    na = len(ADD[key]) if key else 0
    for i, (e, n) in enumerate(zip(E, N)):
        m = SEMI_M if i >= len(E) - na else TURB_M
        ax.add_patch(plt.Rectangle((e - m / 2, n - m / 2), m, m, fill=False, ec=C_TURB, lw=lw,
                                   zorder=0.5))   # behind the points, above the image (user, 2026-11-13)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.8})


def composite(P, box=None):
    x0, y0, x1, y1 = box or P["box"]
    imgs = []
    for d in P["scenes"]:
        with rasterio.open(P["s2dir"] / f"{d}_TCI.tif") as src:
            w = from_bounds(x0, y0, x1, y1, src.transform)
            imgs.append(src.read(window=w, boundless=False).astype(float) / 255.0)
    return np.moveaxis(np.mean(imgs, axis=0), 0, -1)


def points(path, zone, box):
    d = pd.read_csv(path, usecols=["lon", "lat"])
    x, y = Transformer.from_crs("EPSG:4326", f"EPSG:326{zone}", always_xy=True).transform(
        d.lon.to_numpy(), d.lat.to_numpy())
    x0, y0, x1, y1 = box
    k = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    return x[k], y[k]


def sarvey_ps(trk, x, y):
    """PS flag of SARvey export points (UTM x, y) from the psds_crop_<trk>.csv cache, matched within 1 m."""
    from scipy.spatial import cKDTree
    assert prod.SARVEY_RUN_CROP == "crop125_dam_apsoff_p90_net3_pl", "psds cache is for case G; rerun psds_crop_classify.py"
    K = pd.read_csv(PSDS_DIR / f"psds_crop_{trk}{'_asmx' if prod.stack_of(trk) == 'asmx' else ''}.csv")
    d, j = cKDTree(np.c_[K.x, K.y]).query(np.c_[x, y], distance_upper_bound=1.0)
    assert np.isfinite(d).all(), f"{trk}: {np.sum(~np.isfinite(d))} export points without a PS/DS class"
    return K.ps.to_numpy()[j].astype(bool)


def ticks(ax, major, minor, zone, ylabel):
    km = FuncFormatter(lambda v, _: f"{v / 1000:g}")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(major))
        axis.set_minor_locator(MultipleLocator(minor))
        axis.set_major_formatter(km)
    ax.tick_params(labelsize=6.5, pad=1.5)
    ax.set_xlabel("Easting (km)", fontsize=7)   # short labels (user, 2026-11-17)
    if ylabel:
        ax.set_ylabel("Northing (km)", fontsize=7)
    else:
        ax.set_yticklabels([])


# pw 2.75 -> 2.35 (2026-12-02, user: "text too small"): figure about 7.5 in wide, included at \textwidth, so the
# text prints at ~6 pt like the other figures (was 4 pt at 0.75\textwidth)
GEO = dict(pw=2.35, L=0.55, G1=0.25, G2=0.15, R=0.15, B=0.42, T=0.38)   # inches
if prod.CROP:   # room for the port header above the direction titles (user, 2026-12-02)
    GEO["T"] = 0.52


def row_size(P):
    """Magnified panel height and overview width of one port row (inches)."""
    x0, y0, x1, y1 = P["box"]
    ph = GEO["pw"] * (y1 - y0) / (x1 - x0)
    # crop modes: full-height overview tried 2026-12-02, then "make the zoomed out figure smaller" (user, same day)
    if prod.CROP:   # same square overview in both rows so the overview edges line up (user, 2026-12-02)
        return ph, 0.73 * GEO["pw"]
    return ph, 2 * ph / 3                       # overview (square chip): 2/3 of the panel height (user, 2026-11-10)


def draw_row(fig, W, H, top_in, key, P, letters):
    """One port: magnified (ascending, descending) panels left, overview right. top_in = inches from
    the figure top to the top of the panels. Returns the overview's x (inches) and width."""
    img = composite(P)
    x0, y0, x1, y1 = P["box"]
    # crop modes (user, 2026-12-01: "figure 10 as well", then "keep figure 10 zoomed on the quay"): the magnified
    # panels stay on the quay; the overview shows both 125 x 500 px stack boxes (dashed) besides the red magnification
    # box, on the wider same-date PLN chip, its extent the union of the two boxes
    if prod.CROP and key == "pln":
        P = dict(P, s2dir=S2 / "port_la_nouvelle")
    pw, L, G1, G2 = GEO["pw"], GEO["L"], GEO["G1"], GEO["G2"]
    ph, ow = row_size(P)
    top = 1 - top_in / H
    xo = L + 2 * pw + G2 + G1
    ax_m = [fig.add_axes([(L + c * (pw + G2)) / W, top - ph / H, pw / W, ph / H]) for c in range(2)]
    ax_o = fig.add_axes([xo / W, top - ow / H, ow / W, ow / H])
    with rasterio.open(P["s2dir"] / f"{P['scenes'][-1]}_TCI.tif") as src:
        ov, b = np.moveaxis(src.read(), 0, -1), src.bounds
    ax_o.imshow(ov, extent=(b.left, b.right, b.bottom, b.top), interpolation="nearest")
    if prod.CROP:
        ex = np.array([prod.stack_box_extent(t, P["zone"]) for t, _ in P["tracks"]])
        # stack boxes no longer drawn on the overview (user, 2026-12-02: "remove black box"); extent kept
        ax_o.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=C_BOX, lw=1.2))
        # square extent around the union of the stack boxes (kept inside the chip), so both overviews fill the
        # same square slot and their edges line up (user, 2026-12-02: "align the edge of plot box")
        ux0, ux1, uy0, uy1 = ex[:, 0].min(), ex[:, 1].max(), ex[:, 2].min(), ex[:, 3].max()
        hs = min(max(ux1 - ux0, uy1 - uy0) / 2, (b.right - b.left) / 2, (b.top - b.bottom) / 2)
        cx = min(max((ux0 + ux1) / 2, b.left + hs), b.right - hs)
        cy = min(max((uy0 + uy1) / 2, b.bottom + hs), b.top - hs)
        ax_o.set_xlim(cx - hs, cx + hs); ax_o.set_ylim(cy - hs, cy + hs)
        ax_o.set_aspect("equal")
    else:
        ax_o.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=C_BOX, lw=1.2))
        ax_o.set_xlim(b.left, b.right); ax_o.set_ylim(b.bottom, b.top); ax_o.set_aspect("equal")
    ax_o.set_xticks([]); ax_o.set_yticks([])      # no axis labels on the overview (user, 2026-11-10)
    # equal aspect shrinks the overview inside its slot; pin it to the top-left corner so its top edge lines up
    # with the magnified panels' top edge (user, 2026-12-02: "align the edge of plot box")
    ax_o.set_anchor("NW")
    if prod.CROP:   # one header per port, "(a) Port-la-Nouvelle" / "(b) Ferrol", not bold; no panel titles (user,
        # 2026-12-02); the Sentinel-2 date moves into the overview, the pass direction into the point-count label
        fig.text(L / W, top + 0.25 / H, f"({'ab'[letters == 'def']}) {P['name']}", fontsize=9, ha="left", va="bottom")
        ax_o.set_title(P["scenes"][-1], fontsize=8, pad=3)   # Sentinel-2 date as the overview title (user, 2026-12-02)
    else:
        ax_o.set_title(f"({letters[2]}) {P['name']}\n{P['scenes'][-1]}", fontsize=7.5, pad=3)
    for c, (trk, direction) in enumerate(P["tracks"]):
        ax = ax_m[c]
        src = {"SARvey": prod.sarvey_asm(trk) / "ps_velocity.csv",
               "StaMPS": prod.stamps_asm(P['stamps'], trk) / "ps_velocity.csv"}
        pbox = P["box"]
        ax.imshow(img, extent=(x0, x1, y0, y1), interpolation="nearest")
        n = {}
        for proc in ("SARvey", "StaMPS"):          # SARvey below, StaMPS on top
            x, y = points(src[proc], P["zone"], pbox)
            n[proc] = len(x)
            if proc == "SARvey" and prod.CROP:   # DS first, PS on top of DS, StaMPS on top of both
                ps = sarvey_ps(trk, x, y)
                for cls, m in (("DS", ~ps), ("PS", ps)):
                    ax.scatter(x[m], y[m], s=MS[proc], facecolors="none", edgecolors=C_PSDS[cls], lw=LW_RING,
                               alpha=ALPHA[proc], rasterized=True)
                print(f"  SARvey PS {ps.sum()}, DS {(~ps).sum()}")
            elif proc == "SARvey":
                ax.scatter(x, y, s=MS[proc], facecolors="none", edgecolors=C[proc], lw=LW_RING,
                           alpha=ALPHA[proc], rasterized=True)
            else:
                ax.scatter(x, y, s=MS[proc], c=C[proc], alpha=ALPHA[proc], lw=0, rasterized=True)
        print(f"{P['name']} {trk}: StaMPS {n['StaMPS']}, SARvey {n['SARvey']} points in the box")
        turbine_boxes(ax, P["sites"], key=key)
        if QUAY_AOI:   # quay area of the time series, white dashed as in Fig. quay_ts (user, 2026-12-07)
            import site_s2_amp_overlay as so   # lazy: it imports this module
            for o in so.target_outlines(key, P):
                ax.add_patch(plt.Polygon(o, closed=True, fill=False, ec="w", lw=1.2, ls="--", zorder=5.5))
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
        ticks(ax, P["major"], P["minor"], P["zone"], c == 0)
        if prod.CROP:   # direction as the panel title, no letter (user, 2026-12-02)
            ax.set_title(direction.capitalize(), fontsize=8, pad=3)
        else:
            ax.set_title(f"({letters[c]}) {P['name']}, {direction}",   # no track number, larger (user, 2026-11-25)
                         fontsize=9, pad=3)
        # point counts in the style of Fig. assembly_vel (user, 2026-12-02: "check figure 11 point count style too"):
        # "n = 5 240", top-left for ascending, top-right for descending, inset from the frame, tight white box; one
        # line per package in its colour (StaMPS above SARvey, as Fig. quay_ts). 5.48 pt here prints as 5.25 pt in
        # Fig. assembly_vel: both are included at \textwidth, this figure is 7.52 in wide and that one 7.2 in.
        for i, proc in enumerate(("StaMPS", "SARvey") if not prod.CROP else ()):   # no counts in the paper figure (user, 2026-12-02: "no need to add count")
            ax.annotate(f"n = {n[proc]:,}".replace(",", " "), xy=(0.03 if c == 0 else 0.97, 0.978),
                        xycoords="axes fraction", xytext=(0, -7.6 * i), textcoords="offset points", va="top",
                        ha="left" if c == 0 else "right", fontsize=5.48, color=C[proc], zorder=6,
                        bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85))
    return xo, ow


def legend(fig, W, H, xo, ow, y_hi_in, y_lo_in, ncol=1):
    """StaMPS / SARvey / substructure legend, centred under an overview between two heights (inches
    from the top)."""
    k = 7 / D_RING                                  # legend markers scaled up, same proportions
    h = [Line2D([], [], ls="", marker="o", ms=(D_RING - LW_RING) * k, mfc=C["StaMPS"], mec="none",
                label="StaMPS PS" if prod.CROP else "StaMPS"),   # StaMPS PS (user, 2026-12-03)
         *([Line2D([], [], ls="", marker="o", ms=D_RING * k, mfc="none", mec=C_PSDS[cls], mew=LW_RING * k,
                   label=f"SARvey {cls}") for cls in ("PS", "DS")] if prod.CROP else
           [Line2D([], [], ls="", marker="o", ms=D_RING * k, mfc="none", mec=C["SARvey"], mew=LW_RING * k,
                   label="SARvey")]),
         Line2D([], [], ls="", marker="s", ms=10, mfc="none", mec=C_TURB, mew=1.3,   # bigger (user, 2026-12-02)
                label="Substructure")]   # user, 2026-11-12
    if QUAY_AOI:
        # dashed line in dark grey: the white of the map outline does not show on the white legend background
        h.append(Line2D([], [], c="0.35", ls="--", lw=1.4, label="Quay area of interest"))
    # fifth entry (QUAY_AOI): tighter, and hung from just below the overview instead of centred in the gap, where the
    # Ferrol legend ran into its overview
    fig.legend(handles=h, loc="upper center" if QUAY_AOI else "center", ncol=ncol, frameon=False, fontsize=8.5,
               handletextpad=0.3, labelspacing=0.3 if QUAY_AOI else 0.5,
               bbox_to_anchor=((xo + ow / 2) / W, 1 - (y_hi_in if QUAY_AOI else (y_hi_in + y_lo_in) / 2) / H))


def width(P):
    _, ow = row_size(P)
    return GEO["L"] + ow + GEO["G1"] + 2 * GEO["pw"] + GEO["G2"] + GEO["R"]


def main():
    for key, P in PORTS.items():
        ph, ow = row_size(P)
        W, H = width(P), GEO["B"] + max(ph, ow) + GEO["T"]
        fig = plt.figure(figsize=(W, H))
        xo, ow = draw_row(fig, W, H, GEO["T"], key, P, "abc")
        # below the overview map, one entry per line (user, 2026-11-10)
        legend(fig, W, H, xo, ow, GEO["T"] + ow + 0.1, H - GEO["B"])
        for ext in ("png", "pdf"):
            fig.savefig(FIGURES / f"assembly_quay_zoom_{key}{prod.SUFFIX}.{ext}", dpi=600)
        plt.close(fig)
        print(FIGURES / f"assembly_quay_zoom_{key}{prod.SUFFIX}.png")
    combined()


def combined():
    """Paper figure (user, 2026-11-19): both ports in one figure, Port-la-Nouvelle (a-c) above
    Ferrol (d-f), legend once, under the Ferrol overview. Output: assembly_quay_zoom_combined."""
    rows = [(k, PORTS[k]) for k in ("pln", "ferrol")]
    hs = [max(row_size(P)) for _, P in rows]
    W = max(width(P) for _, P in rows)
    H = GEO["T"] + hs[0] + GEO["B"] + GEO["T"] + hs[1] + GEO["B"]
    fig = plt.figure(figsize=(W, H))
    xo1, ow1 = draw_row(fig, W, H, GEO["T"], *rows[0], "abc")
    legend(fig, W, H, xo1, ow1, GEO["T"] + ow1 + 0.1, GEO["T"] + hs[0])   # under the PLN overview too (user, 2026-12-02)
    top2 = GEO["T"] + hs[0] + GEO["B"] + GEO["T"]
    xo, ow = draw_row(fig, W, H, top2, *rows[1], "def")
    legend(fig, W, H, xo, ow, top2 + ow + 0.1, H - GEO["B"])   # under the Ferrol overview again (2026-12-02)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"assembly_quay_zoom_combined{prod.SUFFIX}.{ext}", dpi=600)
    plt.close(fig)
    print(FIGURES / f"assembly_quay_zoom_combined{prod.SUFFIX}.png")


if __name__ == "__main__":
    combined() if sys.argv[1:] == ["combined"] else main()
