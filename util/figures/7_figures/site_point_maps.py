"""Paper figures: measurement points, their temporal coherence and their height
error, as tables of maps.

Rows: Port-la-Nouvelle assembly stack (T132, 2025-2026), Port-la-Nouvelle
benchmark stack (T132, 2019-2023), and Ferrol (T147, 2019-2023; its single
stack covers both the 2019 assembly and the EGMS period). Columns: StaMPS,
SARvey and, where it applies, EGMS L2a. All runs are the publication runs.

Figure 1 (site_points_map): point type. StaMPS points are all PS. SARvey points
  are split by MiaplPy's maskPS flag, EGMS points by mp_type (0 = PS).
Figure 2 (site_coherence_map): each package's own point-quality measure, which
  is not comparable between packages: StaMPS gamma_x (coh_ps, Eq. 6), SARvey
  temporal phase coherence (temporal_coherence.h5, Eq. 7), EGMS
  temporal_coherence (model fit).
Figure 3 (site_heighterr_map): height (DEM) error. SARvey: demerr from
  sarvey.utils.estimateParameters on the exported points, as in sarvey_export.
  StaMPS: look-angle error K_ps_uw (step 7, scla2.mat), in rad per metre of
  perpendicular baseline. It is the whole error, not a residual: ps_unwrap adds
  the step-2 K_ps back before unwrapping, and ps_plot('d') shows K_ps_uw alone.
  Converted to metres by StaMPS' own relation
  dh = K lambda R sin(theta) / (4 pi), with theta the incidence angle (inc2.mat)
  and R the slant range from a spherical Earth (R_E 6371 km, orbit 693 km).
  EGMS L2a has no height error, so this figure has no EGMS column.
  The PLN assembly row has no EGMS panel: the 2020-2025 release, listed by the
  archive on 2026-10-30, covers 2025 but has not been downloaded.
  SIGN: SARvey's demerr is plotted with its sign FLIPPED, so that both columns
  show the scatterer height above the DEM. On co-located pixels the two packages
  agree in size with opposite sign (Ferrol T147 r = -0.99, slope -1.00; PLN
  benchmark r = -0.72). StaMPS' sign is the physical one: it is positive on the
  new Port-la-Nouvelle mole, where GLO-30 predates the mole and shows sea.

Backgrounds: Sentinel-2 true-colour chips, lightened, dated within each stack:
  PLN assembly 2025-10-30, PLN benchmark 2021-06-16 (the _pre chip set, whose
  3 km frame sits about 300 m west of the assembly one), Ferrol 2020-03-28.

Output: site_points_map, site_coherence_map, site_heighterr_map (.png 600 dpi,
.pdf) in FIGURES.

Usage (WSL, insar env):  python site_point_maps.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

for _p in Path(__file__).resolve().parents:
    if (_p / "paths.py").exists():
        sys.path.insert(0, str(_p))
        break
from paths import EGMS_DATA, FIGURES, PROC_OUTPUTS, RAW_INPUTS, RAW_OUTPUTS  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ops_common as oc  # noqa: E402

import h5py  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pyproj import Transformer  # noqa: E402
import rasterio  # noqa: E402
import scipy.io as sio  # noqa: E402

D = oc.D
S2 = RAW_INPUTS / "data" / "s2"
STAMPS_OUT = RAW_OUTPUTS / "stamps"
ROWS = [
    dict(label="Port-la-Nouvelle\nassembly\nT132, 2025–2026", zone=31,
         stamps=(STAMPS_OUT / "pln_T132_assembly", f"{D}/stamps_T132/INSAR_20251028"),
         sarvey=(f"{D}/sarvey_T132_assembly_pub", "coh70"),
         egms=None, s2=S2 / "port_la_nouvelle_outerquay" / "2025-10-30_TCI.tif"),
    dict(label="Port-la-Nouvelle\nbenchmark\nT132, 2019–2023", zone=31,
         stamps=(STAMPS_OUT / "pln_T132_val_pub", f"{D}/stamps_T132_val/INSAR_20210709"),
         sarvey=(f"{D}/sarvey_T132_val_pub", "coh80"),
         egms=EGMS_DATA / "port_la_nouvelle_egms_T132_IW3_2019-2023_mole_r3000.csv",
         s2=S2 / "port_la_nouvelle_outerquay_pre" / "2021-06-16_TCI.tif"),
    dict(label="Ferrol\nassembly and benchmark\nT147, 2019–2023", zone=29,
         stamps=(STAMPS_OUT / "ferrol_T147_pub", f"{D}/stamps_T147/INSAR_20210628"),
         sarvey=(f"{D}/sarvey_T147_pub", "coh80"),
         egms=EGMS_DATA / "ferrol_fene_egms_T147_IW2_r2000.csv",
         s2=S2 / "ferrol_fene" / "2020-03-28_TCI.tif"),
]
C_PS, C_DS = "#D55E00", "#0072B2"
MS = 1.0                                # marker area, pt^2
LIGHTEN = 0.55                          # blend of the S2 chip towards white
R_E, H_ORB = 6371e3, 693e3              # spherical Earth and Sentinel-1 orbit height, m
LAMBDA = oc.LAMBDA_MM / 1000.0          # m
HERR_LIM = 20.0                         # height-error colour limit, m

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.8,
                     "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.5,
                     "ytick.minor.size": 1.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def slant_range(inc):
    """Slant range for an incidence angle, spherical Earth."""
    return -R_E * np.cos(inc) + np.sqrt((R_E + H_ORB) ** 2 - (R_E * np.sin(inc)) ** 2)


def load_stamps(export_dir, insar_dir):
    """Exported PS with gamma_x and total look-angle error converted to metres."""
    ex = pd.read_csv(export_dir / "export" / "ps_velocity.csv")
    ps = sio.loadmat(f"{insar_dir}/ps2.mat", variable_names=["lonlat"])
    pm = sio.loadmat(f"{insar_dir}/pm2.mat", variable_names=["coh_ps"])
    scla = sio.loadmat(f"{insar_dir}/scla2.mat", variable_names=["K_ps_uw"])
    inc = sio.loadmat(f"{insar_dir}/inc2.mat", variable_names=["inc"])["inc"].ravel()
    key = pd.Series(np.arange(len(ps["lonlat"])),
                    index=np.round(ps["lonlat"][:, 0], 5) * 1e6 + np.round(ps["lonlat"][:, 1], 5))
    key = key[~key.index.duplicated()]
    j = key.reindex(np.round(ex.lon.to_numpy(), 5) * 1e6 + np.round(ex.lat.to_numpy(), 5)).to_numpy()
    good = np.isfinite(j)
    j = j[good].astype(int)
    K = scla["K_ps_uw"].ravel()[j]
    th = inc[j]
    herr = K * LAMBDA * slant_range(th) * np.sin(th) / (4 * np.pi)
    print(f"  StaMPS {export_dir.name}: {good.sum()}/{len(ex)} exported PS matched; "
          f"incidence {np.degrees(th.min()):.1f}-{np.degrees(th.max()):.1f} deg")
    return dict(lon=ex.lon.to_numpy()[good], lat=ex.lat.to_numpy()[good], ps=np.ones(good.sum(), bool),
                coh=pm["coh_ps"].ravel()[j], herr=herr)


def load_sarvey(run, p2, epsg):
    """SARvey points with maskPS, temporal phase coherence and DEM error."""
    from sarvey import utils as ut
    from sarvey.objects import Points
    lon, lat, _, _ = oc.load_sarvey(run, epsg, p2=p2)
    inp = json.load(open(f"{run}/config.json"))["general"]["input_path"].rstrip("/")
    with h5py.File(f"{run}/coordinates_utm.h5") as h:
        sh = h["coord_utm"].shape[1:]
    log = logging.getLogger("sarvey")
    log.setLevel(logging.WARNING)
    pts = Points(file_path=f"{run}/p2_{p2}_ts.h5", logger=log)
    pts.open(input_path=inp)
    cxy = pts.coord_xy.astype(int)
    ok = (cxy[:, 0] >= 0) & (cxy[:, 0] < sh[0]) & (cxy[:, 1] >= 0) & (cxy[:, 1] < sh[1])
    _, demerr, _, _, _, _ = ut.estimateParameters(obj=pts, ifg_space=False)
    cxy = cxy[ok]
    with h5py.File(f"{inp.rsplit('/', 1)[0]}/maskPS.h5") as h:
        ps = h["mask"][()].astype(bool)[cxy[:, 0], cxy[:, 1]]
    with h5py.File(f"{run}/temporal_coherence.h5") as h:
        tpc = h["temp_coh"][()][cxy[:, 0], cxy[:, 1]]
    assert len(ps) == len(lon)
    # sign flipped: height above the DEM, as StaMPS (see the module docstring)
    return dict(lon=np.asarray(lon), lat=np.asarray(lat), ps=ps, coh=tpc,
                herr=-np.asarray(demerr).ravel()[ok])


def load_egms(path):
    e = pd.read_csv(path)
    return dict(lon=e.longitude.to_numpy(), lat=e.latitude.to_numpy(), ps=e.mp_type.to_numpy() == 0,
                coh=e.temporal_coherence.to_numpy(), herr=None)


def background(ax, path):
    with rasterio.open(path) as src:
        img = np.moveaxis(src.read(), 0, -1).astype(float) / 255.0
        b = src.bounds
    ax.imshow(1.0 - LIGHTEN * (1.0 - img), extent=(b.left, b.right, b.bottom, b.top), interpolation="nearest")
    ax.set_xlim(b.left, b.right); ax.set_ylim(b.bottom, b.top); ax.set_aspect("equal")
    return b


def axes_style(ax, zone, first_col, last_row):
    km = FuncFormatter(lambda v, _: f"{v / 1000:g}")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(1000))
        axis.set_minor_locator(MultipleLocator(250))
        axis.set_major_formatter(km)
    ax.tick_params(labelsize=6.5, pad=1.5)
    if not first_col:
        ax.set_yticklabels([])
    if last_row:
        ax.set_xlabel("Easting (km)", fontsize=7, labelpad=1)


def note(ax, text):
    ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", ha="left", fontsize=6.5,
            bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="none", alpha=0.85))


def table(cols, title_note=None):
    nr, nc = len(ROWS), len(cols)
    fig, axs = plt.subplots(nr, nc, figsize=(0.95 + 2.05 * nc, 2.2 * nr + 0.55), squeeze=False,
                            gridspec_kw=dict(wspace=0.05, hspace=0.08), layout="constrained")
    for c, name in enumerate(cols):
        axs[0, c].set_title(name, fontsize=8.5, pad=4)
    return fig, axs


def row_label(ax, row):
    ax.set_ylabel(row["label"] + f"\nNorthing (km, UTM {row['zone']}N)", fontsize=7, labelpad=2)


def empty(ax, text):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", fontsize=7.5, color="#555555")


def draw(fig_kind, data):
    cols = ["StaMPS", "SARvey", "EGMS L2a"] if fig_kind != "herr" else ["StaMPS", "SARvey"]
    fig, axs = table(cols)
    mappable = None
    for r, row in enumerate(ROWS):
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:326{row['zone']}", always_xy=True)
        for c, name in enumerate(cols):
            ax = axs[r, c]
            d = data[r].get(name)
            if d is None:
                # EGMS 2020-2025 covers most of this stack but is not downloaded
                empty(ax, "EGMS 2020–2025\nnot processed\nin this study")
                continue
            b = background(ax, row["s2"])
            x, y = to_utm.transform(d["lon"], d["lat"])
            k = (x >= b.left) & (x <= b.right) & (y >= b.bottom) & (y <= b.top)
            if fig_kind == "points":
                ax.scatter(x[k & ~d["ps"]], y[k & ~d["ps"]], s=MS, c=C_DS, lw=0, rasterized=True)
                ax.scatter(x[k & d["ps"]], y[k & d["ps"]], s=MS, c=C_PS, lw=0, rasterized=True)
                n_ps, n_ds = (k & d["ps"]).sum(), (k & ~d["ps"]).sum()
                note(ax, f"PS {n_ps}" + (f"\nDS {n_ds}" if n_ds else ""))
            else:
                v = d["coh"] if fig_kind == "coh" else d["herr"]
                kk = k & np.isfinite(v)
                o = np.argsort(v[kk] if fig_kind == "coh" else np.abs(v[kk]))
                xs, ys, vs = x[kk][o], y[kk][o], v[kk][o]
                if fig_kind == "coh":
                    mappable = ax.scatter(xs, ys, s=MS, c=vs, cmap="viridis", vmin=0, vmax=1, lw=0,
                                          rasterized=True)
                    note(ax, f"n {kk.sum()}\nmedian {np.median(vs):.2f}")
                else:
                    mappable = ax.scatter(xs, ys, s=MS, c=vs, cmap="RdBu_r", vmin=-HERR_LIM, vmax=HERR_LIM,
                                          lw=0, rasterized=True)
                    note(ax, f"n {kk.sum()}\nmedian |dh| {np.median(np.abs(vs)):.1f} m")
            axes_style(ax, row["zone"], c == 0, r == len(ROWS) - 1)
            if c == 0:
                row_label(ax, row)
    if fig_kind == "points":
        handles = [Line2D([], [], ls="", marker="o", ms=4, mfc=C_PS, mec="none", label="Persistent scatterer (PS)"),
                   Line2D([], [], ls="", marker="o", ms=4, mfc=C_DS, mec="none", label="Distributed scatterer (DS)")]
        fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    else:
        cb = fig.colorbar(mappable, ax=axs, location="bottom", shrink=0.5, pad=0.01, aspect=40,
                          extend="neither" if fig_kind == "coh" else "both")
        cb.set_label("Temporal coherence (package-specific)" if fig_kind == "coh" else "Height error (m)",
                     fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
    name = {"points": "site_points_map", "coh": "site_coherence_map", "herr": "site_heighterr_map"}[fig_kind]
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=600)
    plt.close(fig)
    print(FIGURES / f"{name}.pdf")


def main():
    data = []
    for row in ROWS:
        print(row["label"].replace("\n", " "))
        d = {"StaMPS": load_stamps(*row["stamps"]),
             "SARvey": load_sarvey(*row["sarvey"], f"EPSG:326{row['zone']}"),
             "EGMS L2a": load_egms(row["egms"]) if row["egms"] else None}
        for k, v in d.items():
            if v is not None:
                h = v["herr"]
                print(f"  {k:9s} n {len(v['lon']):6d}  PS {v['ps'].sum():6d}  coh median {np.nanmedian(v['coh']):.2f}"
                      + (f"  |dh| median {np.nanmedian(np.abs(h)):.1f} m, p98 {np.nanpercentile(np.abs(h), 98):.1f} m"
                         if h is not None else ""))
        data.append(d)
    for kind in ("points", "coh", "herr"):
        draw(kind, data)


if __name__ == "__main__":
    main()
