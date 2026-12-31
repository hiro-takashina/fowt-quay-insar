"""Download the Sentinel-1 burst SLCs (VV) of the paper's stacks from ASF.

    python download_bursts.py pln_benchmark          # one stack group
    python download_bursts.py all --dry-run          # list what would be downloaded

Needs asf_search and NASA Earthdata credentials in ~/.netrc. Bursts go to bursts/<site>_<track>/;
burst2safe turns them into SAFEs for ISCE2 topsStack. Each stack is one burst per date.
"""
import argparse
from pathlib import Path

import asf_search as asf

# group: [(track, fullBurstID, first date, last date)]
STACKS = {
    "pln_benchmark": [(132, "132_281630_IW3", "2020-12-11", "2025-11-27")],
    "ferrol_benchmark": [(147, "147_313853_IW2", "2020-12-06", "2025-11-28")],
    "pln_monitoring": [(132, "132_281630_IW3", "2025-01-01", "2026-06-30"),
                       (37, "037_078145_IW2", "2025-01-01", "2026-06-30")],
    "ferrol_monitoring": [(147, "147_313853_IW2", "2019-01-15", "2020-10-31"),
                          (125, "125_267159_IW2", "2019-01-15", "2020-10-31")],
}

ap = argparse.ArgumentParser()
ap.add_argument("group", choices=[*STACKS, "all"])
ap.add_argument("--out", default="bursts")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

session = None if a.dry_run else asf.ASFSession()   # reads ~/.netrc
for g in (STACKS if a.group == "all" else [a.group]):
    for trk, bid, start, end in STACKS[g]:
        res = asf.search(dataset=asf.DATASET.SLC_BURST, fullBurstID=bid, polarization="VV",
                         start=f"{start}T00:00:00Z", end=f"{end}T23:59:59Z")
        dest = Path(a.out) / f"{g.split('_')[0]}_T{trk}"
        print(f"{g} T{trk} {bid}: {len(res)} bursts {start} to {end} -> {dest}")
        if a.dry_run:
            continue
        dest.mkdir(parents=True, exist_ok=True)
        for r in res:
            name = r.properties["fileName"]          # unique per date (the URL name is not)
            if not (dest / name).exists():
                r.download(path=str(dest), filename=name, session=session)
