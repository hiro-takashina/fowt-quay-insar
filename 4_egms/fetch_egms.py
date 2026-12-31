"""Download the EGMS L2a products (2020-2025 release) used as the benchmark reference.

    python fetch_egms.py token.json            # download into egms/data/
    python fetch_egms.py token.json --dry-run  # list the files only

token.json is a CLMS service key: register at https://land.copernicus.eu and create a personal
API token (https://eea.github.io/clms-api-docs/authentication.html). Needs requests and pyjwt.
"""
import argparse
import json
import time
from pathlib import Path

import jwt
import requests

API = "https://egms.land.copernicus.eu/insar-api/archive"
RELEASE = "2020-2025"
# site: (bbox lon/lat min, lon/lat max, files)
FILES = {
    "pln": ((3.03, 43.00), (3.09, 43.04),
            ["EGMS_L2a_132_0252_IW3_VV_2020_2025_1.zip", "EGMS_L2a_132_0253_IW3_VV_2020_2025_1.zip"]),
    "ferrol": ((-8.36, 43.44), (-8.30, 43.48),
               ["EGMS_L2a_147_0255_IW2_VV_2020_2025_1.zip", "EGMS_L2a_147_0256_IW2_VV_2020_2025_1.zip"]),
}


def token(key):
    now = int(time.time())
    claim = {"iss": key["client_id"], "sub": key["user_id"], "aud": key["token_uri"], "iat": now, "exp": now + 3600}
    r = requests.post(key["token_uri"], timeout=90, headers={"Accept": "application/json"},
                      data={"grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                            "assertion": jwt.encode(claim, key["private_key"], algorithm="RS256")})
    r.raise_for_status()
    return {"Authorization": f"Bearer {r.json()['access_token']}", "Accept": "application/json"}


def search(hdr, lo, hi):
    q = {"id": None, "bbox": [list(lo), list(hi)], "levels": ["L2a"], "releases": [RELEASE]}
    r = requests.post(f"{API}/search", headers=hdr, data=json.dumps(q), timeout=180)
    r.raise_for_status()
    return r.json()


ap = argparse.ArgumentParser()
ap.add_argument("key", type=Path)
ap.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
key = json.loads(a.key.read_text())

for site, (lo, hi, names) in FILES.items():
    for name in names:
        out = a.out / site / name
        if out.exists():
            continue
        hdr = token(key)          # tokens expire within minutes, so one per file
        res = search(hdr, lo, hi)
        hit = next((h for h in res["hits"] if h["filename"] == name), None)
        print(site, name, f"{int(hit['filesize']) / 1e6:.0f} MB" if hit else "NOT FOUND")
        if a.dry_run or not hit:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(f"{API}/download/{name}?id={res['id']}", headers=hdr, stream=True, timeout=1800) as r:
            r.raise_for_status()
            with open(out.with_suffix(".part"), "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        out.with_suffix(".part").rename(out)
