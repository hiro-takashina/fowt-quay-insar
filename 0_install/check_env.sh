#!/usr/bin/env bash
# Report what is installed. Exits non-zero if a package the paper chain needs is missing.
set -o pipefail
MF="${MINIFORGE:-$HOME/miniforge3}"
source "$MF/etc/profile.d/conda.sh"
bad=0
conda run -n insar python - <<'PY' || bad=1
import importlib, sys
fail = 0
for m in ("isce", "mintpy", "miaplpy", "sarvey", "h5py", "rasterio", "cartopy", "pyproj", "shapely", "scipy", "pandas"):
    try:
        mod = importlib.import_module(m)
        print(f"insar    {m:10s} {getattr(mod, '__version__', 'installed')}")
    except Exception as e:
        fail = 1
        print(f"insar    {m:10s} MISSING ({type(e).__name__}: {e})")
sys.exit(fail)
PY
conda run -n insar bash -c 'for t in sarvey miaplpyApp.py snaphu stackSentinel.py tcsh; do printf "insar    %-16s %s\n" $t "$(command -v $t || echo MISSING)"; done'
conda run -n s1burst python -c 'import asf_search, burst2safe, eof; print("s1burst  asf_search", asf_search.__version__, "burst2safe and sentineleof present")' || bad=1
[ -d "${STAMPS:-$HOME/StaMPS}" ] && echo "StaMPS   ${STAMPS:-$HOME/StaMPS}" || echo "StaMPS   not installed (0_install/stamps/install_stamps.sh)"
command -v matlab >/dev/null && echo "MATLAB   $(command -v matlab)" || ls -d /usr/local/MATLAB/*/bin/matlab 2>/dev/null | sed 's/^/MATLAB   /' || echo "MATLAB   not found (StaMPS only)"
exit $bad
