#!/usr/bin/env bash
# Build the two conda environments on Linux or WSL (no sudo needed).
#   bash 0_install/install.sh            create insar and s1burst from the short specs
#   LOCK=1 bash 0_install/install.sh     create them from the pinned exports (*_lock.yml)
# Afterwards, for StaMPS:  bash 0_install/stamps/install_stamps.sh   (needs MATLAB)
# Check everything with:   bash 0_install/check_env.sh
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MF="${MINIFORGE:-$HOME/miniforge3}"
for t in curl git tar; do command -v "$t" >/dev/null || { echo "FATAL: $t is missing"; exit 1; }; done
if [ ! -x "$MF/bin/conda" ]; then
    echo "--- installing miniforge into $MF ---"
    curl -fsSL -o /tmp/miniforge.sh \
        "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
    bash /tmp/miniforge.sh -b -p "$MF"; rm -f /tmp/miniforge.sh
fi
source "$MF/etc/profile.d/conda.sh"
sfx=""; [ "${LOCK:-0}" = 1 ] && sfx="_lock"
for env in insar s1burst; do
    if conda env list | awk '{print $1}' | grep -qx "$env"; then
        echo "--- env $env exists, left as it is ---"
    else
        echo "--- creating env $env from $env$sfx.yml ---"
        conda env create -n "$env" -f "$HERE/$env$sfx.yml"
    fi
done
if [ -z "$sfx" ]; then
    echo "--- SARvey and MiaplPy from git ---"
    conda run -n insar python -m pip install "git+https://github.com/luhipi/sarvey.git@v1.3.0" \
        || conda run -n insar python -m pip install "git+https://github.com/luhipi/sarvey.git"
    conda run -n insar python -m pip install --no-build-isolation "git+https://github.com/insarlab/MiaplPy.git"
fi
bash "$HERE/check_env.sh"
