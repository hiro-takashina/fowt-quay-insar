#!/usr/bin/env bash
# Build StaMPS 4.0b6 (commit c159eb8 of dbekaert/StaMPS) and triangle, with the fixes needed for an ISCE2 stack
# on a recent Linux. No sudo needed: compilers, tcsh and snaphu come from the insar conda env.
#   bash 0_install/stamps/install_stamps.sh          (STAMPS=<dir> to install elsewhere than ~/StaMPS)
# MATLAB is not installed by this script; StaMPS needs it on PATH.
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${MINIFORGE:-$HOME/miniforge3}/etc/profile.d/conda.sh"
set +u; conda activate insar; set -u
source "$HERE/_common.sh"

[ -d "$STAMPS_DIR/.git" ] || git clone https://github.com/dbekaert/StaMPS.git "$STAMPS_DIR"
git -C "$STAMPS_DIR" checkout -q c159eb8
bash "$HERE/patch_stamps_src.sh"                 # missing returns that gcc -O3 turns into traps
make -C "$STAMPS_DIR/src" clean
make -C "$STAMPS_DIR/src" install
bash "$HERE/patch_tcsh_shebangs.sh"              # /bin/tcsh -> the conda tcsh, StaMPS and the ISCE bridge
bash "$HERE/patch_stamps_isce_matlab.sh"         # ps_load_initial_isce: ISCE2 reference/ naming

# triangle (StaMPS step 7): K&R C, needs -std=gnu89 with gcc >= 15
mkdir -p "$HOME/.local/bin" /tmp/triangle_src
curl -fsSL -o /tmp/triangle_src/triangle.zip http://www.netlib.org/voronoi/triangle.zip
(cd /tmp/triangle_src && unzip -oq triangle.zip && gcc -O2 -DLINUX -DNO_TIMER -std=gnu89 -w -o "$HOME/.local/bin/triangle" triangle.c -lm)

cat > "$STAMPS_DIR/StaMPS_CONFIG.bash" <<CFG
export STAMPS="$STAMPS_DIR"
export MATLABPATH="\$STAMPS/matlab:\${MATLABPATH:-}"
export PATH="\$PATH:\$STAMPS/bin:$HOME/.local/bin:$CONDA_PREFIX/share/isce2/prepStackToStaMPS/bin"
export LC_NUMERIC=C.UTF-8 LC_TIME=C.UTF-8
CFG
log "done. Add to ~/.bashrc:  source $STAMPS_DIR/StaMPS_CONFIG.bash"
