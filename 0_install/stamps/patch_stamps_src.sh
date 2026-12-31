#!/usr/bin/env bash
# =====================================================================
#  Fix a latent bug in the StaMPS C++ sources that modern GCC turns fatal.
#
#  calamp.c, selpsc_patch.c and selsbc_patch.c declare their byte-swap
#  helpers as `int` but never return a value:
#
#       int cfloatswap( complex<float>* f )
#       {
#           ...
#           f[0]=f2;
#       }                 <-- falls off the end
#
#  Falling off the end of a non-void function is undefined behaviour in
#  C++. Older compilers happened to emit a normal return; GCC 11 at -O3
#  treats the path as unreachable and emits a trap instruction, so the
#  program dies with SIGSEGV the moment a swap function is called.
#
#  That happens on every run, because mt_prep_snap invokes calamp and
#  selpsc_patch with byteswap = 1 -- the only code path that calls them.
#  Symptom: "Segmentation fault (core dumped)" from calamp, then
#  "Error opening file pscands.1.ij" from everything downstream.
#
#  The fix is to return a value. This script rewrites each affected file
#  from a pristine .orig copy, so it is safe to run repeatedly.
#
#  Upstream: dbekaert/StaMPS, unchanged since 2019.
# =====================================================================

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

SRC="$STAMPS_DIR/src"
[ -d "$SRC" ] || die "StaMPS source directory not found: $SRC"

patched=0
for f in calamp.c selpsc_patch.c selsbc_patch.c; do
    path="$SRC/$f"
    [ -f "$path" ] || { warn "$f not found, skipping"; continue; }

    # Keep one pristine copy, and always patch from it so re-runs are
    # idempotent rather than cumulative.
    if [ ! -f "$path.orig" ]; then
        cp "$path" "$path.orig"
    fi

    # Every affected helper ends with `f[0]=f2;` as its last statement.
    # Some files are CRLF, hence the optional \r.
    sed -E 's/^(  f\[0\]=f2;)\r?$/\1\n  return 0;/' "$path.orig" > "$path"

    n=$(grep -c '^  return 0;$' "$path" || true)
    log "$f: added $n return statement(s)"
    patched=$((patched + n))
done

[ "$patched" -gt 0 ] || die "no return statements were added -- source layout may have changed upstream"

log "Patched $patched call sites across 3 files"

# ---------------------------------------------------------------------
# matlab/ps_select.m: typo in the gamma_stdev_reject > 0 branch (line 236,
# 4.0b6): logit(sfprintf(...)). sfprintf does not exist, so any run with
# gamma_stdev_reject > 0 dies in step 3 with "Unrecognized function or
# variable 'sfprintf'". Found 2026-11-06 by the sens30 sweep. Fix: sprintf.
# ---------------------------------------------------------------------
PSSEL="$STAMPS_DIR/matlab/ps_select.m"
if [ -f "$PSSEL" ]; then
    [ -f "$PSSEL.orig" ] || cp "$PSSEL" "$PSSEL.orig"
    sed 's/logit(sfprintf(/logit(sprintf(/' "$PSSEL.orig" > "$PSSEL"
    log "ps_select.m: $(grep -c 'logit(sprintf(.*pps rejection' "$PSSEL") sfprintf typo(s) fixed"
else
    warn "ps_select.m not found, skipping"
fi
