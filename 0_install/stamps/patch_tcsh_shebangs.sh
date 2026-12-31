#!/usr/bin/env bash
# Make the tcsh/csh scripts in StaMPS and the ISCE2->StaMPS bridge runnable
# on a box where tcsh is a conda package rather than a system one.
#
# THE PROBLEM
#   StaMPS and the prepStackToStaMPS bridge are largely tcsh, and every one of
#   those scripts carries an absolute shebang:
#       #!/bin/tcsh -f
#       #!/bin/csh -f
#   Neither /bin/tcsh nor /bin/csh exists on this machine. tcsh comes from
#   conda-forge and lives at $CONDA_PREFIX/bin/tcsh, because there is no sudo
#   here and apt is unavailable.
#
#   The failure is loud but misleading:
#       .../make_single_reference_stack_isce: /bin/tcsh: bad interpreter
#   which reads like a missing package rather than a wrong path.
#
#   Invoking the entry point as `tcsh <script>` does not fix it. These scripts
#   call each other -- 8 in the bridge, 98 in StaMPS/bin -- so the shebang is
#   consulted again on every internal call.
#
# THE FIX
#   Rewrite the shebang to resolve tcsh through PATH:
#       #!/bin/tcsh -f   ->  #!/usr/bin/env -S tcsh -f
#       #!/bin/csh -f    ->  #!/usr/bin/env -S tcsh -f
#   `env -S` is what allows the trailing -f to survive; plain `env tcsh -f`
#   would pass "tcsh -f" as a single command name. It needs coreutils >= 8.30
#   (Ubuntu 22.04 ships 8.32).
#
#   csh is mapped onto tcsh deliberately: tcsh is a superset, it is what is
#   installed, and StaMPS upstream is developed against tcsh anyway.
#
# Idempotent: a script already pointing at env is left alone, so this is safe
# to re-run after reinstalling StaMPS or the env.
#
# NOT `set -u`: conda activation scripts dereference unbound variables.
set -eo pipefail

ENVDIR="${CONDA_PREFIX:-/home/hiro/miniforge3/envs/insar}"
STAMPS_DIR="${STAMPS:-/home/hiro/StaMPS}"
BRIDGE="${ENVDIR}/share/isce2/prepStackToStaMPS/bin"

command -v tcsh >/dev/null || {
    echo "FATAL: tcsh is not on PATH. Install it first:" >&2
    echo "    mamba install -y -c conda-forge tcsh" >&2
    exit 1
}
echo "tcsh: $(command -v tcsh)"

patched=0
skipped=0
scanned=0

patch_dir () {
    local dir="$1"
    [ -d "$dir" ] || { echo "  (absent, skipping): $dir"; return 0; }
    echo "  $dir"
    local f first
    for f in "$dir"/*; do
        [ -f "$f" ] || continue
        first=$(head -1 "$f" 2>/dev/null | tr -d '\r')
        case "$first" in
            '#!/bin/tcsh -f'|'#!/bin/csh -f')
                sed -i '1s|.*|#!/usr/bin/env -S tcsh -f|' "$f"
                patched=$((patched + 1)) ;;
            '#!/bin/tcsh'|'#!/bin/csh')
                sed -i '1s|.*|#!/usr/bin/env tcsh|' "$f"
                patched=$((patched + 1)) ;;
            '#!/usr/bin/env -S tcsh -f'|'#!/usr/bin/env tcsh')
                skipped=$((skipped + 1)) ;;
        esac
        scanned=$((scanned + 1))
    done
}

echo "scanning:"
patch_dir "$BRIDGE"
patch_dir "$STAMPS_DIR/bin"

echo
echo "scanned $scanned file(s): patched $patched, already correct $skipped"

echo
echo "verifying nothing still points at a missing interpreter:"
# -I skips binary files. StaMPS/bin holds the compiled helpers (calamp,
# selpsc_patch, ...) alongside the scripts, and grepping those emits null-byte
# warnings and a non-zero status that has nothing to do with shebangs.
left=$(grep -lI '^#!/bin/[t]*csh' "$BRIDGE"/* "$STAMPS_DIR"/bin/* 2>/dev/null | wc -l)
echo "  remaining /bin/tcsh or /bin/csh shebangs: $left"
[ "$left" -eq 0 ] || { echo "FATAL: $left script(s) not patched" >&2; exit 1; }

echo
echo "smoke test:"
if [ -x "$BRIDGE/mt_prep_isce" ]; then
    # No arguments: expected to print usage and fail. What matters is that the
    # interpreter resolves at all rather than "bad interpreter".
    out=$("$BRIDGE/mt_prep_isce" 2>&1 | head -3 || true)
    case "$out" in
        *"bad interpreter"*) echo "  FAILED: $out"; exit 1 ;;
        *) echo "  mt_prep_isce interpreter resolves" ;;
    esac
fi
echo "done."
