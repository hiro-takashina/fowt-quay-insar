#!/usr/bin/env bash
# =====================================================================
#  Reconcile StaMPS 4.0b6 with the newer ISCE2 "reference" terminology.
#
#  The ISCE->StaMPS bridge shipped with isce2 2.6.5 uses "reference" where
#  StaMPS 4.0b6 still says "master". Two places break as a result, both
#  only on an ISCE stack:
#
#  1. FILE NAME. mt_extract_info_isce writes reference_day.1.in, but
#     ps_load_initial_isce.m loads master_day.1.in:
#
#         Unable to find file or directory '../master_day.1.in'
#
#     Handled by symlinking, not patched here -- see run_stamps_isce.sh.
#
#  2. REFERENCE DIRECTORY NAME. calamp.out lists one SLC per line, and
#     ps_load_initial_isce.m recovers each acquisition date from the path:
#
#         aa=strread(calfile{i},'%s','delimiter','/');
#         bb=str2num(aa{end}(1:8));            % "secondary.slc" -> []
#         if isempty(bb)
#             bb=str2num(aa{end-1}(1:8));      % "20210603"      -> ok
#         end
#
#     For a secondary that works: the parent directory is the date. For
#     the reference the path is .../reference/reference.slc, so BOTH
#     lookups return empty and the assignment dies:
#
#         Unable to perform assignment because the left and right sides
#         have a different number of elements.
#         Error in ps_load_initial_isce (line 126): caldate(i)=bb;
#
#     There is a catch block for exactly this, but it tests for the OLD
#     directory name ('master') and never fires on 'reference'. It also
#     cannot fire anyway: str2num returns [] rather than throwing, so no
#     exception reaches the catch.
#
#     The fix labels that entry with the reference date. That is not a
#     fudge -- the very next line drops it:
#
#         not_master_ix = caldate ~= master_day_yyyymmdd;
#
#     The reference epoch has no amplitude calibration constant to
#     contribute, so naming it correctly and letting the existing filter
#     remove it is precisely the intended behaviour.
#
#  Keeps a pristine .orig and re-patches from it, so it is safe to re-run.
# =====================================================================

set -euo pipefail

STAMPS_DIR="${STAMPS:-/home/hiro/StaMPS}"
F="$STAMPS_DIR/matlab/ps_load_initial_isce.m"

log()  { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
die()  { printf '[%s] ERROR: %s\n' "$(date '+%H:%M:%S')" "$*" >&2; exit 1; }

[ -f "$F" ] || die "not found: $F"

if [ ! -f "$F.orig" ]; then
    cp -p "$F" "$F.orig"
    log "saved pristine copy: $F.orig"
fi
cp -p "$F.orig" "$F"

grep -q 'caldate(i)=bb;' "$F" || die "anchor 'caldate(i)=bb;' not found in $F"

python3 - "$F" <<'PY'
import sys, re
path = sys.argv[1]
src = open(path).read()

anchor = "        caldate(i)=bb;"
if "ISCE2 >= 2.6 names the reference" in src:
    print("already patched"); sys.exit(0)
if anchor not in src:
    sys.exit("anchor not found")

patch = """        if isempty(bb)
            % ISCE2 >= 2.6 names the reference directory 'reference'
            % (older versions: 'master'), so neither the file name nor its
            % parent carries a date and both str2num calls above return [].
            % This entry IS the reference epoch, and not_master_ix on the
            % next lines drops it, so label it as such.
            if any(strcmpi(aa{end-1}, {'reference','master'}))
                bb = master_day_yyyymmdd;
            else
                error('ps_load_initial_isce:noDate', ...
                      'cannot parse an acquisition date from %s', calfile{i});
            end
        end
        caldate(i)=bb;"""

src = src.replace(anchor, patch, 1)
open(path, "w").write(src)
print("patched")
PY

log "verifying..."
grep -q "ISCE2 >= 2.6 names the reference" "$F" || die "patch did not apply"
log "done: $F"
log ""
log "Revert with:  cp -p $F.orig $F"
