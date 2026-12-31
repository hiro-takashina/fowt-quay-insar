# Sourced by the patch scripts: logging and the StaMPS location.
set -euo pipefail
log()  { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
warn() { printf '[%s] WARNING: %s\n' "$(date '+%H:%M:%S')" "$*" >&2; }
die()  { printf '[%s] ERROR: %s\n'   "$(date '+%H:%M:%S')" "$*" >&2; exit 1; }
STAMPS_DIR="${STAMPS:-$HOME/StaMPS}"
STAMPS="$STAMPS_DIR"; export STAMPS STAMPS_DIR
