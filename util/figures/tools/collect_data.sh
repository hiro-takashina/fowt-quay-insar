#!/usr/bin/env bash
# Copy the products the figure scripts read from the working tree into data/ (or $WES_DATA),
# keeping their tier-relative paths. data/ is not tracked by git; it is the part to archive
# separately (for example on Zenodo).
#   bash util/figures/tools/collect_data.sh [02_InSAR root]
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"   # repository root
SRC="${1:-$HERE/../02_InSAR}"
DST="${WES_DATA:-$HERE/data}"
n=0
c() { # c <path relative to the tree> ...   (file or directory)
  for r in "$@"; do
    if [ ! -e "$SRC/$r" ]; then echo "MISSING $r" >&2; continue; fi
    mkdir -p "$DST/$(dirname "$r")"; cp -r "$SRC/$r" "$DST/$(dirname "$r")/"; n=$((n + 1))
  done
}
SV=04_raw_outputs/sarvey; ST=04_raw_outputs/stamps
RUN=crop125_dam_apsoff_p90_net3_pl

# monitoring stacks, SARvey case G and StaMPS on the 125 x 500 px crop
for s in T132_asm T37_asm T147_asmx T125_asmx; do c $SV/${s}_pub25_$RUN; done
for s in pln_T132_asm pln_T37_asm ferrol_T147_asmx ferrol_T125_asmx; do
  for f in export_vd export_vd_ref ps2.mat bench_variant.txt filter_grid.txt unwrap_grid.txt aoi_mask.json \
           stamps_bench_parms_ug25.env; do
    [ -e "$SRC/$ST/${s}_px125x500/$f" ] && c $ST/${s}_px125x500/$f
  done
done
# benchmark stacks (EGMS 2020-2025 window)
for s in T132 T147; do c $SV/${s}_egms25_$RUN; done
for s in pln_T132 ferrol_T147; do
  for f in export_vd ps2.mat bench_variant.txt filter_grid.txt unwrap_grid.txt aoi_mask.json; do
    [ -e "$SRC/$ST/${s}_egms25_px125x500/$f" ] && c $ST/${s}_egms25_px125x500/$f
  done
done
# earlier 4 km Ferrol products: only their point positions are used, to fix the extent of the Ferrol quay area
for t in T147 T125; do
  c $SV/${t}_asm_pub25_sb/ps_timeseries.csv $ST/ferrol_${t}_asm_bench/export_vd/ps_timeseries.csv
done

# Sentinel-2 chips and sea masks
S2=01_raw_inputs/data/s2
c $S2/pln_sea_2025-01_2026-06.tif $S2/ferrol_sea_2019-01_2020-05.tif
for d in 2025-06-30 2025-09-18 2025-10-30; do c $S2/port_la_nouvelle/${d}_TCI.tif; done
for d in 2025-06-22 2025-06-30 2025-09-18 2025-10-30; do c $S2/port_la_nouvelle_outerquay/${d}_TCI.tif; done
for d in 2019-10-10 2019-12-26 2020-03-28; do c $S2/ferrol_fene/${d}_TCI.tif; done

# derived tables
P5=05_processed_outputs
c $P5/campaign_monitoring/s2_presence/s2_sites.csv $P5/campaign_monitoring/s2_presence_ferrol/s2_sites.csv
for t in T132 T37 T147_asmx T125_asmx; do c $P5/parameter_assessment/px125x500/psds_crop_$t.csv; done
EG=$P5/validation_benchmarks/egms
c $EG/stamps_2020-2025/port_la_nouvelle_crop125/pairs_results_vd_none.csv \
  $EG/stamps_2020-2025/ferrol_fene_crop125/pairs_results_vd_none.csv
for d in pln_crop125 ferrol_crop125 ferrol_crop125_p2; do
  for f in "$SRC/$EG/sarvey_2020-2025/$d"/pairs_*apsoff_p90_net3_pl*.csv; do
    [ -e "$f" ] && c "${f#$SRC/}"
  done
done
mkdir -p "$DST/05_processed_outputs/figures"
echo "copied $n items into $DST"; du -sh "$DST"
