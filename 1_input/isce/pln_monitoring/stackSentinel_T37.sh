# ISCE2 2.6.5 topsStack, pln T37, 2025-01-01 to 2026-06-30, reference 20251103.
# SAFE/ holds the SAFEs built with burst2safe from the bursts of download_bursts.py.
# --stop_date is exclusive in practice (it is compared with midnight), hence one day after the last date.
stackSentinel.py -s SAFE/ -o orbits/ -a aux/ -d dem/dem.dem -w ./ -W slc \
    -n 2 -b '42.99 43.05 3.01 3.11' -m 20251103 --start_date 2025-01-01 --stop_date 2026-07-01 \
    -C geometry -c 3 -z 1 -r 1 --num_proc 4
# then run run_files/run_01 ... run_files/run_08 in order
