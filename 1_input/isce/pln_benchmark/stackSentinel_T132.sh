# ISCE2 2.6.5 topsStack, pln T132, 2020-12-11 to 2025-11-27, reference 20230605.
# SAFE/ holds the SAFEs built with burst2safe from the bursts of download_bursts.py.
# --stop_date is exclusive in practice (it is compared with midnight), hence one day after the last date.
# Built from the dates that are also EGMS epochs.
stackSentinel.py -s SAFE/ -o orbits/ -a aux/ -d dem/dem.dem -w ./ -W slc \
    -n 3 -b '42.99 43.05 3.01 3.11' -m 20230605 --start_date 2020-12-11 --stop_date 2025-11-28 \
    -C geometry -c 3 -z 1 -r 1 --num_proc 4
# then run run_files/run_01 ... run_files/run_08 in order
