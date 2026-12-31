# ISCE2 2.6.5 topsStack, ferrol T147, 2020-12-06 to 2025-11-28, reference 20230606.
# SAFE/ holds the SAFEs built with burst2safe from the bursts of download_bursts.py.
# --stop_date is exclusive in practice (it is compared with midnight), hence one day after the last date.
# Built from the dates that are also EGMS epochs.
stackSentinel.py -s SAFE/ -o orbits/ -a aux/ -d dem/dem.dem -w ./ -W slc \
    -n 2 -b '43.42 43.50 -8.38 -8.28' -m 20230606 --start_date 2020-12-06 --stop_date 2025-11-29 \
    -C geometry -c 3 -z 1 -r 1 --num_proc 4
# then run run_files/run_01 ... run_files/run_08 in order
