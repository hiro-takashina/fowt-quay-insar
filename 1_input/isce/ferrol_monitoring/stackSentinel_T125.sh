# ISCE2 2.6.5 topsStack, ferrol T125, 2019-01-15 to 2020-10-31, reference 20191205.
# SAFE/ holds the SAFEs built with burst2safe from the bursts of download_bursts.py.
# --stop_date is exclusive in practice (it is compared with midnight), hence one day after the last date.
stackSentinel.py -s SAFE/ -o orbits/ -a aux/ -d dem/dem.dem -w ./ -W slc \
    -n 2 -b '43.435 43.485 -8.365 -8.295' -m 20191205 --start_date 2019-01-15 --stop_date 2020-11-01 \
    -C geometry -c 3 -z 1 -r 1 --num_proc 4
# then run run_files/run_01 ... run_files/run_08 in order
