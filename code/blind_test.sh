#!/bin/sh
# One-time blind test of model v1 (shipped) and v2 (fire_column_water) on flights 20 Aug and 26 Aug (2026-12-04).
set -e
P=venv/Scripts/python.exe
run() {  # tag l1b ftype b1064 p1a p1b p2a p2b va vb
  for M in v1 v2; do
    if [ $M = v1 ]; then export MODEL=out/selflearn/model.pkl V2=; else export MODEL=out/v2/fire_column_water/model.pkl V2=fire_ctx,column_from_fire,open_water; fi
    D=out/blind/$1_$M
    [ -f $D/summary.json ] || $P -I code/run_flight.py "$2" $D "$1 blind, model $M"
    $P -I code/referee_flight.py $D "$2" $3 $4 "$5" "$6" "$7" "$8"
    $P -I code/viirs_fire.py $1 $D "$2" "$9" "${10}"
  done
}
run f0820 "l1b_0820/MASTERL1B_*.hdf" data/cpl_survey/imgsum_266011_20aug26_ftype.png data/cpl_survey/imgsum_266011_20aug26_1064.png "2026-08-20 21:51:14" "2026-08-21 00:17:55" "2026-08-21 00:18:01" "2026-08-21 02:44:52" "2026-08-20 18:30" "2026-08-20 23:59"
run f0826 "l1b_0826/MASTERL1B_*.hdf" data/cpl_survey/imgsum_266014_26aug26_ftype.png data/cpl_survey/imgsum_266014_26aug26_1064.png "2026-08-26 20:31:38" "2026-08-26 21:59:21" "2026-08-26 21:59:27" "2026-08-26 23:27:09" "2026-08-26 18:30" "2026-08-26 23:59"
echo BLIND_DONE
