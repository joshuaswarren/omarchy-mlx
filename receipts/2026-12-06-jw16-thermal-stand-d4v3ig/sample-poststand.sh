#!/bin/bash
# 15-min flat-on-shelf thermal baseline: thermal zones + macsmc die sensors
# + fan tachs + loadavg + eGPU, 15s cadence, read-only.
OUT=$HOME/scratch/w94-thermal/samples-poststand.csv
H=/sys/class/hwmon/hwmon7
echo "ts,load1,load5,load15,tz_e0,tz_p_max,tz_p_avg,cpu_p0_hot,cpu_p1_hot,soc_die,gpu_tg04,gpu_tg05,gpu_tg0c,gpu_tg0d,nand,batt_hotspot,fan1,fan2,egpu_pkg,egpu_fan" > "$OUT"
end=$((SECONDS+900))
while [ $SECONDS -lt $end ]; do
  ts=$(date +%H:%M:%S)
  read l1 l5 l15 _ < /proc/loadavg
  e0=$(cat /sys/class/thermal/thermal_zone1/temp 2>/dev/null)
  pmax=0; psum=0; pn=0
  for z in 2 3 4 5 6 7 8 9 10 11; do
    t=$(cat /sys/class/thermal/thermal_zone$z/temp 2>/dev/null)
    [ -n "$t" ] && { [ "$t" -gt "$pmax" ] && pmax=$t; psum=$((psum+t)); pn=$((pn+1)); }
  done
  pavg=$(( pn>0 ? psum/pn : 0 ))
  g4=$(cat $H/temp5_input 2>/dev/null); g5=$(cat $H/temp6_input 2>/dev/null)
  gc=$(cat $H/temp7_input 2>/dev/null); gd=$(cat $H/temp8_input 2>/dev/null)
  soc=$(cat $H/temp9_input 2>/dev/null); nand=$(cat $H/temp1_input 2>/dev/null)
  bhs=$(cat $H/temp2_input 2>/dev/null)
  p0h=0; p1h=0
  for i in $(seq 13 45); do
    l=$(cat $H/temp${i}_label 2>/dev/null); t=$(cat $H/temp${i}_input 2>/dev/null)
    [ -z "$t" ] && continue
    case "$l" in
      P0-cluster*) [ "$t" -gt "$p0h" ] && p0h=$t;;
      P1-cluster*) [ "$t" -gt "$p1h" ] && p1h=$t;;
    esac
  done
  f1=$(cat $H/fan1_input 2>/dev/null); f2=$(cat $H/fan2_input 2>/dev/null)
  ep=$(cat /sys/class/hwmon/hwmon14/temp2_input 2>/dev/null)
  ef=$(cat /sys/class/hwmon/hwmon14/fan1_input 2>/dev/null)
  echo "$ts,$l1,$l5,$l15,$e0,$pmax,$pavg,$p0h,$p1h,${soc:-NA},${g4:-NA},${g5:-NA},${gc:-NA},${gd:-NA},${nand:-NA},${bhs:-NA},${f1:-NA},${f2:-NA},${ep:-NA},${ef:-NA}" >> "$OUT"
  sleep 15
done
