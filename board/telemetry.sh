#!/bin/bash
# 1 Hz telemetry to CSV. Usage: telemetry.sh <out.csv> <phase_label>
OUT=$1; PH=$2
[ -f $OUT ] || { h="iso_time,epoch,phase"; for z in /sys/class/thermal/thermal_zone*; do h="$h,$(cat $z/type)_C"; done
  for c in /sys/devices/system/cpu/cpu[0-9]*; do h="$h,$(basename $c)_MHz"; done
  for c in /sys/devices/system/cpu/cpu[0-9]*; do h="$h,$(basename $c)_util_pct"; done
  echo "$h,load1,cpu_util_pct,ctx_switches_per_s,mem_avail_MB,llama_rss_MB,llama_cpu_pct,nprocs_running" > $OUT; }
read -r _ u n s i w q sq st _ < /proc/stat; P=$((u+n+s+q+sq+st)); PT=$((P+i+w)); PC=$(awk '/^ctxt/{print $2}' /proc/stat)
PREV=$(awk '/^cpu[0-9]/{print $2+$3+$4+$7+$8+$9, $2+$3+$4+$5+$6+$7+$8+$9}' /proc/stat | tr '\n' ' ')
while true; do
  l="$(date -Iseconds),$(date +%s.%N | cut -c1-14),$PH"
  for z in /sys/class/thermal/thermal_zone*; do l="$l,$(awk '{printf "%.1f",$1/1000}' $z/temp)"; done
  for c in /sys/devices/system/cpu/cpu[0-9]*; do l="$l,$(( $(cat $c/cpufreq/scaling_cur_freq)/1000 ))"; done
  CUR=$(awk '/^cpu[0-9]/{print $2+$3+$4+$7+$8+$9, $2+$3+$4+$5+$6+$7+$8+$9}' /proc/stat | tr '\n' ' ')
  l="$l,$(echo "$PREV" "|" "$CUR" | awk '{n=0; for(i=1;$i!="|";i++){p[n++]=$i}; m=0; for(i=i+1;i<=NF;i++)c[m++]=$i; out=""; for(k=0;k<n;k+=2){db=c[k]-p[k]; dt=c[k+1]-p[k+1]; out=out sprintf("%s%.1f",(k?",":""),(dt>0)?100*db/dt:0)}; print out}')"; PREV=$CUR
  rss=$(ps -C llama-bench -o rss= | awk '{s+=$1} END{printf "%.0f", s/1024}')
  read -r _ u n s i w q sq st _ < /proc/stat; B=$((u+n+s+q+sq+st)); BT=$((B+i+w)); C=$(awk '/^ctxt/{print $2}' /proc/stat)
  util=$(awk -v a=$((B-P)) -v b=$((BT-PT)) 'BEGIN{printf "%.1f", (b>0)?100*a/b:0}'); cs=$((C-PC)); P=$B; PT=$BT; PC=$C
  lcpu=$(ps -C llama-bench -o %cpu= | awk '{s+=$1} END{printf "%.0f", s}')
  l="$l,$(cut -d' ' -f1 /proc/loadavg),$util,$cs,$(awk '/MemAvailable/{printf "%.0f",$2/1024}' /proc/meminfo),$rss,$lcpu,$(awk '/procs_running/{print $2}' /proc/stat)"
  echo "$l" >> $OUT; sleep 1
done
