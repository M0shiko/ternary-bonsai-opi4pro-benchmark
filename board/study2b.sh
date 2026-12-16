#!/bin/bash
# Study 2, reordered (2026-12-14): most important first, 27B tests with short outputs, least important last.
# Takes over from study2.sh after its 9B speed sweep, in the same output folder.
set -u; cd ~/bonsai
OUT=$(ls -d paper/study2-* | tail -1); LOG=$OUT/run.log
BIN=llama.cpp/build/bin; DS=datasets/wikitext-2-raw/wiki.test.raw; HS=datasets/hellaswag_val_full.txt
log() { echo "$(date -Iseconds) $*" | tee -a $LOG; }
maxtemp() { awk '{m=($1>m)?$1:m} END{printf "%.1f", m/1000}' /sys/class/thermal/thermal_zone*/temp; }
cool() { w=0; while awk -v a=$(maxtemp) 'BEGIN{exit !(a>50.2)}' && [ $w -lt 900 ]; do sleep 10; w=$((w+10)); done; log "cool $(maxtemp) C ${w}s"; }
P="taskset -c 6,7"
mf() { [ "$1" = "2.5-27B" ] && echo models/Ternary-Bonsai-2.5-27B-PQ2_0.gguf || echo models/Ternary-Bonsai-2-$1-PQ2_0.gguf; }

# ---- hand-over: wait for the 9B speed sweep, then stop the old queue before it starts the 27B sweep
until grep -q "bench 9B exit" $LOG; do sleep 15; done
pkill -f "study2.sh"; sleep 2
pkill -f "llama-bench -m models/Ternary-Bonsai-2-27B"; pkill -f "telemetry.sh $OUT/telemetry_bench_27B"; sleep 5
log "handover to study2b (reordered queue)"

PR=("Explain in detail how a CPU cache hierarchy works and why it matters for performance."
    "Write a Python function that parses a CSV file, computes the mean and standard deviation of every numeric column, and prints a table."
    "Write a short story about a lighthouse keeper who discovers a message in a bottle.")
ppl() { m=$1; file=$2; cool; t0=$(date +%s); st=$(maxtemp)
  $P $BIN/llama-perplexity -m $file -f $DS -c 512 --chunks 40 -t 2 -b 512 > $OUT/ppl_$m.log 2>&1
  line=$(grep -E "Final estimate: PPL = " $OUT/ppl_$m.log)
  echo "$m,512,40,$(echo "$line" | grep -oE "PPL = [0-9.]+" | awk '{print $3}'),$(echo "$line" | grep -oE "\+/- [0-9.]+" | awk '{print $2}'),$st,$(( $(date +%s)-t0 ))" >> $OUT/ppl.csv
  log "ppl $m done"; }
[ -f $OUT/ppl.csv ] || echo "model,ctx,chunks,ppl,ppl_err,start_temp_C,seconds" > $OUT/ppl.csv
ctx() { m=$1; fa=$2; t=2; d="0,512,1024,2048,4096"; r=2; n=128; case $m in *27B) t=2; d="0,512,1024,2048"; r=1; n=32;; esac
  cool; ./telemetry.sh $OUT/telemetry_ctx_fa${fa}_$m.csv ctx_$m & T=$!
  $BIN/llama-bench -m $(mf $m) -t $t -p 128 -n $n -d $d -r $r -fa $fa -o csv > $OUT/ctx_fa${fa}_$m.csv 2>/dev/null
  log "ctx fa$fa $m exit $?"; kill $T; }

# ===== priority 1: small models — quality, long conversations, 1-bit-style, users, speculative =====
./telemetry.sh $OUT/telemetry_ppl.csv ppl & T=$!
for m in 2B 4B 9B; do ppl $m $(mf $m); done
kill $T
for m in 2B 4B 9B; do ctx $m 0; done
for m in 2B 4B; do file=models/Ternary-Bonsai-2-$m-PTQ1_0.gguf; [ -f $file ] || continue
  cool; $BIN/llama-bench -m $file -t 2,4 -p 128,512 -n 128 -r 3 -o csv > $OUT/bench_ptq1_$m.csv 2>/dev/null; log "ptq1 bench $m"
  ppl ptq1_$m $file; done
for m in 2B 4B 9B; do cool
  $P $BIN/llama-batched-bench -m $(mf $m) -c 4096 -b 2048 -ub 512 -npp 128 -ntg 128 -npl 1,2,4,8 -t 2 -tb 2 -fa off --output-format jsonl \
     > $OUT/batched_$m.jsonl 2> $OUT/batched_$m.log; log "batched $m exit $?"; done
for i in 0 1 2; do
  cool; $P $BIN/llama-completion -m $(mf 9B) -p "${PR[$i]}" -n 192 --temp 0 -c 2048 -t 2 -tb 2 -fa off -no-cnv --no-warmup > $OUT/base_9B_p$i.out 2> $OUT/base_9B_p$i.log < /dev/null
  for dm in 4 8; do cool
    $P $BIN/llama-speculative -m $(mf 9B) -md $(mf 2B) -p "${PR[$i]}" -n 192 --temp 0 --spec-draft-n-max $dm --spec-draft-n-min 1 -c 2048 -t 2 -tb 2 --threads-draft 2 -fa off \
       > $OUT/spec_9B_d${dm}_p$i.out 2> $OUT/spec_9B_d${dm}_p$i.log; log "spec 9B d$dm p$i exit $?"; done
done

# pinning control (4B), identical configurations to Bonsai 1
mkdir -p $OUT/pinning
while read lab th mask st po; do [ -z "$lab" ] && continue; cool
  $BIN/llama-bench -m $(mf 4B) -t $th -C $mask --cpu-strict $st --poll $po -p 512 -n 128 -r 3 -o csv > $OUT/pinning/raw_$lab.csv 2>/dev/null; log "pinning $lab"
done <<'CFG'
t2_strict_big   2 0xC0 1 50
t4_unpinned     4 0x0  0 50
t4_strict_2b2l  4 0xC3 1 50
t4_strict_poll0 4 0xC3 1 0
t4_strict_poll100 4 0xC3 1 100
t6_unpinned     6 0x0  0 50
t6_strict_2b4l  6 0xCF 1 50
t8_unpinned     8 0x0  0 50
t8_strict_all   8 0xFF 1 50
CFG
# q8_0 KV cache (needs flash attention on), depths 0-2048 (4096 takes hours per point with q8_0)
for m in 4B 9B; do cool
  $BIN/llama-bench -m $(mf $m) -t 2 -p 128 -n 128 -d 0,512,1024,2048 -r 2 -fa 1 -ctk q8_0 -ctv q8_0 -o csv > $OUT/kvq8_$m.csv 2>/dev/null; log "kvq8 $m exit $?"; done

# ===== priority 2: the two 27B models (short outputs: 32 generated tokens; same repetitions) =====
for m in 27B 2.5-27B; do cool; ./telemetry.sh $OUT/telemetry_bench_$m.csv bench_$m & T=$!
  th=2,4,6,8; [ "$m" = "2.5-27B" ] && th=2,4          # Bonsai 2.5: minimal check only (speed at 2 and 4 threads + accuracy)
  $BIN/llama-bench -m $(mf $m) -t $th -p 128,512 -n 32 -r 3 -o csv > $OUT/bench_$m.csv 2> $OUT/bench_$m.stderr
  log "bench $m exit $?"; kill $T; done
./telemetry.sh $OUT/telemetry_ppl27.csv ppl27 & T=$!
for m in 27B 2.5-27B; do ppl $m $(mf $m); done
kill $T
for m in 27B; do ctx $m 0; done
cool; $P $BIN/llama-completion -m $(mf 27B) -p "${PR[0]}" -n 48 --temp 0 -c 2048 -t 2 -tb 2 -fa off -no-cnv --no-warmup > $OUT/base_27B_p0.out 2> $OUT/base_27B_p0.log < /dev/null
cool; $P $BIN/llama-speculative -m $(mf 27B) -md $(mf 2B) -p "${PR[0]}" -n 48 --temp 0 --spec-draft-n-max 4 --spec-draft-n-min 1 -c 2048 -t 2 -tb 2 --threads-draft 2 -fa off \
   > $OUT/spec_27B_d4_p0.out 2> $OUT/spec_27B_d4_p0.log; log "spec 27B exit $?"

# ===== priority 3: cascade (HellaSwag), then the flash-attention-on comparison =====
F=llama.cpp/tools/perplexity/perplexity.cpp
python3 - "$F" <<'PY'
import sys
p = sys.argv[1]; t = open(p).read()
anchor = '//LOG("max logprob ending idx %lu, gold ending idx %lu\\n", ending_logprob_max_idx, hs_cur.gold_ending_idx);'
if 'LOG("HSD' not in t:
    line = ('LOG("HSD\\t%zu\\t%zu\\t%zu\\t%.6f\\t%.6f\\t%.6f\\t%.6f\\n", i + 1, (size_t) hs_cur.gold_ending_idx, ending_logprob_max_idx, '
            'hs_cur.ending_logprob[0], hs_cur.ending_logprob[1], hs_cur.ending_logprob[2], hs_cur.ending_logprob[3]);')
    t = t.replace(anchor, anchor + "\n            " + line); open(p, "w").write(t)
PY
(cd llama.cpp && git diff) > $OUT/llama_patch.diff
cmake-3.31.6-linux-aarch64/bin/cmake --build llama.cpp/build --target llama-perplexity -j 4 > $OUT/build.log 2>&1; sync; sleep 120
[ -f $OUT/hs_summary.csv ] || echo "model,tasks,seconds,acc_norm_final" > $OUT/hs_summary.csv
for m in 2B 4B 9B; do cool; t0=$(date +%s)
  $P $BIN/llama-perplexity -m $(mf $m) -f $HS --hellaswag --hellaswag-tasks 300 -c 2048 -b 512 -t 2 > $OUT/hs_$m.log 2>&1
  grep -P "^HSD\t" $OUT/hs_$m.log | cut -f2- > $OUT/hs_$m.tsv
  echo "$m,300,$(( $(date +%s)-t0 )),$(grep -P "^300\t" $OUT/hs_$m.log | tail -1 | cut -f2)" >> $OUT/hs_summary.csv; log "hellaswag $m"; done
(cd llama.cpp && git checkout -- tools/perplexity/perplexity.cpp)
cmake-3.31.6-linux-aarch64/bin/cmake --build llama.cpp/build --target llama-perplexity -j 4 >> $OUT/build.log 2>&1
for m in 2B 4B 9B 27B; do ctx $m 1; done

touch $OUT/done; log "STUDY2 DONE"

