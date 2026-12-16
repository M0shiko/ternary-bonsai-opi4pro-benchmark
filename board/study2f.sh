#!/bin/bash
# Study 2, final queue (study2f: PQ2_0 main, PTQ1_0 comparison, 27B dropped) (2026-12-14): PTQ1_0 ("dense trits", Prism's tight ternary packing) is the MAIN format, full protocol, all sizes.
# PQ2_0 (2-bit-slot ternary packing) is the comparison: speed + accuracy for every size (small ones already measured).
# Bonsai 2.5 27B and all 27B tests dropped (too slow to be usable on this board in either packing).
# Takes over from study2b after its 9B PQ2_0 accuracy run; study2b and study2c are stopped.
set -u; cd ~/bonsai
OUT=$(ls -d paper/study2-* | tail -1); LOG=$OUT/run.log
BIN=llama.cpp/build/bin; DS=datasets/wikitext-2-raw/wiki.test.raw; HS=datasets/hellaswag_val_full.txt
log() { echo "$(date -Iseconds) $*" | tee -a $LOG; }
maxtemp() { awk '{m=($1>m)?$1:m} END{printf "%.1f", m/1000}' /sys/class/thermal/thermal_zone*/temp; }
cool() { w=0; while awk -v a=$(maxtemp) 'BEGIN{exit !(a>50.2)}' && [ $w -lt 900 ]; do sleep 10; w=$((w+10)); done; log "cool $(maxtemp) C ${w}s"; }
P="taskset -c 6,7"
t1() { [ "$1" = "2.5-27B" ] && echo models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf || echo models/Ternary-Bonsai-2-$1-PTQ1_0.gguf; }   # main
q2() { [ "$1" = "2.5-27B" ] && echo models/Ternary-Bonsai-2.5-27B-PQ2_0.gguf  || echo models/Ternary-Bonsai-2-$1-PQ2_0.gguf; }    # comparison

# ---- hand-over from study2d (27B tests dropped by the author): wait for the running PTQ1_0 4B speed sweep
while pgrep -f "llama-bench -m models/Ternary-Bonsai-2-4B-PTQ1_0" >/dev/null; do sleep 15; done
pkill -f "telemetry.sh $OUT/telemetry_bench_ptq1_4B"; log "bench ptq1_4B exit (finished under study2d)"
log "handover to study2f: PQ2_0 main again, PTQ1_0 as comparison, 2B/4B/9B (27B dropped)"
ppl() { tag=$1; file=$2; cool; t0=$(date +%s); st=$(maxtemp)
  $P $BIN/llama-perplexity -m $file -f $DS -c 512 --chunks 40 -t 2 -b 512 > $OUT/ppl_$tag.log 2>&1
  line=$(grep -E "Final estimate: PPL = " $OUT/ppl_$tag.log)
  echo "$tag,512,40,$(echo "$line" | grep -oE "PPL = [0-9.]+" | awk '{print $3}'),$(echo "$line" | grep -oE "\+/- [0-9.]+" | awk '{print $2}'),$st,$(( $(date +%s)-t0 ))" >> $OUT/ppl.csv
  log "ppl $tag done"; }
bench() { tag=$1; file=$2; th=$3; p=$4; n=$5; r=$6; cool; ./telemetry.sh $OUT/telemetry_bench_$tag.csv bench_$tag & T=$!
  $BIN/llama-bench -m $file -t $th -p $p -n $n -r $r -o csv > $OUT/bench_$tag.csv 2> $OUT/bench_$tag.stderr; log "bench $tag exit $?"; kill $T; }
ctx() { tag=$1; file=$2; fa=$3; big=$4; t=2; d="0,512,1024,2048,4096"; r=2; n=128; [ $big = 1 ] && { d="0,512,1024,2048"; r=1; n=32; }
  cool; ./telemetry.sh $OUT/telemetry_ctx_fa${fa}_$tag.csv ctx_$tag & T=$!
  $BIN/llama-bench -m $file -t $t -p 128 -n $n -d $d -r $r -fa $fa -o csv > $OUT/ctx_fa${fa}_$tag.csv 2>/dev/null; log "ctx fa$fa $tag exit $?"; kill $T; }
PR=("Explain in detail how a CPU cache hierarchy works and why it matters for performance."
    "Write a Python function that parses a CSV file, computes the mean and standard deviation of every numeric column, and prints a table."
    "Write a short story about a lighthouse keeper who discovers a message in a bottle.")

# ===== 1. PQ2_0 (main format, small models): remaining protocol (speed, accuracy, long chats with fa off already done) =====
for m in 2B 4B 9B; do cool
  $P $BIN/llama-batched-bench -m $(q2 $m) -c 4096 -b 2048 -ub 512 -npp 128 -ntg 128 -npl 1,2,4,8 -t 2 -tb 2 -fa off --output-format jsonl \
     > $OUT/batched_$m.jsonl 2> $OUT/batched_$m.log; log "batched $m exit $?"; done
for i in 0 1 2; do
  cool; $P $BIN/llama-completion -m $(q2 9B) -p "${PR[$i]}" -n 192 --temp 0 -c 2048 -t 2 -tb 2 -fa off -no-cnv --no-warmup > $OUT/base_9B_p$i.out 2> $OUT/base_9B_p$i.log < /dev/null
  for dm in 4 8; do cool
    $P $BIN/llama-speculative -m $(q2 9B) -md $(q2 2B) -p "${PR[$i]}" -n 192 --temp 0 --spec-draft-n-max $dm --spec-draft-n-min 1 -c 2048 -t 2 -tb 2 --threads-draft 2 -fa off \
       > $OUT/spec_9B_d${dm}_p$i.out 2> $OUT/spec_9B_d${dm}_p$i.log; log "spec 9B d$dm p$i exit $?"; done
done
pin() { tag=$1; file=$2; p=$3; n=$4; mkdir -p $OUT/pinning_$tag
  while read lab th mask st po; do [ -z "$lab" ] && continue; cool
    $BIN/llama-bench -m $file -t $th -C $mask --cpu-strict $st --poll $po -p $p -n $n -r 3 -o csv > $OUT/pinning_$tag/raw_$lab.csv 2>/dev/null; log "pinning $tag $lab"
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
}
pin 4B $(q2 4B) 512 128
for m in 4B 9B; do cool
  $BIN/llama-bench -m $(q2 $m) -t 2 -p 128 -n 128 -d 0,512,1024,2048 -r 2 -fa 1 -ctk q8_0 -ctv q8_0 -o csv > $OUT/kvq8_$m.csv 2>/dev/null; log "kvq8 $m exit $?"; done

# ===== 2. PTQ1_0 comparison: speed (9B; 2B and 4B done) and accuracy for all three =====
# (PTQ1_0 9B dropped: the 2B and 4B already show the pattern)
for m in 2B 4B; do ppl ptq1_$m $(t1 $m); done

# ===== 3. HellaSwag (cascade + quality across families), then the flash-attention-on comparison =====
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
hs() { tag=$1; file=$2; n=$3; cool; t0=$(date +%s)
  $P $BIN/llama-perplexity -m $file -f $HS --hellaswag --hellaswag-tasks $n -c 2048 -b 512 -t 2 > $OUT/hs_$tag.log 2>&1
  grep -P "^HSD\t" $OUT/hs_$tag.log | cut -f2- > $OUT/hs_$tag.tsv
  echo "$tag,$n,$(( $(date +%s)-t0 )),$(grep -P "^$n\t" $OUT/hs_$tag.log | tail -1 | cut -f2)" >> $OUT/hs_summary.csv; log "hellaswag $tag"; }
for m in 2B 4B 9B; do hs $m $(q2 $m) 300; done
(cd llama.cpp && git checkout -- tools/perplexity/perplexity.cpp)
cmake-3.31.6-linux-aarch64/bin/cmake --build llama.cpp/build --target llama-perplexity -j 4 >> $OUT/build.log 2>&1
for m in 2B 4B 9B; do ctx $m $(q2 $m) 1 0; done

# ===== 4. Bonsai 2 27B in PQ2_0, full protocol at the end (32 generated tokens per test) =====
bench 27B $(q2 27B) 2,4,6,8 128,512 32 3
ppl 27B $(q2 27B)
ctx 27B $(q2 27B) 0 1
cool; $P $BIN/llama-batched-bench -m $(q2 27B) -c 4096 -b 2048 -ub 512 -npp 128 -ntg 32 -npl 1,2,4,8 -t 2 -tb 2 -fa off --output-format jsonl \
   > $OUT/batched_27B.jsonl 2> $OUT/batched_27B.log; log "batched 27B exit $?"
cool; $P $BIN/llama-completion -m $(q2 27B) -p "${PR[0]}" -n 48 --temp 0 -c 2048 -t 2 -tb 2 -fa off -no-cnv --no-warmup > $OUT/base_27B_p0.out 2> $OUT/base_27B_p0.log < /dev/null
cool; $P $BIN/llama-speculative -m $(q2 27B) -md $(q2 2B) -p "${PR[0]}" -n 48 --temp 0 --spec-draft-n-max 4 --spec-draft-n-min 1 -c 2048 -t 2 -tb 2 --threads-draft 2 -fa off \
   > $OUT/spec_27B_d4_p0.out 2> $OUT/spec_27B_d4_p0.log; log "spec 27B exit $?"
pin 27B $(q2 27B) 128 32
cool; $BIN/llama-bench -m $(q2 27B) -t 2 -p 128 -n 32 -d 0,512,1024,2048 -r 1 -fa 1 -ctk q8_0 -ctv q8_0 -o csv > $OUT/kvq8_27B.csv 2>/dev/null; log "kvq8 27B exit $?"
ctx 27B $(q2 27B) 1 1
python3 - "$F" <<'PY'
import sys
p = sys.argv[1]; t = open(p).read()
anchor = '//LOG("max logprob ending idx %lu, gold ending idx %lu\\n", ending_logprob_max_idx, hs_cur.gold_ending_idx);'
if 'LOG("HSD' not in t:
    line = ('LOG("HSD\\t%zu\\t%zu\\t%zu\\t%.6f\\t%.6f\\t%.6f\\t%.6f\\n", i + 1, (size_t) hs_cur.gold_ending_idx, ending_logprob_max_idx, '
            'hs_cur.ending_logprob[0], hs_cur.ending_logprob[1], hs_cur.ending_logprob[2], hs_cur.ending_logprob[3]);')
    t = t.replace(anchor, anchor + "\n            " + line); open(p, "w").write(t)
PY
cmake-3.31.6-linux-aarch64/bin/cmake --build llama.cpp/build --target llama-perplexity -j 4 >> $OUT/build.log 2>&1; sync; sleep 120
hs 27B $(q2 27B) 100
(cd llama.cpp && git checkout -- tools/perplexity/perplexity.cpp)
cmake-3.31.6-linux-aarch64/bin/cmake --build llama.cpp/build --target llama-perplexity -j 4 >> $OUT/build.log 2>&1

touch $OUT/done; log "STUDY2 DONE"

