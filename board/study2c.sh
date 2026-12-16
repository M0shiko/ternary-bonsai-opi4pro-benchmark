#!/bin/bash
# Study 2 add-on: Bonsai 2 27B (Bonsai 2.5 27B gets only a minimal check in study2b) in the tests that study2b ran only on 2B/4B/9B.
# Starts after study2b (waits for $OUT/done). 27B rule: 32 generated tokens per test (rate is a per-token mean).
set -u; cd ~/bonsai
OUT=$(ls -d paper/study2-* | tail -1); LOG=$OUT/run.log
BIN=llama.cpp/build/bin; DS=datasets/wikitext-2-raw/wiki.test.raw; HS=datasets/hellaswag_val_full.txt
log() { echo "$(date -Iseconds) $*" | tee -a $LOG; }
maxtemp() { awk '{m=($1>m)?$1:m} END{printf "%.1f", m/1000}' /sys/class/thermal/thermal_zone*/temp; }
cool() { w=0; while awk -v a=$(maxtemp) 'BEGIN{exit !(a>50.2)}' && [ $w -lt 900 ]; do sleep 10; w=$((w+10)); done; log "cool $(maxtemp) C ${w}s"; }
P="taskset -c 6,7"
mf() { [ "$1" = "2.5-27B" ] && echo models/Ternary-Bonsai-2.5-27B-PQ2_0.gguf || echo models/Ternary-Bonsai-2-$1-PQ2_0.gguf; }
until [ -f $OUT/done ]; do sleep 60; done
# (stop any other inference process before measuring)
until [ "$(cut -d' ' -f1 /proc/loadavg | awk '{print ($1<0.5)}')" = 1 ]; do sleep 20; done
log "add-on 27B start"

# 1. several users at once
for m in 27B; do cool
  $P $BIN/llama-batched-bench -m $(mf $m) -c 4096 -b 2048 -ub 512 -npp 128 -ntg 32 -npl 1,2,4,8 -t 2 -tb 2 -fa off --output-format jsonl \
     > $OUT/batched_$m.jsonl 2> $OUT/batched_$m.log; log "batched $m exit $?"; done

# 2. q8_0 KV cache (flash attention on), depths 0-2048
for m in 27B; do cool
  $BIN/llama-bench -m $(mf $m) -t 2 -p 128 -n 32 -d 0,512,1024,2048 -r 1 -fa 1 -ctk q8_0 -ctv q8_0 -o csv > $OUT/kvq8_$m.csv 2>/dev/null; log "kvq8 $m exit $?"; done

# 3. pinning, same 9 configurations as the 4B (prompt 128 instead of 512 to keep each point under a few minutes)
for m in 27B; do mkdir -p $OUT/pinning_$m
  while read lab th mask st po; do [ -z "$lab" ] && continue; cool
    $BIN/llama-bench -m $(mf $m) -t $th -C $mask --cpu-strict $st --poll $po -p 128 -n 32 -r 3 -o csv > $OUT/pinning_$m/raw_$lab.csv 2>/dev/null; log "pinning $m $lab"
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
done

# 4. PTQ1_0 (1-bit-style) vs ternary: download (SHA-256 checked), speed, accuracy
dl() { repo=$1; file=$2
  sha=$(curl -s "https://huggingface.co/api/models/prism-ml/$repo?blobs=true" | python3 -c "import sys,json;print([s['lfs']['sha256'] for s in json.load(sys.stdin)['siblings'] if s['rfilename']=='$file'][0])")
  [ -f models/$file ] || curl -sL -C - -o models/$file "https://huggingface.co/prism-ml/$repo/resolve/main/$file"
  got=$(sha256sum models/$file | cut -d' ' -f1); log "sha $file $got expected $sha"; echo "$file,$sha,$got" >> $OUT/model_sha256.csv
  [ "$got" = "$sha" ] || { log "SHA MISMATCH $file"; rm -f models/$file; }; }
dl Ternary-Bonsai-2-27B-gguf   Ternary-Bonsai-2-27B-PTQ1_0.gguf
sync; sleep 60
for m in 27B; do
  file=$( [ "$m" = "2.5-27B" ] && echo models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf || echo models/Ternary-Bonsai-2-27B-PTQ1_0.gguf ); [ -f $file ] || continue
  cool; $BIN/llama-bench -m $file -t 2,4 -p 128,512 -n 32 -r 3 -o csv > $OUT/bench_ptq1_$m.csv 2>/dev/null; log "ptq1 bench $m"
  cool; t0=$(date +%s); st=$(maxtemp)
  $P $BIN/llama-perplexity -m $file -f $DS -c 512 --chunks 40 -t 2 -b 512 > $OUT/ppl_ptq1_$m.log 2>&1
  line=$(grep -E "Final estimate: PPL = " $OUT/ppl_ptq1_$m.log)
  echo "ptq1_$m,512,40,$(echo "$line" | grep -oE "PPL = [0-9.]+" | awk '{print $3}'),$(echo "$line" | grep -oE "\+/- [0-9.]+" | awk '{print $2}'),$st,$(( $(date +%s)-t0 ))" >> $OUT/ppl.csv
  log "ppl ptq1 $m done"
done

# 5. HellaSwag, first 100 questions of the same fixed random order as the 300-question runs (logging-only patch)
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
cmake-3.31.6-linux-aarch64/bin/cmake --build llama.cpp/build --target llama-perplexity -j 4 >> $OUT/build.log 2>&1; sync; sleep 120
for m in 27B; do cool; t0=$(date +%s)
  $P $BIN/llama-perplexity -m $(mf $m) -f $HS --hellaswag --hellaswag-tasks 100 -c 2048 -b 512 -t 2 > $OUT/hs100_$m.log 2>&1
  grep -P "^HSD\t" $OUT/hs100_$m.log | cut -f2- > $OUT/hs100_$m.tsv
  echo "$m,100,$(( $(date +%s)-t0 )),$(grep -P "^100\t" $OUT/hs100_$m.log | tail -1 | cut -f2)" >> $OUT/hs_summary.csv; log "hellaswag100 $m"; done
(cd llama.cpp && git checkout -- tools/perplexity/perplexity.cpp)
cmake-3.31.6-linux-aarch64/bin/cmake --build llama.cpp/build --target llama-perplexity -j 4 >> $OUT/build.log 2>&1

touch $OUT/done_addon; log "STUDY2 ADD-ON DONE"

