#!/bin/bash
# study2h: retry 27B HellaSwag (first try OOM-killed with -c 2048); -c 1024 halves the logits buffer, scoring per task is unchanged
set -u; cd ~/bonsai
OUT=$(ls -d paper/study2-* | tail -1); LOG=$OUT/run.log
BIN=llama.cpp/build/bin; DS=datasets/wikitext-2-raw/wiki.test.raw; HS=datasets/hellaswag_val_full.txt
log() { echo "$(date -Iseconds) $*" | tee -a $LOG; }
maxtemp() { awk '{m=($1>m)?$1:m} END{printf "%.1f", m/1000}' /sys/class/thermal/thermal_zone*/temp; }
cool() { w=0; while awk -v a=$(maxtemp) 'BEGIN{exit !(a>50.2)}' && [ $w -lt 900 ]; do sleep 10; w=$((w+10)); done; log "cool $(maxtemp) C ${w}s"; }
P="taskset -c 6,7"
q2() { [ "$1" = "2.5-27B" ] && echo models/Ternary-Bonsai-2.5-27B-PQ2_0.gguf  || echo models/Ternary-Bonsai-2-$1-PQ2_0.gguf; }    # comparison
# (stop any other inference process before measuring); log "27B HellaSwag retry, -c 1024 (first try OOM-killed)"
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
cmake-3.31.6-linux-aarch64/bin/cmake --build llama.cpp/build --target llama-perplexity -j 4 >> $OUT/build.log 2>&1; sync; sleep 60
grep -v "^27B,100,105," $OUT/hs_summary.csv > $OUT/hs_tmp && mv $OUT/hs_tmp $OUT/hs_summary.csv
cool; t0=$(date +%s)
$P $BIN/llama-perplexity -m $(q2 27B) -f $HS --hellaswag --hellaswag-tasks 100 -c 1024 -b 512 -t 2 > $OUT/hs_27B.log 2>&1; log "hellaswag 27B exit $?"
grep -P "^HSD\t" $OUT/hs_27B.log | cut -f2- > $OUT/hs_27B.tsv
echo "27B,100,$(( $(date +%s)-t0 )),$(grep -P "^100\t" $OUT/hs_27B.log | tail -1 | cut -f2)" >> $OUT/hs_summary.csv
(cd llama.cpp && git checkout -- tools/perplexity/perplexity.cpp)
cmake-3.31.6-linux-aarch64/bin/cmake --build llama.cpp/build --target llama-perplexity -j 4 >> $OUT/build.log 2>&1
log "STUDY2H DONE"; 
