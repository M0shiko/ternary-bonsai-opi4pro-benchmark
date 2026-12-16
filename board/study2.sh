#!/bin/bash
# Ternary Bonsai 2 (2B, 4B, 9B, 27B) on the Orange Pi 4 Pro, same questions and protocol as Bonsai 1,
# then Bonsai 2 27B vs Bonsai 2.5 27B. 2 threads pinned to the A76 cores for accuracy runs; cool-down gating; 1 Hz telemetry.
set -u; cd ~/bonsai
OUT=paper/study2-$(date +%Y%m%d); mkdir -p $OUT; LOG=$OUT/run.log
BIN=llama.cpp/build/bin; DS=datasets/wikitext-2-raw/wiki.test.raw; HS=datasets/hellaswag_val_full.txt
log() { echo "$(date -Iseconds) $*" | tee -a $LOG; }
maxtemp() { awk '{m=($1>m)?$1:m} END{printf "%.1f", m/1000}' /sys/class/thermal/thermal_zone*/temp; }
cool() { w=0; while awk -v a=$(maxtemp) 'BEGIN{exit !(a>50.2)}' && [ $w -lt 900 ]; do sleep 10; w=$((w+10)); done; log "cool $(maxtemp) C ${w}s"; }
P="taskset -c 6,7"
mf() { [ "$1" = "2.5-27B" ] && echo models/Ternary-Bonsai-2.5-27B-PQ2_0.gguf || echo models/Ternary-Bonsai-2-$1-PQ2_0.gguf; }

# (stop any other inference process before measuring)
until [ "$(cut -d' ' -f1 /proc/loadavg | awk '{print ($1<0.5)}')" = 1 ]; do sleep 20; done
log "start"

# ---- downloads, verified against the Hugging Face LFS SHA-256
dl() { repo=$1; file=$2
  sha=$(curl -s "https://huggingface.co/api/models/prism-ml/$repo?blobs=true" | python3 -c "import sys,json;print([s['lfs']['sha256'] for s in json.load(sys.stdin)['siblings'] if s['rfilename']=='$file'][0])")
  [ -f models/$file ] || curl -sL -C - -o models/$file "https://huggingface.co/prism-ml/$repo/resolve/main/$file"
  got=$(sha256sum models/$file | cut -d' ' -f1); log "sha $file $got expected $sha"; echo "$file,$sha,$got" >> $OUT/model_sha256.csv
  [ "$got" = "$sha" ] || { log "SHA MISMATCH $file"; rm -f models/$file; }; }
echo "file,expected,got" > $OUT/model_sha256.csv
dl Ternary-Bonsai-2-2B-gguf  Ternary-Bonsai-2-2B-PQ2_0.gguf
dl Ternary-Bonsai-2-4B-gguf  Ternary-Bonsai-2-4B-PQ2_0.gguf
dl Ternary-Bonsai-2-9B-gguf  Ternary-Bonsai-2-9B-PQ2_0.gguf
dl Ternary-Bonsai-2-27B-gguf Ternary-Bonsai-2-27B-PQ2_0.gguf
dl Ternary-Bonsai-2.5-27B-GGUF Ternary-Bonsai-2.5-27B-PQ2_0.gguf
dl Ternary-Bonsai-2-2B-gguf  Ternary-Bonsai-2-2B-PTQ1_0.gguf
dl Ternary-Bonsai-2-4B-gguf  Ternary-Bonsai-2-4B-PTQ1_0.gguf
[ -f $HS ] || curl -sL -o $HS https://raw.githubusercontent.com/klosax/hellaswag_text_data/main/hellaswag_val_full.txt
sync; sleep 60
./membw > $OUT/membw_idle.txt 2>&1 || true

# ---- A. main sweep (as Bonsai 1; 27B models also at 2 threads)
for m in 2B 4B 9B 27B 2.5-27B; do
  t="1,2,4,6,8"; r=5; case $m in *27B) t="2,4,6,8"; r=3;; esac
  cool; ./telemetry.sh $OUT/telemetry_bench_$m.csv bench_$m & T=$!
  $BIN/llama-bench -m $(mf $m) -t $t -p 128,512 -n 128 -r $r -o csv > $OUT/bench_$m.csv 2> $OUT/bench_$m.stderr
  log "bench $m exit $?"; kill $T
done

# ---- B. accuracy: WikiText-2 perplexity, identical to Bonsai 1
echo "model,ctx,chunks,ppl,ppl_err,start_temp_C,seconds" > $OUT/ppl.csv
ppl() { m=$1; file=$2; cool; t0=$(date +%s); st=$(maxtemp)
  $P $BIN/llama-perplexity -m $file -f $DS -c 512 --chunks 40 -t 2 -b 512 > $OUT/ppl_$m.log 2>&1
  line=$(grep -E "Final estimate: PPL = " $OUT/ppl_$m.log)
  echo "$m,512,40,$(echo "$line" | grep -oE "PPL = [0-9.]+" | awk '{print $3}'),$(echo "$line" | grep -oE "\+/- [0-9.]+" | awk '{print $2}'),$st,$(( $(date +%s)-t0 ))" >> $OUT/ppl.csv
  log "ppl $m done"; }
./telemetry.sh $OUT/telemetry_ppl.csv ppl & T=$!
for m in 2B 4B 9B 27B 2.5-27B; do ppl $m $(mf $m); done
kill $T

# ---- C. 1-bit-style (PTQ1_0) vs ternary: speed + accuracy, 2B and 4B
for m in 2B 4B; do
  file=models/Ternary-Bonsai-2-$m-PTQ1_0.gguf; [ -f $file ] || continue
  cool; $BIN/llama-bench -m $file -t 2,4 -p 128,512 -n 128 -r 3 -o csv > $OUT/bench_ptq1_$m.csv 2> /dev/null; log "ptq1 bench $m"
  ppl ptq1_$m $file
done

# ---- D. context length, flash attention off (recommended) and on
for fa in 0 1; do for m in 2B 4B 9B 27B 2.5-27B; do
  t=2; d="0,512,1024,2048,4096"; r=2; case $m in *27B) t=4; d="0,512,1024,2048"; r=1;; esac
  cool; ./telemetry.sh $OUT/telemetry_ctx_fa${fa}_$m.csv ctx_$m & T=$!
  $BIN/llama-bench -m $(mf $m) -t $t -p 128 -n 128 -d $d -r $r -fa $fa -o csv > $OUT/ctx_fa${fa}_$m.csv 2>/dev/null
  log "ctx fa$fa $m exit $?"; kill $T
done; done

# ---- E. several users at once
for m in 2B 4B 9B; do cool
  $P $BIN/llama-batched-bench -m $(mf $m) -c 4096 -b 2048 -ub 512 -npp 128 -ntg 128 -npl 1,2,4,8 -t 2 -tb 2 -fa off --output-format jsonl \
     > $OUT/batched_$m.jsonl 2> $OUT/batched_$m.log; log "batched $m exit $?"
done

# ---- F. speculative decoding: 2B drafts for 9B (and for 27B if the vocabularies match)
PR=("Explain in detail how a CPU cache hierarchy works and why it matters for performance."
    "Write a Python function that parses a CSV file, computes the mean and standard deviation of every numeric column, and prints a table."
    "Write a short story about a lighthouse keeper who discovers a message in a bottle.")
for i in 0 1 2; do
  cool; $P $BIN/llama-completion -m $(mf 9B) -p "${PR[$i]}" -n 192 --temp 0 -c 2048 -t 2 -tb 2 -fa off -no-cnv --no-warmup > $OUT/base_9B_p$i.out 2> $OUT/base_9B_p$i.log < /dev/null
  for dm in 4 8; do cool
    $P $BIN/llama-speculative -m $(mf 9B) -md $(mf 2B) -p "${PR[$i]}" -n 192 --temp 0 --spec-draft-n-max $dm --spec-draft-n-min 1 -c 2048 -t 2 -tb 2 --threads-draft 2 -fa off \
       > $OUT/spec_9B_d${dm}_p$i.out 2> $OUT/spec_9B_d${dm}_p$i.log; log "spec 9B d$dm p$i exit $?"
  done
done
cool; $P $BIN/llama-speculative -m $(mf 27B) -md $(mf 2B) -p "${PR[0]}" -n 128 --temp 0 --spec-draft-n-max 4 --spec-draft-n-min 1 -c 2048 -t 2 -tb 2 --threads-draft 2 -fa off \
   > $OUT/spec_27B_d4_p0.out 2> $OUT/spec_27B_d4_p0.log; log "spec 27B exit $?"
cool; $P $BIN/llama-completion -m $(mf 27B) -p "${PR[0]}" -n 128 --temp 0 -c 2048 -t 2 -tb 2 -fa off -no-cnv --no-warmup > $OUT/base_27B_p0.out 2> $OUT/base_27B_p0.log < /dev/null

# ---- G. cascade (HellaSwag, 300 questions) with the logging-only patch, 2B / 4B / 9B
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
echo "model,tasks,seconds,acc_norm_final" > $OUT/hs_summary.csv
for m in 2B 4B 9B; do cool; t0=$(date +%s)
  $P $BIN/llama-perplexity -m $(mf $m) -f $HS --hellaswag --hellaswag-tasks 300 -c 2048 -b 512 -t 2 > $OUT/hs_$m.log 2>&1
  grep -P "^HSD\t" $OUT/hs_$m.log | cut -f2- > $OUT/hs_$m.tsv
  echo "$m,300,$(( $(date +%s)-t0 )),$(grep -P "^300\t" $OUT/hs_$m.log | tail -1 | cut -f2)" >> $OUT/hs_summary.csv; log "hellaswag $m"
done
(cd llama.cpp && git checkout -- tools/perplexity/perplexity.cpp)
cmake-3.31.6-linux-aarch64/bin/cmake --build llama.cpp/build --target llama-perplexity -j 4 >> $OUT/build.log 2>&1

touch $OUT/done; log "STUDY2 DONE"

