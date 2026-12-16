# Ternary Bonsai on the Orange Pi 4 Pro: a CPU-only LLM inference benchmark

By **m0sh** ([m0sh.blog](https://m0sh.blog)).

📄 **Read the article:** [Testing the Orange Pi 4 Pro for AI](https://m0sh.blog/research/testing-the-orange-pi-4-pro-ai/)

<p align="center"><img src="research/figures/fig0_overview.png" width="85%" alt="Answer quality versus speed of the four Ternary Bonsai 2 models on the Orange Pi 4 Pro"></p>

This repository holds a complete, reproducible benchmark of PrismML's **Ternary Bonsai 2** language models (2B, 4B, 9B and 27B parameters) running **CPU-only** with llama.cpp on an **Orange Pi 4 Pro** (Allwinner A733: 2× Cortex-A76 + 6× Cortex-A55, 12 GB LPDDR5).

It answers one practical question: **can this board run these models usefully, for one or several users, at what speed, with which model and with which settings?**

| Folder / file | What it is |
|---|---|
| [Article on m0sh.blog](https://m0sh.blog/research/testing-the-orange-pi-4-pro-ai/) | The published write-up |
| [`paper/paper.md`](paper/paper.md) | The full paper: background, method, results, statistics, discussion, threats to validity, 21 references, 16 figures |
| [`data/study2-20261214/`](data/study2-20261214/) | Raw measurements: llama-bench CSVs, perplexity and HellaSwag logs, per-question scores, batched and speculative runs, 1-second telemetry, model checksums, the run log of every step |
| [`data/bonsai1-reference/`](data/bonsai1-reference/) | Bonsai 1 measurements, run through the same protocol for comparison |
| [`research/`](research/) | Analysis code; generated tables (`research/tables/`) and figures (`research/figures/`) |
| [`board/`](board/) | Scripts that ran on the board, in the order they ran (`study2.sh` → `study2h.sh`), plus the telemetry logger and bandwidth test |
| `LICENSE`, `LICENSE-DATA.md` | MIT for code; CC BY 4.0 for data, figures and text |

---

## Results in one page

**Short answer: yes. Ternary Bonsai 2 4B writes 5.3 tokens/s on this board, and unlike the first generation it hardly slows down as a conversation grows.**

| Model (PQ2_0) | Weights | Generation | Prompt reading | Perplexity | HellaSwag | Speed kept in a long chat | Typical chat turn (500 → 200 tokens) |
|---|---|---|---|---|---|---|---|
| 2B | 0.51 GB | 12.3 tok/s | 41.7 tok/s | 21.4 | 46.3 % | 87 % @ 4,096 tokens | 28 s |
| **4B** | 1.14 GB | **5.3 tok/s** | 15.7 tok/s | 15.3 | 61.7 % | 85 % @ 4,096 | **69 s** |
| 9B | 2.41 GB | 3.2 tok/s | 8.2 tok/s | 15.2 | 67.7 % | 91 % @ 4,096 | 2.1 min |
| 27B | 7.20 GB | 1.0 tok/s | 2.2 tok/s | 8.0 | 71.0 %* | 97 % @ 2,048 | 7.1 min |

\* 100 questions; the others 300. Generation at 2 threads; prompt reading at 8 (27B: 6).

### Key findings

1. **Memory bandwidth sets the speed.** Generation rate = 6.76 GB/s ÷ weight size (R² = 0.98). Choosing a model is choosing a file size.
2. **Use 2 threads for generation and 8 for prompt reading** (`-t 2 -tb 8`). More generation threads are 29–38 % slower, because every step waits for the slow cores.
3. **Long conversations are cheap.** Only one layer in four keeps a growing key/value cache, so the cache grows by 12–32 KiB per token instead of 112–144 KiB for Bonsai 1. Bonsai 2 keeps 85–91 % of its speed after 4,096 tokens (Bonsai 1: 44–60 %) and overtakes Bonsai 1 after 490–1,150 tokens of conversation.
4. **The 9B answers significantly better than the 4B** on HellaSwag (+6 points, p = 0.004), although both predict Wikipedia text equally well. The 27B's lead over the 9B (+5 points on 100 questions) is not significant.
5. **The tighter PTQ1_0 packing is smaller but slower**: 17 % smaller, same quality, 1.9× slower in generation. Unpacking dense trits is compute-bound on this CPU.
6. **Leave flash attention off, keep the default 16-bit cache, don't pin threads.** Flash attention and the 8-bit cache cost 9–46 % in long conversations; strict pinning costs up to 31 %.
7. **Several users:** 4 users raise total output by 45–57 %, but each gets about a third of the single-user speed.
8. **Speculative decoding** (2B drafting for 9B / 27B) produced corrupted text in this build of the engine.

### Key charts

<table>
<tr>
<td width="50%"><img src="research/figures/fig2_bandwidth_model.png" width="100%" alt="Generation rate follows memory bandwidth"><br><b>Speed follows memory bandwidth</b> (finding 1)</td>
<td width="50%"><img src="research/figures/fig7_hellaswag.png" width="100%" alt="Answer accuracy versus time"><br><b>Answer quality per model</b> (finding 4)</td>
</tr>
<tr>
<td width="50%"><img src="research/figures/fig1_thread_scaling.png" width="100%" alt="Throughput versus thread count"><br><b>2 threads for writing, 8 for reading</b> (finding 2)</td>
<td width="50%"><img src="research/figures/fig9_context.png" width="100%" alt="Long conversations"><br><b>Long chats barely slow Bonsai 2 down</b> (finding 3)</td>
</tr>
</table>

All 16 figures with full captions are in [`paper/paper.md`](paper/paper.md) and [`research/figures/`](research/figures/).

**Recommended setup:** `llama-server -m Ternary-Bonsai-2-4B-PQ2_0.gguf -t 2 -tb 8 -fa off` (for several users, add `-np 4 -c 16384`).

---

## Reproduce the analysis

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python research/figures2.py      # all figures + research/figures/CAPTIONS.md
.venv/bin/python research/stats2.py        # headline, bandwidth fit, KV-cache model, paired tests
.venv/bin/python research/verify_claims.py # recomputes every number quoted in the paper
.venv/bin/python research/embed_figures.py # refreshes figures and captions in paper/paper.md
```

`research/bits_per_byte.py` additionally needs the WikiText-2 raw test set at `data/datasets/wiki.test.raw` (SHA-256 `173c87a5…dd08`) and downloads the Qwen3 / Qwen3.5 tokenizers from Hugging Face. Its output is already included in `research/tables/bits_per_byte.csv`.

## Reproduce the measurements

The scripts in `board/` ran on the board from a working directory containing PrismML's llama.cpp fork (branch `prism`, commit `cefef7c`, CPU build), the model files under `models/` and the datasets under `datasets/`. `board/study2f.sh` holds the main protocol; Appendix B of the paper lists every command. Model files: [prism-ml on Hugging Face](https://huggingface.co/prism-ml); checksums are in `data/study2-20261214/model_sha256.csv`.

## Notes

- **Timestamps:** all timestamps in `data/` are UTC.
- **Engine patch:** to record per-question HellaSwag scores, one logging line was added to llama-perplexity and removed afterwards; the diff is in `data/study2-20261214/llama_patch.diff`.
- **Changes to the plan:** deviations from the original plan (dropped tests, one unexpected reboot, one out-of-memory retry) are listed in Appendix A of the paper.
- **Independence:** this is an independent measurement. Model names belong to their owners.

## License

Code: MIT (`LICENSE`). Data, figures, tables and text: CC BY 4.0 (`LICENSE-DATA.md`). Please credit **m0sh**.
