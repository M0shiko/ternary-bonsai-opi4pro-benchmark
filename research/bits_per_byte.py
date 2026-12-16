#!/usr/bin/env python3
"""Tokenizer-independent quality: convert WikiText-2 perplexity (per token) to bits per byte (BPB).
llama-perplexity scores, in each 512-token window, the 255 tokens after the first half; first 40 windows.
BPB = ln(PPL) * scored_tokens / (scored_bytes * ln 2). Tokenizers: Qwen3 (Bonsai 1), Qwen3.5 (Bonsai 2)."""
from pathlib import Path
import math, pandas as pd
from tokenizers import Tokenizer
ROOT = Path(__file__).resolve().parent.parent
TEXT = (ROOT / "data/datasets/wiki.test.raw").read_text(encoding="utf-8")
def scored(tok_json, n_ctx=512, chunks=40):
    tk = Tokenizer.from_pretrained(tok_json); enc = tk.encode(TEXT, add_special_tokens=False); offs = enc.offsets
    ntok = nbytes = 0
    for c in range(chunks):
        s = c * n_ctx
        for j in range(s + n_ctx // 2 + 1, s + n_ctx):          # tokens predicted by llama-perplexity
            a, b = offs[j]; nbytes += len(TEXT[a:b].encode("utf-8")); ntok += 1
    return ntok, nbytes
TK = {"Bonsai 1": "Qwen/Qwen3-4B", "Bonsai 2": "Qwen/Qwen3.5-4B"}   # tokenizers fetched from Hugging Face
S = {fam: scored(p) for fam, p in TK.items()}
p1 = pd.read_csv(ROOT / "data/bonsai1-reference/accuracy-20261213/ppl.csv", dtype={"model": str}); p1["family"] = "Bonsai 1"
p2 = pd.read_csv(sorted(ROOT.glob("data/study2-*/ppl.csv"))[-1], dtype={"model": str}); p2 = p2[~p2.model.str.startswith("ptq1")]; p2["family"] = "Bonsai 2"
D = pd.concat([p1, p2]).dropna(subset=["ppl"])
D["scored_tokens"] = D.family.map(lambda f: S[f][0]); D["scored_bytes"] = D.family.map(lambda f: S[f][1])
D["bytes_per_token"] = D.scored_bytes / D.scored_tokens
D["bpb"] = D.ppl.apply(math.log) * D.scored_tokens / (D.scored_bytes * math.log(2))
D["bpb_err"] = (D.ppl_err / D.ppl) * D.scored_tokens / (D.scored_bytes * math.log(2))
(ROOT / "research/tables").mkdir(parents=True, exist_ok=True)
D[["family", "model", "ppl", "ppl_err", "bytes_per_token", "bpb", "bpb_err"]].round(4).to_csv(ROOT / "research/tables/bits_per_byte.csv", index=False)
print(D[["family", "model", "ppl", "bytes_per_token", "bpb", "bpb_err"]].round(3).to_string(index=False))
