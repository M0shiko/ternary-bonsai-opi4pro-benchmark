#!/usr/bin/env python3
"""Study 2 statistics: headline table, bandwidth-law fit, KV-cache traffic model, paired significance tests.
Every number quoted in the paper that is not read straight off a figure comes from the tables this script writes.
Run: python research/stats2.py  (reads data/study2-*/ and data/bonsai1-reference/paper/; writes analysis/tables/*.csv and stats_summary.md)"""
import json, math, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
D2 = sorted(ROOT.glob("data/study2-*"))[-1]; S1 = ROOT / "data/bonsai1-reference"; TAB = ROOT / "research/tables"; TAB.mkdir(parents=True, exist_ok=True)
M2 = ["2B", "4B", "9B", "27B"]; M1 = ["1.7B", "4B", "8B", "27B"]; PAIR = dict(zip(M1, M2))
OUT = []
def say(s=""): OUT.append(s); print(s)
def load(p):
    d = pd.read_csv(p); d["test"] = np.where(d.n_gen > 0, "tg", "pp" + d.n_prompt.astype(str)); return d
def tci(sd, n): return stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return c - h, c + h
def mcnemar(a, b):
    """exact two-sided McNemar test on paired 0/1 outcomes"""
    b01 = int(((a == 1) & (b == 0)).sum()); b10 = int(((a == 0) & (b == 1)).sum()); n = b01 + b10
    p = 1.0 if n == 0 else min(1.0, 2 * stats.binom.cdf(min(b01, b10), n, 0.5)); return b01, b10, p
def hs(path):
    d = pd.read_csv(path, sep="\t", header=None, names=["i", "gold", "pred", "l0", "l1", "l2", "l3"]).set_index("i")
    return (d.gold == d.pred).astype(int)
def chunk_nll(log):
    """per-window mean NLL from llama-perplexity's running estimates [i]PPL_i (equal-sized windows)"""
    v = [float(x) for x in re.findall(r"\[\d+\]([0-9.]+)", Path(log).read_text())]
    L = np.log(v); i = np.arange(1, len(L) + 1); return i * L - np.r_[0, (i * L)[:-1]]

# ---------------- headline table (Bonsai 2, PQ2_0) ----------------
B = {m: load(D2 / f"bench_{m}.csv") for m in M2}; ppl = pd.read_csv(D2 / "ppl.csv", dtype={"model": str}).set_index("model")
bpb = pd.read_csv(TAB / "bits_per_byte.csv", dtype={"model": str}); HSS = pd.read_csv(D2 / "hs_summary.csv", dtype={"model": str}).set_index("model")
rows = []
for m in M2:
    d = B[m]; n = 3 if m == "27B" else 5; S = d.model_size.iloc[0] / 1e9
    g = d[d.test == "tg"].sort_values("avg_ts").iloc[-1]; p = d[d.test == "pp512"].sort_values("avg_ts").iloc[-1]
    acc = hs(D2 / f"hs_{m}.tsv"); k, N = int(acc.sum()), len(acc); lo, hi = wilson(k, N)
    ctx = load(D2 / f"ctx_fa0_{m}.csv"); c = ctx[ctx.test == "tg"].sort_values("n_depth")
    rows.append({"model": m, "params": d.model_n_params.iloc[0] / 1e9, "S_GB": S, "bpw": 8 * d.model_size.iloc[0] / d.model_n_params.iloc[0],
                 "r_gen": g.avg_ts, "r_gen_ci": tci(g.stddev_ts, n), "r_gen_threads": int(g.n_threads), "r_pp512": p.avg_ts, "r_pp512_ci": tci(p.stddev_ts, n),
                 "r_pp_threads": int(p.n_threads), "n_reps": n, "eff_GBps": S * g.avg_ts, "ppl": ppl.ppl[m], "ppl_ci95": 1.96 * ppl.ppl_err[m],
                 "bpb": bpb[(bpb.family == "Bonsai 2") & (bpb.model == m)].bpb.iloc[0], "hs_acc": 100 * k / N, "hs_lo": 100 * lo, "hs_hi": 100 * hi, "hs_n": N,
                 "ctx_depth_max": int(c.n_depth.iloc[-1]), "ctx_retained_pct": 100 * c.avg_ts.iloc[-1] / c.avg_ts.iloc[0],
                 "turn_500_200_s": 500 / p.avg_ts + 200 / g.avg_ts})
H = pd.DataFrame(rows); H.round(4).to_csv(TAB / "headline.csv", index=False)
say("## Headline (Bonsai 2, PQ2_0)"); say(H.round(3).to_string(index=False))

# ---------------- bandwidth law ----------------
lb = np.log(H.S_GB * H.r_gen); Bfit = math.exp(lb.mean()); h = stats.t.ppf(0.975, len(lb) - 1) * lb.std(ddof=1) / math.sqrt(len(lb))
pred = Bfit / H.S_GB; r2 = 1 - ((H.r_gen - pred) ** 2).sum() / ((H.r_gen - H.r_gen.mean()) ** 2).sum()
idle = pd.read_csv(S1 / "run-20261212-110617/idle_measurements.csv"); bw1, bwn = idle.membw_1t_copy_GBs.mean(), idle.membw_all_copy_GBs.mean()
say(); say(f"## Bandwidth law: B = {Bfit:.3f} GB/s, 95% CI [{math.exp(lb.mean() - h):.3f}, {math.exp(lb.mean() + h):.3f}], R2 = {r2:.4f}, "
           f"CV of S*r = {100 * (H.S_GB * H.r_gen).std(ddof=1) / (H.S_GB * H.r_gen).mean():.1f} %, max |residual| = {100 * ((H.r_gen - pred) / pred).abs().max():.1f} %")
say(f"   B / copy-1t = {100 * Bfit / bw1:.0f} %, B / copy-8t = {100 * Bfit / bwn:.0f} %  (copy 1t {bw1:.2f}, 8t {bwn:.2f} GB/s)")
pd.DataFrame({"model": H.model, "S_GB": H.S_GB, "r_meas": H.r_gen, "r_pred": pred, "resid_pct": 100 * (H.r_gen - pred) / pred}).round(4).to_csv(TAB / "bandwidth_fit.csv", index=False)

# ---------------- KV-cache traffic model for long conversations ----------------
# bytes of f16 K+V written per token = 2 * n_attention_layers * n_kv_heads * head_dim * 2 bytes
# Bonsai 2 (GGUF metadata, qwen35, full_attention_interval = 4): only every 4th layer is full attention.
# Bonsai 1 (Qwen3 dense, every layer is attention; Qwen3 technical report [3]).
ARCH = {("Bonsai 2", "2B"): (24 // 4, 2, 256), ("Bonsai 2", "4B"): (32 // 4, 4, 256), ("Bonsai 2", "9B"): (32 // 4, 4, 256), ("Bonsai 2", "27B"): (64 // 4, 4, 256),
        ("Bonsai 1", "1.7B"): (28, 8, 128), ("Bonsai 1", "4B"): (36, 8, 128), ("Bonsai 1", "8B"): (36, 8, 128)}
s1 = pd.read_csv(ROOT / "data/bonsai1-reference/summary.csv").set_index("model"); c1d = sorted(S1.glob("ctxdepth-fa0-*"))[-1]
kv = []
for (fam, m), (la, kvh, hd) in ARCH.items():
    kvb = 2 * la * kvh * hd * 2
    if fam == "Bonsai 2": d = load(D2 / f"ctx_fa0_{m}.csv"); S = B[m].model_size.iloc[0] / 1e9
    else: d = load(c1d / f"ctx_{m}.csv"); S = s1.size_GB[m]
    g = d[d.test == "tg"].sort_values("n_depth"); x = g.n_depth.values.astype(float); t = 1 / g.avg_ts.values
    slope, icpt, rr, _, se = stats.linregress(x, t)                       # seconds per generated token, per earlier token
    Beff = S / icpt                                                       # GB/s implied by the empty-conversation time
    pslope = kvb / 1e9 / Beff                                             # predicted extra seconds per earlier token if K/V reads ran at Beff
    D = x[-1]; kv.append({"family": fam, "model": m, "attn_layers": la, "kv_heads": kvh, "head_dim": hd, "kv_KiB_per_token": kvb / 1024,
        "kv_MB_at_D": kvb * D / 1e6, "D": int(D), "S_GB": S, "slope_ms_per_1k": 1e6 * slope, "slope_ci_ms_per_1k": 1e6 * stats.t.ppf(0.975, len(x) - 2) * se,
        "pred_slope_ms_per_1k": 1e6 * pslope, "meas_over_pred": slope / pslope, "lin_R2": rr ** 2,
        "retained_meas_pct": 100 * g.avg_ts.values[-1] / g.avg_ts.values[0], "retained_pred_pct": 100 * icpt / (icpt + pslope * D)})
KV = pd.DataFrame(kv); KV.round(4).to_csv(TAB / "kv_model.csv", index=False)
say(); say("## KV-cache traffic model (flash attention off): per-token time t(d) = t0 + a*d"); say(KV.round(3).to_string(index=False))
# crossing point Bonsai 1 vs Bonsai 2 (linear t(d) models)
say()
for a, b in (("1.7B", "2B"), ("4B", "4B"), ("8B", "9B")):
    k1 = KV[(KV.family == "Bonsai 1") & (KV.model == a)].iloc[0]; k2 = KV[(KV.family == "Bonsai 2") & (KV.model == b)].iloc[0]
    d1 = load(c1d / f"ctx_{a}.csv"); g1 = d1[d1.test == "tg"].sort_values("n_depth"); d2 = load(D2 / f"ctx_fa0_{b}.csv"); g2 = d2[d2.test == "tg"].sort_values("n_depth")
    s_1, i_1 = stats.linregress(g1.n_depth, 1 / g1.avg_ts)[:2]; s_2, i_2 = stats.linregress(g2.n_depth, 1 / g2.avg_ts)[:2]
    say(f"crossing Bonsai 1 {a} / Bonsai 2 {b}: d* = {(i_2 - i_1) / (s_1 - s_2):.0f} tokens")

# ---------------- paired tests ----------------
say(); say("## Paired tests")
tests = []
A = {m: hs(D2 / f"hs_{m}.tsv") for m in M2}; A1 = {m: hs(S1 / f"cascade-20261214/hs_{m}.tsv") for m in ("1.7B", "4B", "8B")}
def add(name, a, b, kind="HellaSwag (McNemar, exact)"):
    idx = a.index.intersection(b.index); a, b = a.loc[idx], b.loc[idx]; b01, b10, p = mcnemar(a, b)
    tests.append({"comparison": name, "test": kind, "n": len(idx), "acc_a": 100 * a.mean(), "acc_b": 100 * b.mean(), "diff_pts": 100 * (b.mean() - a.mean()),
                  "only_a_right": b01, "only_b_right": b10, "p": p})
add("Bonsai 2 2B → 4B", A["2B"], A["4B"]); add("Bonsai 2 4B → 9B", A["4B"], A["9B"]); add("Bonsai 2 9B → 27B", A["9B"], A["27B"])
for a, b in (("1.7B", "2B"), ("4B", "4B"), ("8B", "9B")): add(f"Bonsai 1 {a} → Bonsai 2 {b}", A1[a], A[b])
# perplexity, paired over the same 40 windows (same tokenizer only)
for a, b, la, lb_ in (("4B", "9B", "ppl_4B.log", "ppl_9B.log"), ("2B", "4B", "ppl_2B.log", "ppl_4B.log"), ("9B", "27B", "ppl_9B.log", "ppl_27B.log"),
                      ("PQ2_0 2B", "PTQ1_0 2B", "ppl_2B.log", "ppl_ptq1_2B.log"), ("PQ2_0 4B", "PTQ1_0 4B", "ppl_4B.log", "ppl_ptq1_4B.log")):
    x, y = chunk_nll(D2 / la), chunk_nll(D2 / lb_); dd = y - x; tt = stats.ttest_rel(y, x)
    tests.append({"comparison": f"{a} → {b}", "test": "WikiText-2 NLL per window (paired t)", "n": len(dd), "acc_a": math.exp(x.mean()), "acc_b": math.exp(y.mean()),
                  "diff_pts": 100 * (math.exp(dd.mean()) - 1), "only_a_right": np.nan, "only_b_right": np.nan, "p": tt.pvalue})
# speed, Welch t on the best generation rate (Bonsai 1 sd from its CV)
for a, b in PAIR.items():
    g2 = B[b][B[b].test == "tg"].sort_values("avg_ts").iloc[-1]; n2 = 3 if b == "27B" else 5
    m1, sd1 = s1.best_tg128_tps[a], s1.best_tg128_tps[a] * s1.tg_cv_pct[a] / 100; n1 = 3 if a == "27B" else 5
    tt = stats.ttest_ind_from_stats(m1, sd1, n1, g2.avg_ts, g2.stddev_ts, n2, equal_var=False)
    tests.append({"comparison": f"Bonsai 1 {a} → Bonsai 2 {b}", "test": "best generation rate (Welch t)", "n": n1 + n2, "acc_a": m1, "acc_b": g2.avg_ts,
                  "diff_pts": 100 * (g2.avg_ts / m1 - 1), "only_a_right": np.nan, "only_b_right": np.nan, "p": tt.pvalue})
T = pd.DataFrame(tests)
o = np.argsort(T.p.values); m_ = len(o); holm = np.empty(m_); run = 0.0
for r, i in enumerate(o): run = max(run, min(1.0, (m_ - r) * T.p.values[i])); holm[i] = run
T["p_holm"] = holm; T["holm_threshold_0.05"] = [0.05 / (m_ - list(o).index(i)) for i in range(m_)]; T.to_csv(TAB / "paired_tests.csv", index=False, float_format="%.4g"); say(T.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
(TAB / "stats_summary.md").write_text("\n".join(OUT) + "\n")
