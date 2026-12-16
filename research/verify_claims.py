#!/usr/bin/env python3
"""Recompute every number quoted in paper/paper.md from the raw data, section by section, for a manual side-by-side check.
Run: python research/verify_claims.py"""
import json, math, re
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent; D = sorted(ROOT.glob("data/study2-*"))[-1]; S1 = ROOT / "data/bonsai1-reference"; TAB = ROOT / "research/tables"
def L(p):
    d = pd.read_csv(p); d["test"] = np.where(d.n_gen > 0, "tg", "pp" + d.n_prompt.astype(str)); return d
def pct(a, b): return 100 * (a / b - 1)
M = ["2B", "4B", "9B", "27B"]; B = {m: L(D / f"bench_{m}.csv") for m in M}
print("== 6.1 threads")
for m in M:
    g = B[m][B[m].test == "tg"].set_index("n_threads").avg_ts; p = B[m][B[m].test == "pp512"].set_index("n_threads").avg_ts
    print(f"{m}: tg {g.round(3).to_dict()}  loss@8 {pct(g[8], g.max()):.1f}%  pp512 {p.round(2).to_dict()}")
print("== 6.3 effective bandwidth at 8 threads (S*r)")
for m in M:
    S = B[m].model_size.iloc[0] / 1e9; g = B[m][(B[m].test == "tg") & (B[m].n_threads == 8)].avg_ts.iloc[0]; print(f"{m}: {S * g:.2f} GB/s")
print("== 6.4 thermal share >= 90 C, A55 median during pp by threads")
for m in M:
    tt = pd.read_csv(D / f"telemetry_bench_{m}.csv"); hot = tt[[c for c in tt if c.endswith("_thermal_zone_C")]].max(axis=1)
    print(f"{m}: bench samples >=90C {100 * (hot >= 90).mean():.1f}%  peak {hot.max():.1f}")
for f in sorted(D.glob("telemetry_ctx_*.csv")) + [D / "telemetry_ppl.csv"]:
    tt = pd.read_csv(f); hot = tt[[c for c in tt if c.endswith("_thermal_zone_C")]].max(axis=1)
    print(f"{f.name}: >=90C {100 * (hot >= 90).mean():.1f}%  peak {hot.max():.1f}  median {hot.median():.1f}")
print("== 6.5 pinning")
for tag, tests in (("4B", ("tg", "pp512")), ("27B", ("tg", "pp128"))):
    R = {f.stem[4:]: L(f) for f in sorted((D / f"pinning_{tag}").glob("raw_*.csv"))}
    v = {k: {t: d[d.test == t].avg_ts.iloc[0] for t in tests} for k, d in R.items()}
    for k in v: print(f"{tag} {k}: " + "  ".join(f"{t} {v[k][t]:.3f}" for t in tests))
    for a, b in (("t4_unpinned", "t4_strict_2b2l"), ("t4_unpinned", "t4_strict_poll0"), ("t4_unpinned", "t4_strict_poll100"), ("t6_unpinned", "t6_strict_2b4l"), ("t8_unpinned", "t8_strict_all")):
        print(f"  {tag} {b} vs {a}: " + "  ".join(f"{t} {pct(v[b][t], v[a][t]):+.1f}%" for t in tests))
print("== 6.6 quality"); print(pd.read_csv(D / "ppl.csv").to_string(index=False)); print(pd.read_csv(D / "hs_summary.csv").to_string(index=False))
print("== 6.7 context fa0 / fa1")
for m in M:
    a = L(D / f"ctx_fa0_{m}.csv"); b = L(D / f"ctx_fa1_{m}.csv")
    for t in ("tg", "pp128"):
        x = a[a.test == t].set_index("n_depth").avg_ts; y = b[b.test == t].set_index("n_depth").avg_ts
        print(f"{m} {t}: fa0 {x.round(3).to_dict()} kept {100 * x.iloc[-1] / x.iloc[0]:.1f}%  | fa1/fa0 {(100 * y / x).round(1).to_dict()}")
print("== 6.8 q8_0 cache vs f16 (fa off)")
for m in ("4B", "9B", "27B"):
    q = L(D / f"kvq8_{m}.csv"); f = L(D / f"ctx_fa0_{m}.csv")
    for t in ("tg", "pp128"):
        x = f[f.test == t].set_index("n_depth").avg_ts; y = q[q.test == t].set_index("n_depth").avg_ts
        print(f"{m} {t}: q8 {y.round(3).to_dict()}  f16 {x.round(3).to_dict()}  q8/f16 {(100 * y / x).dropna().round(1).to_dict()}")
print("== 6.9 several users")
for m in M:
    r = [json.loads(l) for l in open(D / f"batched_{m}.jsonl") if l.startswith("{")]
    tot = {q["pl"]: q["speed_tg"] for q in r}; print(f"{m}: total {dict((k, round(v, 2)) for k, v in tot.items())}  +4u {pct(tot[4], tot[1]):.1f}%  8u vs 4u {pct(tot[8], tot[4]):+.1f}%  per-user@4 {tot[4] / 4:.2f}")
print("== 6.10 speculative")
for f in sorted(D.glob("spec_*.log")):
    s = f.read_text(); acc = re.findall(r"accept\s*=\s*([0-9.]+)%", s); dec = re.findall(r"decoded\s+(\d+) tokens in\s+([0-9.]+) seconds", s)
    print(f.name, "accept", acc, "decoded", dec)
for f in sorted(D.glob("base_*.log")):
    s = f.read_text(); e = re.findall(r"eval time =\s*([0-9.]+) ms /\s*(\d+) runs.*?([0-9.]+) tokens per second", s); print(f.name, e[-1] if e else "")
print("== 6.11 cascade"); c = pd.read_csv(TAB / "cascade.csv")
for s in ("2B->9B", "4B->9B", "2B->4B"):
    d = c[c.setup == s]; print(s, "first threshold reaching", d[d.acc_pct >= 61.6].head(1)[["threshold", "acc_pct", "s_per_q"]].values.tolist(), d[d.acc_pct >= 67.6].head(1)[["threshold", "acc_pct", "s_per_q"]].values.tolist())
print(c[c.setup.isin(M)].to_string(index=False))
print("== 6.12 / 6.13"); print(pd.read_csv(TAB / "time_to_answer.csv").to_string(index=False))
for m in M: print(m, "E@6W", round(6 / B[m][B[m].test == "tg"].avg_ts.max(), 2))
print("== 7.1 Bonsai 1"); s1 = pd.read_csv(ROOT / "data/bonsai1-reference/summary.csv").set_index("model"); print(s1[["size_GB", "best_tg128_tps", "best_tg_threads", "tg_cv_pct"]])
for a, b in (("1.7B", "2B"), ("4B", "4B"), ("8B", "9B"), ("27B", "27B")):
    S2 = B[b].model_size.iloc[0] / 1e9; r2 = B[b][B[b].test == "tg"].avg_ts.max()
    print(f"{a}/{b}: size +{pct(S2, s1.size_GB[a]):.1f}%  speed {pct(r2, s1.best_tg128_tps[a]):+.1f}%  Seff B1 {s1.size_GB[a] * s1.best_tg128_tps[a]:.2f} B2 {S2 * r2:.2f}")
print(pd.read_csv(TAB / "bits_per_byte.csv").to_string(index=False))
print("== 7.2 PTQ1_0")
for m in ("2B", "4B"):
    p = L(D / f"bench_ptq1_{m}.csv")
    print(m, "PTQ tg", p[p.test == "tg"].set_index("n_threads").avg_ts.round(2).to_dict(), "pp512", p[p.test == "pp512"].set_index("n_threads").avg_ts.round(2).to_dict(), "S", p.model_size.iloc[0] / 1e9)
print("== membw spot check (1 thread copy, triad):", (D / "membw_idle.txt").read_text().strip())
