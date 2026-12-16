#!/usr/bin/env python3
"""Study 2 figures (Ternary Bonsai 2 on the Orange Pi 4 Pro). 
Convention: Bonsai 2 PQ2_0 (main) = filled markers, solid lines; comparisons (PTQ1_0 packing, Bonsai 1) = open markers, dashed lines.
Run: python research/figures2.py   (reads data/study2-*/ and data/bonsai1-reference/)"""
import json, math, re
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker as mt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
D2 = sorted(ROOT.glob("data/study2-*"))[-1]; S1 = ROOT / "data/bonsai1-reference"
FIG = ROOT / "research/figures"; TAB = ROOT / "research/tables"; FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 6.8, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
    "figure.titlesize": 9, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True, "axes.grid": True, "grid.color": "#E4E4E4", "grid.linewidth": 0.5,
    "axes.axisbelow": True, "lines.linewidth": 1.3, "lines.markersize": 4.5, "errorbar.capsize": 2, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42, "svg.fonttype": "none", "hatch.linewidth": 0.7})
W1, W2, H = 5.5, 7.2, 2.7; FS = 6.5; REF = "#6E6E6E"; INK = "#262626"
M2 = ["2B", "4B", "9B"]
C = {"2B": "#5B8FD0", "4B": "#E8875B", "9B": "#3FB08C", "27B": "#D4A72C"}
MK = {"2B": "o", "4B": "s", "9B": "^", "27B": "D"}
C1 = {"1.7B": C["2B"], "4B": C["4B"], "8B": C["9B"], "27B": C["27B"]}; MK1 = {"1.7B": "o", "4B": "s", "8B": "^", "27B": "D"}
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
def ci95(sd, n): return T975[n - 1] * np.asarray(sd, float) / np.sqrt(n)
def dk(c, f=0.62): r, g, b = matplotlib.colors.to_rgb(c); return (r * f, g * f, b * f)
def below(fig, h, ncol=None): fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=ncol or len(h), frameon=False)
def thr_axis(ax): ax.set_xticks([1, 2, 4, 6, 8]); ax.set_xlim(0.5, 8.5); ax.xaxis.set_minor_locator(mt.NullLocator()); ax.set_xlabel("Threads $n_t$")
def yax(ax, hi, st): ax.set_ylim(0, hi); ax.yaxis.set_major_locator(mt.MultipleLocator(st)); ax.yaxis.set_minor_locator(mt.MultipleLocator(st / 2))
TPS = r"tokens s$^{-1}$"
SETUP = ("Orange Pi 4 Pro (Allwinner A733: 2× Cortex-A76 @ 2.0 GHz + 6× Cortex-A55 @ 1.8 GHz, 12 GB LPDDR5), "
         "PrismML llama.cpp prism-b12368 (cefef7c), CPU backend")
CAP = []
def save(fig, name, cap):
    MD = {"png": {}, "pdf": {"CreationDate": None}, "svg": {"Date": None}}   # no timestamps in the files
    for e in ("png", "pdf", "svg"): fig.savefig(FIG / f"{name}.{e}", metadata=MD[e])
    plt.close(fig); CAP.append(f"**{name}.** {cap}\n"); print("wrote", name)
def load(p):
    d = pd.read_csv(p); d["test"] = np.where(d.n_gen > 0, "tg", "pp" + d.n_prompt.astype(str)); return d
def reps(d): return int(d.repetitions.iloc[0]) if "repetitions" in d else (len(str(d.samples_ns.iloc[0]).split()) if "samples_ns" in d else 3)

for old in FIG.glob("*"):
    if old.suffix in (".png", ".pdf", ".svg") and not old.name.startswith("compare_"): old.unlink()
MA = [m for m in M2 + ["27B"] if (D2 / f"bench_{m}.csv").exists()]
B = {m: load(D2 / f"bench_{m}.csv") for m in MA}
RP = {m: (3 if m == "27B" else 5) for m in MA}
BP = {m: load(D2 / f"bench_ptq1_{m}.csv") for m in ("2B", "4B") if (D2 / f"bench_ptq1_{m}.csv").exists()}
size = {m: B[m].model_size.iloc[0] / 1e9 for m in MA}; size_p = {m: BP[m].model_size.iloc[0] / 1e9 for m in BP}
best_tg = {m: B[m][B[m].test == "tg"].avg_ts.max() for m in MA}; best_pp = {m: B[m][B[m].test == "pp512"].avg_ts.max() for m in MA}
ppl = pd.read_csv(D2 / "ppl.csv", dtype={"model": str}).set_index("model")
bpb = pd.read_csv(TAB / "bits_per_byte.csv", dtype={"model": str}) if (TAB / "bits_per_byte.csv").exists() else None
H2 = [Line2D([], [], color=C[m], marker=MK[m], mec=dk(C[m]), label=f"Bonsai 2 {m}") for m in M2]
HA = [Line2D([], [], color=C[m], marker=MK[m], mec=dk(C[m]), label=f"Bonsai 2 {m}") for m in MA]
def cat(ax): ax.grid(False, axis="x"); ax.tick_params(axis="x", which="both", length=0); ax.xaxis.set_minor_locator(mt.NullLocator())
def phases(m, tag=None):
    tag = tag or m; tt = pd.read_csv(D2 / f"telemetry_bench_{tag}.csv"); b = pd.read_csv(D2 / f"bench_{tag}.csv")
    st = [pd.Timestamp(x).timestamp() for x in b.test_time] + [tt.epoch.iloc[-1] + 1]; tt["test"] = None; tt["thr"] = np.nan
    for i, q in b.iterrows():
        w = (tt.epoch >= st[i]) & (tt.epoch < st[i + 1]); tt.loc[w, "test"] = "tg" if q.n_gen > 0 else f"pp{q.n_prompt}"; tt.loc[w, "thr"] = q.n_threads
    tt["hot"] = tt[[c for c in tt.columns if c.endswith("_thermal_zone_C")]].max(axis=1)
    tt["a55"] = tt[[f"cpu{i}_MHz" for i in range(6)]].mean(axis=1); tt["a76"] = tt[["cpu6_MHz", "cpu7_MHz"]].mean(axis=1)
    return tt[tt.test.notna()]
def lab(ax, txt, xy, dx=8, dy=4):
    """Point label with a white backing box; flips to the left of the point when it would run past the right edge."""
    x0, x1 = ax.get_xlim(); left = (xy[0] - x0) / (x1 - x0) > 0.72
    ax.annotate(txt, xy, xytext=(-dx if left else dx, dy), textcoords="offset points", fontsize=FS, ha="right" if left else "left", va="bottom",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=5, annotation_clip=False)
TEL = {m: phases(m) for m in MA if (D2 / f"telemetry_bench_{m}.csv").exists()}

# Fig 0 overview: answer quality vs speed, Bonsai 2 only
_hs0 = pd.read_csv(D2 / "hs_summary.csv", dtype={"model": str}).set_index("model")
acc2 = {m: float(_hs0.acc_norm_final[m].rstrip("%")) for m in MA}
BOX = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9)
fig, ax = plt.subplots(figsize=(W1, H))
ax.axvspan(5, 15, color="#F1F1F1", lw=0, zorder=0); ax.text(14.8, 41, "≥ 5 tokens s$^{-1}$ (reading speed)", ha="right", va="bottom", fontsize=FS, color=REF)
POS2 = {"2B": (-9, 0, "right"), "4B": (9, 0, "left"), "9B": (9, 0, "left"), "27B": (9, 0, "left")}
for m in MA:
    dx, dy, ha = POS2[m]
    ax.plot(best_tg[m], acc2[m], marker=MK[m], ms=7, color=C[m], mec=dk(C[m]), ls="none", zorder=4)
    ax.annotate(f"Bonsai 2 {m}", (best_tg[m], acc2[m]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=FS + 0.5, color=INK, bbox=BOX, zorder=5)
ax.set_xlim(0, 15); ax.xaxis.set_major_locator(mt.MultipleLocator(2)); ax.xaxis.set_minor_locator(mt.MultipleLocator(1))
ax.set_ylim(40, 75); ax.yaxis.set_major_locator(mt.MultipleLocator(5)); ax.yaxis.set_minor_locator(mt.MultipleLocator(2.5))
ax.set_xlabel(r"Best generation rate $r_\mathrm{gen}$ (" + TPS + ")"); ax.set_ylabel("HellaSwag accuracy (%)")
ax.set_title("Answer quality versus speed on the Orange Pi 4 Pro")
save(fig, "fig0_overview", "Headline result: HellaSwag accuracy (acc_norm; 300 questions, Bonsai 2 27B: 100) against best generation rate on the Orange Pi 4 Pro "
     "(2 threads) for the four Ternary Bonsai 2 models (PQ2_0). "
     "Linear axes; accuracy axis from 40 % (chance is 25 %). Shaded: at least 5 tokens s⁻¹. Up and to the right is better. " + SETUP + ".")


# ===================== MAIN FIGURES: Bonsai 2 (PQ2_0) only =====================
# Fig 1 thread scaling
fig, axs = plt.subplots(1, 2, figsize=(W2, H), gridspec_kw={"wspace": 0.25})
for ax, test, title, ylab, hi, st, L in ((axs[0], "tg", "Token generation (tg128)", r"$r_\mathrm{gen}$ (" + TPS + ")", 14, 2, "a"),
                                         (axs[1], "pp512", "Prompt processing (pp512)", r"$r_\mathrm{pp}$ (" + TPS + ")", 45, 5, "b")):
    ax.axvspan(0.5, 2.5, color="#F1F1F1", lw=0, zorder=0); ax.text(1.5, 0.96, "A76\nonly", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=FS, color=REF)
    for m in MA:
        d = B[m][B[m].test == test].sort_values("n_threads")
        ax.errorbar(d.n_threads, d.avg_ts, yerr=ci95(d.stddev_ts, RP[m]), color=C[m], marker=MK[m], mec=dk(C[m]), ecolor=dk(C[m]))
    thr_axis(ax); yax(ax, hi, st); ax.set_ylabel(ylab); ax.set_title(f"({L}) {title}", loc="left")
below(fig, HA); fig.suptitle("Throughput of Ternary Bonsai 2 versus thread count", y=1.02)
save(fig, "fig1_thread_scaling", "Generation (a) and prompt processing (b) of Ternary Bonsai 2 (PQ2_0) versus thread count. Mean ± 95 % CI, n = 5 (27B: n = 3, threads 2–8, 32 generated tokens). Linear axes; "
     "the panels use different y ranges. Generation peaks at 2 threads (the two A76 cores), prompt processing at 8 (27B: 6). " + SETUP + ".")
# Fig 2 bandwidth law, with 95 % band of the fit and the board's measured copy bandwidth (5 idle rounds, same board)
idle = pd.read_csv(S1 / "run-20261212-110617/idle_measurements.csv"); BW1, BWN = idle.membw_1t_copy_GBs.mean(), idle.membw_all_copy_GBs.mean()
lb = np.array([math.log(size[m] * best_tg[m]) for m in MA]); nB = len(lb); fitB = math.exp(lb.mean())
hB = T975[nB - 1] * lb.std(ddof=1) / math.sqrt(nB); B_lo, B_hi = math.exp(lb.mean() - hB), math.exp(lb.mean() + hB)
fig, ax = plt.subplots(figsize=(W1, H)); xs = np.linspace(0.25, 8, 300)
ax.fill_between(xs, B_lo / xs, B_hi / xs, color="#D6D6D6", alpha=0.6, lw=0, zorder=1)
ax.plot(xs, fitB / xs, color=INK, lw=1.0, zorder=2)
ax.plot(xs, BW1 / xs, color=REF, lw=0.8, ls="--", zorder=2); ax.plot(xs, BWN / xs, color=REF, lw=0.8, ls=":", zorder=2)
for m in MA:
    ax.plot(size[m], best_tg[m], marker=MK[m], color=C[m], mec=dk(C[m]), ms=6, ls="none", zorder=4)
ax.set_xlim(0, 8)
for m in MA: lab(ax, f"Bonsai 2 {m}  ({best_tg[m]:.2f})", (size[m], best_tg[m]), dx=7, dy=5)
ax.xaxis.set_major_locator(mt.MultipleLocator(1)); ax.xaxis.set_minor_locator(mt.MultipleLocator(0.5)); yax(ax, 14, 2)
ax.set_xlabel("Model weight size $S$ (GB)"); ax.set_ylabel(r"Best $r_\mathrm{gen}$ (" + TPS + ")"); ax.set_title("Generation rate follows memory bandwidth")
below(fig, ncol=2, h=[Line2D([], [], color=INK, lw=1, label=f"fit $r = B/S$, B = {fitB:.2f} GB s$^{{-1}}$"),
                      Patch(color="#D6D6D6", alpha=0.6, label=f"95 % CI of B [{B_lo:.2f}, {B_hi:.2f}]"),
                      Line2D([], [], color=REF, ls="--", lw=0.8, label=f"copy bandwidth, 1 thread ({BW1:.2f})"),
                      Line2D([], [], color=REF, ls=":", lw=0.8, label=f"copy bandwidth, 8 threads ({BWN:.2f})")])
save(fig, "fig2_bandwidth_model", f"Best generation rate versus weight size S (PQ2_0; tensor bytes as reported by llama-bench, about 1 % below the file size). Solid: least-squares fit (log space) of r = B/S, B = {fitB:.2f} GB s⁻¹; "
     f"grey band: its 95 % CI ({B_lo:.2f}–{B_hi:.2f}, Student t, n = {nB}). Dashed / dotted: r = B/S at the board's measured idle copy bandwidth "
     f"(STREAM-style, mean of 5 idle rounds: {BW1:.2f} GB s⁻¹ with 1 thread, {BWN:.2f} with 8). " + SETUP + ".")
# Fig 3 why more threads slow generation
fig, ax = plt.subplots(figsize=(W1, H))
for m in MA:
    d = B[m][B[m].test == "tg"].sort_values("n_threads"); ax.plot(d.n_threads, d.avg_ts * size[m], color=C[m], marker=MK[m], mec=dk(C[m]))
thr_axis(ax); yax(ax, 10, 2); ax.set_ylabel(r"Effective bandwidth $S \cdot r_\mathrm{gen}$ (GB s$^{-1}$)"); ax.set_title("Why more threads slow generation")
eb8 = [B[m][(B[m].test == "tg") & (B[m].n_threads == 8)].avg_ts.iloc[0] * size[m] for m in MA]
below(fig, HA); save(fig, "fig3_thread_penalty", "Bytes read per second during generation (weight size × generation rate) versus threads. The rate peaks at 2 threads and falls as "
     f"threads land on the slower A55 cores; at 8 threads the models read only {min(eb8):.1f}–{max(eb8):.1f} GB s⁻¹, so memory is not saturated: every "
     "step waits for the slowest thread. " + SETUP + ".")
# Fig 4 temperature per model
MT = list(TEL); fig, ax = plt.subplots(figsize=(W1, H)); data = [TEL[m].hot.values for m in MT]
bp = ax.boxplot(data, widths=0.5, whis=(5, 95), patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=1.1))
for b_, m in zip(bp["boxes"], MT): b_.set_facecolor(C[m]); b_.set_edgecolor(dk(C[m]))
ax.axhline(90, color=REF, ls="--", lw=0.8)
for i, m in enumerate(MT): ax.text(i + 1, 102, f"{100 * (TEL[m].hot >= 90).mean():.0f}%", ha="center", fontsize=FS)
ax.text((len(MT) + 1) / 2, 107, r"share of samples $\geq 90$ °C", ha="center", fontsize=FS, color=REF)
ax.set_xticks(range(1, len(MT) + 1)); ax.set_xticklabels([f"Bonsai 2 {m}" for m in MT]); cat(ax); ax.set_ylim(40, 110); ax.yaxis.set_major_locator(mt.MultipleLocator(10))
ax.set_ylabel("Hottest thermal zone (°C)"); ax.set_title("SoC temperature during each speed sweep")
below(fig, [Line2D([], [], color=REF, ls="--", label="trip point 90 °C")])
save(fig, "fig4_temperature", "Hottest of five thermal zones, 1 Hz, during each model's speed sweep (all thread counts; 27B: threads 2–8). Box = interquartile range, whiskers 5–95 %. Heatsink + 5 V fan, room 20–24 °C.")
# Fig 5 A55 throttling per phase
fig, axs = plt.subplots(1, 2, figsize=(W2, H), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, test, t, L in ((axs[0], "pp512", "Prompt processing (pp512)", "a"), (axs[1], "tg", "Token generation", "b")):
    for m in MT:
        d = TEL[m][TEL[m].test == test].groupby("thr").a55.median(); ax.plot(d.index, d.values, color=C[m], marker=MK[m], mec=dk(C[m]))
    ax.axhline(1794, color=REF, ls="--", lw=0.8); thr_axis(ax); yax(ax, 2000, 250); ax.set_title(f"({L}) {t}", loc="left")
axs[0].set_ylabel("Median A55 clock (MHz)"); below(fig, HA + [Line2D([], [], color=REF, ls="--", label="max 1794 MHz")])
fig.suptitle("Thermal throttling of the slow cores by phase", y=1.02)
save(fig, "fig5_a55_throttling", "Median clock of the six Cortex-A55 cores during each llama-bench phase (telemetry aligned to test start times). " + SETUP + ".")
# Fig 6 pinning
def rd(lab, test):
    d = load(D2 / f"pinning_4B/raw_{lab}.csv"); q = d[d.test == ("tg" if test == "tg" else "pp512")].iloc[0]; return q.avg_ts, float(ci95(q.stddev_ts, 3))
pairs = {4: ("t4_unpinned", "t4_strict_2b2l"), 6: ("t6_unpinned", "t6_strict_2b4l"), 8: ("t8_unpinned", "t8_strict_all")}
fig, axs = plt.subplots(1, 2, figsize=(W2, H), gridspec_kw={"wspace": 0.25})
for ax, test, t, hi, st, L in ((axs[0], "tg", "Token generation", 8, 1, "a"), (axs[1], "pp", "Prompt processing (pp512)", 20, 5, "b")):
    x = np.arange(3); U = [rd(u, test) for u, _ in pairs.values()]; Pn = [rd(p, test) for _, p in pairs.values()]
    ax.bar(x - 0.19, [u[0] for u in U], 0.36, yerr=[u[1] for u in U], color="white", edgecolor=dk(C["4B"]), lw=0.7, ecolor=INK)
    ax.bar(x + 0.19, [p[0] for p in Pn], 0.36, yerr=[p[1] for p in Pn], color=C["4B"], edgecolor=dk(C["4B"]), lw=0.7, ecolor=INK)
    for xi, u, p in zip(x, U, Pn): ax.text(xi + 0.19, p[0] + p[1] + hi * 0.02, rf"${(p[0] / u[0] - 1) * 100:+.0f}\%$", ha="center", fontsize=FS)
    ax.axhline(rd("t2_strict_big", test)[0], color=REF, ls="--", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(["4", "6", "8"]); cat(ax); ax.set_xlabel("Threads $n_t$"); yax(ax, hi, st); ax.set_ylabel(TPS); ax.set_title(f"({L}) {t}", loc="left")
below(fig, [Patch(fc="white", ec=dk(C["4B"]), label="Linux scheduler"), Patch(fc=C["4B"], ec=dk(C["4B"]), label="pinned (--cpu-strict 1)"), Line2D([], [], color=REF, ls="--", label="2 threads pinned to A76")])
fig.suptitle("Effect of CPU pinning (Bonsai 2 4B)", y=1.02)
save(fig, "fig6_pinning_4B", "Strict pinning versus the Linux scheduler, masks 4 t = 2 A76 + 2 A55, 6 t = 2 A76 + 4 A55, 8 t = all. Mean ± 95 % CI, n = 3. Panels use different ranges. " + SETUP + ".")
# Fig 7 quality and model choice (within Bonsai 2)
MQ = [m for m in MA if m in ppl.index]; HQ = [h for h, m in zip(HA, MA) if m in MQ]
fig, axs = plt.subplots(1, 2, figsize=(W2, H), gridspec_kw={"wspace": 0.28})
for m in MQ:
    axs[0].errorbar(size[m], ppl.ppl[m], yerr=1.96 * ppl.ppl_err[m], marker=MK[m], color=C[m], mec=dk(C[m]), ecolor=dk(C[m]), ms=6, ls="none")
    axs[1].errorbar(best_tg[m], ppl.ppl[m], yerr=1.96 * ppl.ppl_err[m], marker=MK[m], color=C[m], mec=dk(C[m]), ecolor=dk(C[m]), ms=6, ls="none")
axs[1].axvspan(5, 14, color="#F1F1F1", lw=0, zorder=0); axs[1].text(13.7, 0.04, "≥ 5 tokens s$^{-1}$\n(reading speed)", transform=axs[1].get_xaxis_transform(), ha="right", fontsize=FS, color=REF)
axs[0].set_xlim(0, 8); axs[0].xaxis.set_major_locator(mt.MultipleLocator(1)); axs[0].set_xlabel("Weight size $S$ (GB)")
axs[1].set_xlim(0, 14); axs[1].xaxis.set_major_locator(mt.MultipleLocator(2)); axs[1].set_xlabel(r"Best $r_\mathrm{gen}$ (" + TPS + ")")
for ax, L, t in ((axs[0], "a", "Quality versus size"), (axs[1], "b", "Quality versus speed")):
    yax(ax, 25, 5); ax.set_ylabel("WikiText-2 perplexity (lower = better)"); ax.set_title(f"({L}) {t}", loc="left")
below(fig, HQ); fig.suptitle("Quality of Ternary Bonsai 2 (WikiText-2)", y=1.02)
save(fig, "fig8_quality", "WikiText-2 perplexity ± 95 % interval (512-token windows, first 40; 2 threads on the A76 cores) versus file size (a) and best generation rate (b). "
     "Shaded: at least 5 tokens s⁻¹. The 9B is barely better than the 4B on this test, while HellaSwag (Fig. 7) separates them clearly; the 27B is far better but slow. " + SETUP + ".")
# Fig 8 long conversations
fig, axs = plt.subplots(1, 2, figsize=(W2, H), gridspec_kw={"wspace": 0.25}); CTX = {}
for m in [m for m in MA if (D2 / f"ctx_fa0_{m}.csv").exists()]:
    d = load(D2 / f"ctx_fa0_{m}.csv"); CTX[m] = d
    for ax, kind, rel in ((axs[0], "tg", False), (axs[1], "tg", True)):
        g = d[d.test == kind].sort_values("n_depth"); y = 100 * g.avg_ts / g.avg_ts.iloc[0] if rel else g.avg_ts
        ax.plot(g.n_depth, y, color=C[m], marker=MK[m], mec=dk(C[m]))
_c1 = sorted(S1.glob("ctxdepth-fa0-*"))[-1]
for m1 in ("1.7B", "4B", "8B"):                     # Bonsai 1 (identical settings), open + dashed
    d1 = load(_c1 / f"ctx_{m1}.csv"); g1 = d1[d1.test == "tg"].sort_values("n_depth")
    axs[0].plot(g1.n_depth, g1.avg_ts, color=C1[m1], ls="--", lw=1.0, marker=MK1[m1], mfc="white", mec=dk(C1[m1]))
    axs[1].plot(g1.n_depth, 100 * g1.avg_ts / g1.avg_ts.iloc[0], color=C1[m1], ls="--", lw=1.0, marker=MK1[m1], mfc="white", mec=dk(C1[m1]))
for ax, L, t in ((axs[0], "a", "Generation rate"), (axs[1], "b", "Relative to an empty conversation")):
    ax.set_xticks([0, 512, 1024, 2048, 4096]); ax.set_xlim(-150, 4250); ax.xaxis.set_minor_locator(mt.MultipleLocator(256)); ax.set_xlabel("Tokens already in the conversation $d$"); ax.set_title(f"({L}) {t}", loc="left")
yax(axs[0], 14, 2); axs[0].set_ylabel(r"$r_\mathrm{gen}$ (" + TPS + ")"); yax(axs[1], 105, 20); axs[1].set_ylabel("% of the rate at $d$ = 0")
below(fig, [h for h, m in zip(HA, MA) if m in CTX] + [Line2D([], [], color="0.4", ls="--", marker="o", mfc="white", label="Bonsai 1 1.7B / 4B / 8B (open)")], ncol=3)
fig.suptitle("Long conversations: Bonsai 2 barely slows down, Bonsai 1 does", y=1.02)
ret = {m: (lambda g: g.avg_ts.iloc[-1] / g.avg_ts.iloc[0])(CTX[m][CTX[m].test == "tg"].sort_values("n_depth")) for m in M2}
save(fig, "fig9_context", "Generation rate versus tokens already in the conversation (llama-bench -d, 2 threads, flash attention off, f16 KV cache, 2 repetitions; 27B: up to 2,048 tokens, 1 repetition, 32 generated tokens). "
     f"Filled, solid: Bonsai 2 (PQ2_0); open, dashed: Bonsai 1 1.7B/4B/8B measured with identical settings. At 4,096 tokens Bonsai 2 keeps {min(ret.values()) * 100:.0f}–{max(ret.values()) * 100:.0f} % "
     "of its empty-conversation speed, Bonsai 1 44–60 %; Bonsai 2 becomes the faster family after 490 (2B vs 1.7B), 910 (4B) and 1,150 tokens (9B vs 8B) of context (linear fits, Table 5). Flash attention on: Fig. 10. " + SETUP + ".")
# Fig 9 KV cache
fig, axs = plt.subplots(1, 2, figsize=(W2, H), gridspec_kw={"wspace": 0.25})
for m in ("4B", "9B"):
    f16 = CTX[m]; q8 = load(D2 / f"kvq8_{m}.csv")
    for ax, kind in ((axs[0], "tg"), (axs[1], "pp128")):
        a = f16[(f16.test == kind) & (f16.n_depth <= 2048)].sort_values("n_depth"); b = q8[q8.test == kind].sort_values("n_depth")
        ax.plot(a.n_depth, a.avg_ts, color=C[m], marker=MK[m], mec=dk(C[m])); ax.plot(b.n_depth, b.avg_ts, color=C[m], ls="--", marker=MK[m], mfc="white", mec=dk(C[m]))
for ax, L, t, hi, st in ((axs[0], "a", "Generation", 8, 1), (axs[1], "b", "Prompt processing (pp128)", 16, 2)):
    ax.set_xticks([0, 512, 1024, 2048]); ax.set_xlim(-100, 2150); ax.xaxis.set_minor_locator(mt.MultipleLocator(256)); ax.set_xlabel("Tokens already in the conversation $d$")
    yax(ax, hi, st); ax.set_ylabel(TPS); ax.set_title(f"({L}) {t}", loc="left")
below(fig, [Line2D([], [], color=C[m], marker=MK[m], mec=dk(C[m]), label=f"Bonsai 2 {m}") for m in ("4B", "9B")] +
      [Line2D([], [], color="0.4", marker="o", label="default: f16 cache, flash attention off"), Line2D([], [], color="0.4", ls="--", marker="o", mfc="white", label="q8_0 cache (needs flash attention on)")], ncol=2)
fig.suptitle("8-bit (q8_0) KV cache versus the default", y=1.02)
save(fig, "fig11_kv_cache", "Default f16 KV cache with flash attention off versus q8_0 KV cache (which requires flash attention on), 2 threads, 2 repetitions. Panels use different ranges. "
     "The q8_0 cache is up to 8 % faster on an empty or short context and slower from about 1,000 tokens; 27B values are given in the text (§6.8). " + SETUP + ".")
# Fig 10 several users
rows = []; MBU = [m for m in MA if (D2 / f"batched_{m}.jsonl").exists()]
for m in MBU:
    for l in open(D2 / f"batched_{m}.jsonl"):
        if l.startswith("{"): q = json.loads(l); rows.append({"model": m, "users": q["pl"], "total": q["speed_tg"], "per_user": q["speed_tg"] / q["pl"]})
BB = pd.DataFrame(rows); BB.round(3).to_csv(TAB / "parallel_users.csv", index=False)
fig, axs = plt.subplots(1, 2, figsize=(W2, H), gridspec_kw={"wspace": 0.25})
for ax, col, t, L in ((axs[0], "total", "Total generation rate", "a"), (axs[1], "per_user", "Rate per user", "b")):
    for m in MBU:
        d = BB[BB.model == m].sort_values("users"); ax.plot(d.users, d[col], color=C[m], marker=MK[m], mec=dk(C[m]))
    ax.set_xticks([1, 2, 4, 8]); ax.set_xlim(0.5, 8.5); ax.xaxis.set_minor_locator(mt.NullLocator()); ax.set_xlabel("Parallel users"); yax(ax, 20, 2)
    ax.set_ylabel(r"$r_\mathrm{gen}$ (" + TPS + ")"); ax.set_title(f"({L}) {t}", loc="left")
below(fig, [h for h, m in zip(HA, MA) if m in MBU]); fig.suptitle("Serving several users at once", y=1.02); g = BB.set_index(["model", "users"]).total
save(fig, "fig12_parallel_users", "llama-batched-bench, 128-token prompt + 128 generated tokens per user (27B: 32), 2 threads pinned to the A76 cores, flash attention off. 4 users raise the total by "
     f"{min(g[(m, 4)] / g[(m, 1)] for m in M2) * 100 - 100:.0f}–{max(g[(m, 4)] / g[(m, 1)] for m in M2) * 100 - 100:.0f} % for the small models" + (f" and by {g[('27B', 4)] / g[('27B', 1)] * 100 - 100:.0f} % for the 27B" if ("27B", 4) in g.index else "") + "; 8 add little. " + SETUP + ".")
# Fig 11 chat-turn time
SCN = [("short", 100, 100), ("typical", 500, 200), ("long document", 2000, 300)]
TT = pd.DataFrame([{"model": m, "scenario": s, "prompt_s": a / best_pp[m], "answer_s": b / best_tg[m]} for m in MA for s, a, b in SCN]); TT["total_s"] = TT.prompt_s + TT.answer_s
TT.round(1).to_csv(TAB / "time_to_answer.csv", index=False)
fig, ax = plt.subplots(figsize=(W1, H + 0.6 * len(MA) / 3)); y0 = 0; ticks_ = []
for m in MA:
    for k, (s, a, b) in enumerate(SCN):
        r = TT[(TT.model == m) & (TT.scenario == s)].iloc[0]; yy = y0 - 0.27 * k
        ax.barh(yy, r.prompt_s / 60, 0.25, color="white", edgecolor=dk(C[m]), hatch="////", lw=0.6)
        ax.barh(yy, r.answer_s / 60, 0.25, left=r.prompt_s / 60, color=C[m], edgecolor=dk(C[m]), lw=0.6, alpha=(0.55, 0.8, 1.0)[k])
        ax.text((r.prompt_s + r.answer_s) / 60 + 0.05, yy, (f"{r.total_s:.0f} s" if r.total_s < 90 else f"{r.total_s / 60:.1f} min") + f"  ({a}→{b})", va="center", fontsize=6)
    ticks_.append(y0 - 0.27); y0 -= 1
ax.set_yticks(ticks_); ax.set_yticklabels([f"Bonsai 2 {m}" for m in MA]); ax.grid(False, axis="y"); ax.tick_params(axis="y", which="both", length=0); ax.yaxis.set_minor_locator(mt.NullLocator())
xmax = 2 * math.ceil(TT.total_s.max() / 60 * 1.3 / 2); ax.set_xlim(0, xmax); ax.xaxis.set_major_locator(mt.MultipleLocator(2 if xmax > 10 else 1)); ax.xaxis.set_minor_locator(mt.MultipleLocator(1 if xmax > 10 else 0.5))
ax.set_xlabel("Time until the answer is complete (min)"); ax.set_title("Time for a chat turn")
below(fig, [Patch(fc="white", ec="0.35", hatch="////", label="reading the question"), Patch(fc="0.55", ec="0.35", label="writing the answer")])
save(fig, "fig13_time_to_answer", "Time for three chat turns per model (question → answer tokens), from the best prompt rate (pp512) and best generation rate. " + SETUP + ".")
# Fig 12 energy estimate
fig, ax = plt.subplots(figsize=(W1, H)); x = np.arange(len(MA))
for xi, m in zip(x, MA):
    lo, hi_, mid = 4 / best_tg[m], 8 / best_tg[m], 6 / best_tg[m]
    ax.bar(xi, mid, 0.55, color=C[m], edgecolor=dk(C[m]), lw=0.7, yerr=[[mid - lo], [hi_ - mid]], ecolor=INK); ax.text(xi, hi_ + (0.25 if "27B" in MA else 0.08), f"{mid:.2f} J", ha="center", va="bottom", fontsize=FS)
ax.set_xticks(x); ax.set_xticklabels([f"Bonsai 2 {m}" for m in MA]); cat(ax); yax(ax, 10 if "27B" in MA else 3, 2 if "27B" in MA else 0.5)
ax.set_ylabel(r"Energy per token $E_\mathrm{tok}$ (J)"); ax.set_title(r"Estimated energy per generated token, $E = P / r_\mathrm{gen}$")
below(fig, [Patch(fc="0.75", ec="0.35", label="estimate at P = 6 W"), Line2D([], [], color=INK, marker="|", ms=9, ls="none", label="range P = 4–8 W")])
save(fig, "fig14_energy", "Estimated, not measured (no current sensor): energy per token = assumed board power (4–8 W, an assumed range) ÷ best generation rate. " + SETUP + ".")

# Fig 13 flash attention on vs off (long conversations)
FA = {m: load(D2 / f"ctx_fa1_{m}.csv") for m in MA if (D2 / f"ctx_fa1_{m}.csv").exists()}
FA = {m: d for m, d in FA.items() if m in CTX and len(d) == len(CTX[m])}   # complete sweeps only
if FA:
    fig, axs = plt.subplots(1, 2, figsize=(W2, H), gridspec_kw={"wspace": 0.25})
    for m in FA:
        a = CTX[m][CTX[m].test == "tg"].sort_values("n_depth"); b = FA[m][FA[m].test == "tg"].sort_values("n_depth")
        axs[0].plot(a.n_depth, a.avg_ts, color=C[m], marker=MK[m], mec=dk(C[m]))
        axs[0].plot(b.n_depth, b.avg_ts, color=C[m], ls="--", marker=MK[m], mfc="white", mec=dk(C[m]))
        axs[1].plot(b.n_depth, 100 * b.avg_ts.values / a.avg_ts.values, color=C[m], marker=MK[m], mec=dk(C[m]))
    axs[1].axhline(100, color=REF, ls="--", lw=0.8)
    for ax, L, tt_ in ((axs[0], "a", "Generation rate"), (axs[1], "b", "Flash attention on, relative to off")):
        ax.set_xticks([0, 512, 1024, 2048, 4096]); ax.set_xlim(-150, 4250); ax.xaxis.set_minor_locator(mt.MultipleLocator(256)); ax.set_xlabel("Tokens already in the conversation $d$"); ax.set_title(f"({L}) {tt_}", loc="left")
    yax(axs[0], 14, 2); axs[0].set_ylabel(r"$r_\mathrm{gen}$ (" + TPS + ")"); yax(axs[1], 110, 20); axs[1].set_ylabel("% of the rate with flash attention off")
    below(fig, [h for h, m in zip(HA, MA) if m in FA] + [Line2D([], [], color="0.4", marker="o", label="flash attention off (solid)"), Line2D([], [], color="0.4", ls="--", marker="o", mfc="white", label="flash attention on (dashed)")], ncol=5)
    fig.suptitle("Flash attention on versus off", y=1.02)
    fr = {m: (lambda a, b: b.avg_ts.iloc[-1] / a.avg_ts.iloc[-1])(CTX[m][CTX[m].test == "tg"].sort_values("n_depth"), FA[m][FA[m].test == "tg"].sort_values("n_depth")) for m in FA if m in M2}
    save(fig, "fig10_flash_attention", "Generation rate versus conversation length with flash attention off (default here, solid) and on (dashed); 2 threads, f16 KV cache, 2 repetitions. "
         f"At 4,096 tokens, flash attention on keeps only {min(fr.values()) * 100:.0f}–{max(fr.values()) * 100:.0f} % of the off rate; prompt reading is unaffected (±2 %). " + SETUP + ".")
# Fig 14 HellaSwag accuracy and cascade (Bonsai 2 only)
def hsload(path):
    d = pd.read_csv(path, sep="\t", header=None, names=["i", "gold", "pred", "l0", "l1", "l2", "l3"]).set_index("i")
    L = d[["l0", "l1", "l2", "l3"]].values; Pp = np.exp(L - L.max(1, keepdims=True)); Pp /= Pp.sum(1, keepdims=True)
    d["conf"] = Pp.max(1); d["ok"] = (d.gold == d.pred).astype(int); return d
HSS = (pd.read_csv(D2 / "hs_summary.csv", dtype={"model": str}).set_index("model") if (D2 / "hs_summary.csv").exists() else None)
if HSS is not None:
    HS = {m: hsload(D2 / f"hs_{m}.tsv") for m in HSS.index if (D2 / f"hs_{m}.tsv").exists()}
    tq = {m: HSS.seconds[m] / HSS.tasks[m] for m in HS}; rows = []
    LB = []; fig, ax = plt.subplots(figsize=(W1, H)); lsx = {("2B", "4B"): "--", ("2B", "9B"): ":", ("4B", "9B"): "-."}
    for (s, b_), ls in lsx.items():
        if s not in HS or b_ not in HS: continue
        pts = []
        for th in np.linspace(0.25, 0.95, 57):
            esc = HS[s].conf < th; acc = 100 * np.where(esc, HS[b_].ok, HS[s].ok).mean(); tt = tq[s] + esc.mean() * tq[b_]
            pts.append((tt, acc)); rows.append({"setup": f"{s}->{b_}", "threshold": th, "escalated_pct": 100 * esc.mean(), "acc_pct": acc, "s_per_q": tt})
        pts = np.array(pts); ax.plot(pts[:, 0], pts[:, 1], color=REF, ls=ls, lw=0.8)
    for m in HS:
        n_ = len(HS[m]); k_ = int(HS[m].ok.sum()); acc = 100 * k_ / n_; z = 1.959964; c_ = (k_ / n_ + z * z / (2 * n_)) / (1 + z * z / n_); h_ = z * math.sqrt(k_ / n_ * (1 - k_ / n_) / n_ + z * z / (4 * n_ * n_)) / (1 + z * z / n_); ci = [[acc - 100 * (c_ - h_)], [100 * (c_ + h_) - acc]]
        rows.append({"setup": m, "threshold": np.nan, "escalated_pct": np.nan, "acc_pct": acc, "s_per_q": tq[m]})
        ax.errorbar(tq[m], acc, yerr=ci, marker=MK[m], color=C[m], mec=dk(C[m]), ecolor=dk(C[m]), ms=6, ls="none", zorder=4)
        LB.append((f"Bonsai 2 {m}  {acc:.1f} %", (tq[m], acc)))
    pd.DataFrame(rows).round(3).to_csv(TAB / "cascade.csv", index=False)
    xm = 10 * math.ceil(max(tq.values()) / 10 + 0.3)
    ax.set_xlim(0, xm); ax.xaxis.set_major_locator(mt.MultipleLocator(5 if xm <= 40 else 10)); ax.set_ylim(35, 80); ax.yaxis.set_major_locator(mt.MultipleLocator(5))
    for s_, xy in LB: lab(ax, s_, xy, dx=9, dy=-14)
    ax.set_xlabel("Time per question (s)"); ax.set_ylabel("HellaSwag accuracy (%)"); ax.set_title("Answer accuracy versus time (HellaSwag)")
    below(fig, HA[:len(HS)] + [Line2D([], [], color=REF, ls=ls, lw=0.8, label=f"cascade {s} → {b_}") for (s, b_), ls in lsx.items() if s in HS and b_ in HS], ncol=3)
    save(fig, "fig7_hellaswag", f"HellaSwag accuracy (acc_norm) on the same fixed {len(HS[next(iter(HS))])} questions for every model, versus time per question (llama-perplexity, 2 threads on the A76 cores). "
         "27B: the first 100 of these questions (on the same 100, 2B/4B/9B/27B score 43/59/66/71 %). Markers: single models with 95 % Wilson intervals. Lines: cascades evaluated question by question from the logged scores: the small model answers, and a question "
         "goes to the larger model when the small model's top probability is below a threshold (swept 0.25–0.95). Data: research/tables/cascade.csv. " + SETUP + ".")

# ===================== COMPARISONS (separate section) =====================
s1 = pd.read_csv(ROOT / "data/bonsai1-reference/summary.csv").set_index("model")
c1d = sorted(S1.glob("ctxdepth-fa0-*"))[-1]
PAIR = [("1.7B", "2B"), ("4B", "4B"), ("8B", "9B")]
HS1 = pd.read_csv(S1 / "cascade-20261214/summary.csv").set_index("model")
fig, axs = plt.subplots(1, 4, figsize=(1.55 * W2, H), gridspec_kw={"wspace": 0.38})
for xi, (a, b) in enumerate(PAIR):
    c = C[b]
    v1, v2 = s1.best_tg128_tps[a], best_tg[b]
    d1 = load(c1d / f"ctx_{a}.csv"); g1 = d1[d1.test == "tg"].sort_values("n_depth"); r1 = 100 * g1.avg_ts.iloc[-1] / g1.avg_ts.iloc[0]; r2 = 100 * ret[b]
    q1 = bpb[(bpb.family == "Bonsai 1") & (bpb.model == a)].bpb.iloc[0] if bpb is not None else np.nan
    q2 = bpb[(bpb.family == "Bonsai 2") & (bpb.model == b)].bpb.iloc[0] if bpb is not None else np.nan
    h1 = float(HS1.acc_norm_final[a].rstrip("%")); h2 = float(HSS.acc_norm_final[b].rstrip("%")) if HSS is not None and b in HSS.index else np.nan
    for ax, (u, w), fmt in ((axs[0], (v1, v2), "{:.1f}"), (axs[1], (r1, r2), "{:.0f}%"), (axs[2], (q1, q2), "{:.2f}"), (axs[3], (h1, h2), "{:.0f}%")):
        ax.bar(xi - 0.19, u, 0.36, color="white", edgecolor=dk(c), lw=0.7); ax.bar(xi + 0.19, w, 0.36, color=c, edgecolor=dk(c), lw=0.7)
        for dx, v in ((-0.19, u), (0.19, w)): ax.text(xi + dx, v * 1.02, fmt.format(v), ha="center", va="bottom", fontsize=FS)
for ax, L, t, ylab, hi, st in ((axs[0], "a", "Best generation rate", r"$r_\mathrm{gen}$ (" + TPS + ")", 16, 2),
                               (axs[1], "b", "Speed kept at 4,096 tokens", "% of empty-chat rate", 100, 20),
                               (axs[2], "c", "Text prediction", "Bits per byte (lower = better)", 1.2, 0.2),
                               (axs[3], "d", "Answer accuracy", "HellaSwag accuracy (%)", 80, 10)):
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{a}\nvs {b}" for a, b in PAIR]); cat(ax); yax(ax, hi, st); ax.set_ylabel(ylab); ax.set_title(f"({L}) {t}", loc="left")
below(fig, [Patch(fc="white", ec="0.35", label="Bonsai 1 (open)"), Patch(fc="0.6", ec="0.35", label="Bonsai 2 (filled)")])
fig.suptitle("Comparison: what changed from Bonsai 1 to Bonsai 2", y=1.02)
save(fig, "figC1_bonsai1_vs_2", "Bonsai 1 versus Bonsai 2 at similar sizes, same board, engine and settings. (a) Best generation rate (PQ2_0, 2 threads); (b) generation "
     "rate kept after 4,096 tokens of conversation (flash attention off); (c) WikiText-2 bits per byte (tokenizer-independent); (d) HellaSwag accuracy on the same 300 questions (95 % Wilson interval about ±5.5 points; no pair differs significantly, McNemar p ≥ 0.33). Bonsai 2 is 14–20 % slower "
     "per token in a short chat and predicts Wikipedia text slightly worse, answers HellaSwag equally well, and keeps almost all of its speed in long conversations. " + SETUP + ".")
fig, axs = plt.subplots(1, 3, figsize=(W2, H), gridspec_kw={"wspace": 0.42})
for ax, key, t, ylab, hi, st, L in ((axs[0], "size", "File size", "File size $S$ (GB)", 1.4, 0.2, "a"),
                                    (axs[1], "tg", "Best generation rate", r"$r_\mathrm{gen}$ (" + TPS + ")", 14, 2, "b"),
                                    (axs[2], "ppl", "Quality (WikiText-2)", "Perplexity (lower = better)", 25, 5, "c")):
    for xi, m in enumerate(BP):
        if key == "size": vq, vp, eq, ep = size[m], size_p[m], 0, 0
        elif key == "tg": vq, vp, eq, ep = best_tg[m], BP[m][BP[m].test == "tg"].avg_ts.max(), 0, 0
        else:
            vq, eq = ppl.ppl[m], 1.96 * ppl.ppl_err[m]; k = f"ptq1_{m}"
            vp, ep = (ppl.ppl[k], 1.96 * ppl.ppl_err[k]) if k in ppl.index and pd.notna(ppl.ppl[k]) else (np.nan, 0)
        ax.bar(xi - 0.19, vq, 0.36, yerr=eq or None, color=C[m], edgecolor=dk(C[m]), lw=0.7, ecolor=INK)
        if np.isnan(vp): ax.text(xi + 0.19, hi * 0.05, "pending", ha="center", rotation=90, fontsize=FS, color=REF)
        else: ax.bar(xi + 0.19, vp, 0.36, yerr=ep or None, color="white", edgecolor=dk(C[m]), hatch="////", lw=0.7, ecolor=INK)
        for dx, v, e in ((-0.19, vq, eq), (0.19, vp, ep)):
            if not np.isnan(v): ax.text(xi + dx, v + e + hi * 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=FS, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    ax.set_xticks(range(len(BP))); ax.set_xticklabels([f"{m} model" for m in BP]); cat(ax); yax(ax, hi, st); ax.set_ylabel(ylab); ax.set_title(f"({L}) {t}", loc="left")
below(fig, [Patch(fc="0.75", ec="0.35", label="PQ2_0 (2-bit slots, 2.13 bit/weight)"), Patch(fc="white", ec="0.35", hatch="////", label="PTQ1_0 (dense trits, ~1.8 bit/weight)")])
fig.suptitle("Comparison: two packings of the same ternary weights", y=1.02)
save(fig, "figC2_packing", "Bonsai 2 2B and 4B in PQ2_0 versus PTQ1_0 (identical weights). (a) size; (b) best generation rate, each at its best thread count (PQ2_0: 2 threads, PTQ1_0: 6); "
     "(c) perplexity ± 95 % interval. PTQ1_0 is 17 % smaller with the same quality but 1.9× slower in generation (2.6–2.7× at equal thread count) and 3.4–3.6× slower in prompt processing: decoding dense trits is compute-bound on this CPU. " + SETUP + ".")

(FIG / "CAPTIONS.md").write_text("# Study 2 figure captions\n\n" + "\n".join(CAP))
