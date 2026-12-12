"""Paper figures + LaTeX tables from the analysis outputs (no LLM calls).
Run from the SemCEB dir: python -I make_figures.py <outdir>"""
import json, sys, os, re, statistics, collections, itertools, duckdb, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = sys.argv[1]; A = "/path/to/work/analysis"
# reference palette (fixed categorical order), text inks, recessive grid
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, GRID, NEUTRAL = "#1f1f1f", "#5c5c5c", "#e6e6e6", "#9e9e9e"
SEQ = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0d3f80"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300})
def save(fig, name):
    for ext in ("pdf", "png"): fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig); print("wrote", name)

# ---------- F1: label interval per query ----------
cons = json.load(open(f"{A}/consensus_sf1000.json"))["per_query"]
cons = sorted(cons, key=lambda r: max(r["maj5"], 1))
fig, ax = plt.subplots(figsize=(7.0, 2.8))
x = np.arange(len(cons))
for i, r in enumerate(cons):
    ax.plot([i, i], [max(r["lo5"], 1), max(r["hi5"], 1)], color=NEUTRAL, lw=2, solid_capstyle="round", zorder=1)
ax.scatter(x, [max(r["card"]["GPT-B"], 1) for r in cons], s=14, color=C[0], marker="o", label="GPT-5.4-nano (run B, SemCEB label)", zorder=3, edgecolors="white", linewidths=0.6)
ax.scatter(x, [max(r["card"]["4B"], 1) for r in cons], s=16, color=C[1], marker="D", label="Qwen3-VL-4B", zorder=3, edgecolors="white", linewidths=0.6)
ax.plot([], [], color=NEUTRAL, lw=2, label="range over 5 label sources")
ax.set_yscale("log"); ax.set_xticks([]); ax.set_xlabel("62 SF1000 filter queries, sorted by majority-vote cardinality")
ax.set_ylabel("cardinality (rows, log)"); ax.legend(loc="upper left", fontsize=8)
ax.set_title("Ground-truth cardinality per query across label sources", loc="left", fontsize=10, color=INK)
ax.text(1.0, -0.16, "Sources: GPT-B, GPT-C, Qwen3-VL-4B, Qwen3-VL-8B, Ministral-3-3B (Gemma excluded)", transform=ax.transAxes, ha="right", fontsize=7, color=INK2)
save(fig, "F1_label_interval")

# ---------- F2: pairwise kappa between label sources (median over queries) ----------
names = ["GPT-B", "GPT-C", "4B", "8B", "Min3B", "Gem4B"]
DATA = "data/datasets/amazon-reviews"; R = "results/raw"
SRC = {"GPT-B": f"{R}/query_results/gpt-5.4-nano_sf1000_q{{}}.parquet", "GPT-C": f"{R}/query_results/gpt-5.4-nano_sf10000_q{{}}.parquet",
       "4B": f"{R}/query_results/hosted_vllm__qwen3-vl-4b_sf1000_q{{}}.parquet", "8B": f"{R}/query_results_8b/hosted_vllm__qwen3-vl-8b_sf1000_q{{}}.parquet",
       "Min3B": f"{R}/query_results_ministral/hosted_vllm__ministral-3b_sf1000_q{{}}.parquet", "Gem4B": f"{R}/query_results_gemma/hosted_vllm__gemma3-4b_sf1000_q{{}}.parquet"}
con = duckdb.connect()
rows = con.execute(f"SELECT file_row_number FROM read_parquet('{DATA}/products_filtered_with_embeddings.parquet', file_row_number=true) ORDER BY file_row_number").df()
rows = rows.sample(frac=1.0, replace=False, random_state=42).reset_index(drop=True).head(1000); con.register("sel", rows)
asins = set(con.execute(f"SELECT p.parent_asin FROM read_parquet('{DATA}/products_filtered_with_embeddings.parquet', file_row_number=true) p JOIN sel s ON p.file_row_number = s.file_row_number").df()["parent_asin"])
qs = {q["id"]: q for q in map(json.loads, open("benchmark_queries/queries.jsonl"))}
def rs(s, i):
    d = pd.read_parquet(SRC[s].format(i))
    if s == "GPT-C": d = d[d["asin"].isin(asins)] if "asin" in d.columns else d[d["parent_asin"].isin(asins)]
    k = sorted(c for c in d.columns if c in ("asin", "parent_asin", "user_id", "timestamp_ms"))
    return set(map(tuple, d[k].astype(str).values))
def kap(a, b, n):
    tp = len(a & b); fp = len(b - a); fn = len(a - b); tn = n - tp - fp - fn
    po = (tp + tn) / n; pa, pb = len(a) / n, len(b) / n; pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
K = collections.defaultdict(list)
for i in range(62):
    n = 10335 if "reviews_filtered" in qs[i]["datasets"][0] else 1000
    S = {s: rs(s, i) for s in names}
    for a, b in itertools.combinations(names, 2): K[(a, b)].append(kap(S[a], S[b], n))
M = np.ones((6, 6))
for (a, b), v in K.items():
    M[names.index(a), names.index(b)] = M[names.index(b), names.index(a)] = statistics.median(v)
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("seqblue", SEQ)
fig, ax = plt.subplots(figsize=(3.6, 3.1))
im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1)
lab = ["GPT-B", "GPT-C", "Qwen-4B", "Qwen-8B", "Ministral-3B", "Gemma-4B"]
ax.set_xticks(range(6), lab, rotation=45, ha="right"); ax.set_yticks(range(6), lab); ax.grid(False)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xticks(np.arange(-.5, 6), minor=True); ax.set_yticks(np.arange(-.5, 6), minor=True)
ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="minor", length=0)
for i in range(6):
    for j in range(6):
        if i != j: ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if M[i, j] > 0.55 else INK)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label("median Cohen's kappa", fontsize=8); cb.outline.set_visible(False)
ax.set_title("Row-level agreement between label sources", loc="left", fontsize=10, color=INK)
save(fig, "F2_kappa_matrix")
json.dump({f"{a}|{b}": statistics.median(v) for (a, b), v in K.items()}, open(f"{A}/kappa_matrix_sf1000.json", "w"), indent=1)

# ---------- F3: interval coverage vs sample fraction (E7) ----------
e7 = json.load(open(f"{A}/e7_robust.json"))
def cov(name, f, ref):
    v = e7["cover"].get(f"{name}|{f}|{ref}"); return statistics.mean(v) if v else np.nan
F = [0.02, 0.05, 0.10, 0.15, 0.20]
fig, ax = plt.subplots(figsize=(4.4, 2.8))
for (ref, lab_, c, mk) in (("own", "its own full-table count", C[0], "o"), ("GPT-B", "GPT-B label", C[1], "D"), ("truth", "computed truth (8 queries)", C[2], "s")):
    ys = [100 * cov("WILSON-4B", f, ref) for f in F]
    ax.plot([100 * f for f in F], ys, color=c, lw=2, marker=mk, ms=6, markeredgecolor="white", markeredgewidth=0.8, label=lab_)
ax.axhline(95, color=INK2, lw=0.8, ls="--"); ax.text(12.5, 92.5, "nominal 95%", fontsize=7, color=INK2, va="center", ha="center")
ax.set_xticks([2, 5, 10, 15, 20])
ax.set_ylim(50, 100); ax.set_xlabel("sample size (% of table, labelled by Qwen3-VL-4B)"); ax.set_ylabel("coverage (%)")
ax.set_title("How often the 95% Wilson interval contains…", loc="left", fontsize=10, color=INK)
ax.legend(loc="lower left", fontsize=8)
save(fig, "F3_ci_coverage")

# ---------- F4: join symmetry violations ----------
jl = json.load(open(f"{A}/join_logic_s0.json"))
sym = sorted([r for r in jl if r["rel"] == "symmetric"], key=lambda r: r["violation_rate_of_positive"])
fig, ax = plt.subplots(figsize=(4.4, 2.8))
yy = np.arange(len(sym))
ax.barh(yy, [100 * r["violation_rate_of_positive"] for r in sym], color=C[0], height=0.62, edgecolor="white", linewidth=2)
ax.set_yticks(yy, [f"q{r['id']}" for r in sym]); ax.set_xlim(0, 100)
ax.set_xlabel("positive pairs labelled True in one direction only (%)"); ax.grid(axis="y", visible=False)
med = statistics.median(100 * r["violation_rate_of_positive"] for r in sym)
ax.axvline(med, color=INK2, lw=0.8, ls="--"); ax.text(med + 1, len(sym) - 0.5, f"median {med:.0f}%", fontsize=7, color=INK2)
ax.set_title("Symmetric self-join predicates, Qwen3-VL-4B, SF100", loc="left", fontsize=10, color=INK)
save(fig, "F4_join_symmetry")

# ---------- F5: hash-seed effect on multi-column joins ----------
js = [r for r in json.load(open(f"{A}/join_sf100.json")) if r["multi"]]
fig, ax = plt.subplots(figsize=(3.5, 2.9))
series = (("join_s0", "4B, LOTUS, seed 0", C[0], "o"), ("join_s1", "4B, LOTUS, seed 1", C[1], "D"), ("join_s2", "4B, LOTUS, seed 2", C[2], "s"),
          ("join_full", "4B, all columns shown", C[3], "^"), ("GPT", "GPT-5.4-nano (SemCEB)", C[4], "v"))
off = np.linspace(-0.24, 0.24, len(series))
for k, (key, lab_, c, mk) in enumerate(series):
    ax.scatter(np.arange(len(js)) + off[k], [max(r[key], 1) for r in js], color=c, marker=mk, s=26, label=lab_, edgecolors="white", linewidths=0.6, zorder=3)
ax.set_yscale("log"); ax.set_xticks(range(len(js)), [f"q{r['id']}" for r in js]); ax.grid(axis="x", visible=False)
ax.set_ylabel("join cardinality (log; 0 drawn as 1)", fontsize=8); ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.5, handletextpad=0.2, columnspacing=0.8)
ax.tick_params(axis="x", labelsize=7)
save(fig, "F5_join_seed")

# ---------- LaTeX tables ----------
T = []
T.append(r"""\begin{table}[t]\centering\small
\caption{Agreement of each label source with the 5-source majority (SF1000, 62 filter queries).}
\begin{tabular}{lrrr}\toprule
Source & median $\kappa$ & median $|q|$ & p90 $|q|$\\\midrule""")
for s, lab_ in zip(names, ["GPT-5.4-nano (B)", "GPT-5.4-nano (C)", "Qwen3-VL-4B", "Qwen3-VL-8B", "Ministral-3-3B", "Gemma-3-4B"]):
    k = statistics.median(r["kappa_vs_maj5"][s] for r in cons); q = sorted(r["q_vs_maj5"][s] for r in cons)
    T.append(f"{lab_} & {k:.2f} & {statistics.median(q):.2f} & {q[55]:.2f}\\\\")
T.append(r"\bottomrule\end{tabular}\end{table}")
est = json.load(open(f"{A}/consensus_sf1000.json"))["estimators"]
T.append(r"""
\begin{table}[t]\centering\small
\caption{Estimators against the GPT label, the 5-source majority, and the label interval.}
\begin{tabular}{lrrrr}\toprule
Estimator & $|q|$ vs GPT-B & $|q|$ vs majority & in interval & in noise band\\\midrule""")
for r in est:
    nm = r["estimator"].replace("Extrapolation Sampling", "Sampling").replace("%", r"\%").replace("Custom Algorithm Template", "Template")
    T.append(f"{nm} & {r['q_vs_gptb']:.2f} & {r['q_vs_maj5']:.2f} & {100*r['inside_interval']:.0f}\\% & {100*r['inside_noise_band']:.0f}\\%\\\\")
T.append(r"\bottomrule\end{tabular}\end{table}")
open(os.path.join(OUT, "tables.tex"), "w").write("\n".join(T) + "\n"); print("wrote tables.tex")
