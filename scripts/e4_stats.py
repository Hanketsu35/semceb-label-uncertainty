"""E4: statistics on estimator evaluation under different label sources (SF1000 filters).
 (1) bootstrap 95% CIs of median q-error per (estimator, label source), resampling queries
 (2) Kendall tau between estimator rankings under different label sources
 (3) noise floor vs sample size: for each query, the sampling rate at which uniform sampling's expected
     q-error falls below the disagreement between two label sources (binomial simulation)
Run from the SemCEB dir: python -I e4_stats.py <out.json>
"""
import json, re, sys, difflib, random, statistics, collections, itertools, math
import numpy as np
qs = {q["id"]: q for q in map(json.loads, open("benchmark_queries/queries.jsonl"))}
def norm(t): return re.sub(r"\{[^}]*\}", "{}", t)
texts = {i: norm(q.get("filter") or "") for i, q in qs.items()}
def cache(path):
    out = {}
    for k, v in json.load(open(path)).items():
        body = norm(re.search(r"\| query='(.*)'$", k, re.S).group(1))
        out[max(texts, key=lambda j: difflib.SequenceMatcher(None, texts[j], body).ratio())] = v["cardinality"]
    return out
GT = {"GPT": cache("benchmark_queries/ground_truth_cache_gpt-5.4-nano_sf1000.json"),
      "4B": cache("benchmark_queries/ground_truth_cache_hosted_vllm__qwen3-vl-4b_sf1000.json"),
      "8B": cache("benchmark_queries/ground_truth_cache_hosted_vllm__qwen3-vl-8b_sf1000_8b.json"),
      "Min3B": cache("benchmark_queries/ground_truth_cache_hosted_vllm__ministral-3b_sf1000_ministral.json"),
      "Gem4B": cache("benchmark_queries/ground_truth_cache_hosted_vllm__gemma3-4b_sf1000_gemma.json"),
      "4B-run2": cache("benchmark_queries/ground_truth_cache_hosted_vllm__qwen3-vl-4b_sf1000_run2.json")}
N = {i: (1000 if "products" in q["datasets"][0] else 10335) for i, q in qs.items() if "Base-Table" in q["type"]}
qe = lambda e, g: max(max(e, 1) / max(g, 1), max(g, 1) / max(e, 1))
EST = collections.defaultdict(dict)
for r in json.load(open("/path/to/work/analysis/cross_score_sf1000.json")):
    EST[f'{r["alg"].replace("Extrapolation Sampling","Sampling")} ({r["src"]})'][r["id"]] = r["est"]
rng = np.random.default_rng(541)
out = {"ci": [], "kendall": [], "floor": []}
print("(1) median q-error with bootstrap 95% CI (2000 resamples of queries)")
labels = ["GPT", "4B", "8B"]
med = {}
for name, est in sorted(EST.items()):
    ids = sorted(i for i in est if all(i in GT[l] for l in labels))
    cells = []
    for l in labels:
        v = np.array([qe(est[i], GT[l][i]) for i in ids])
        bs = np.median(v[rng.integers(0, len(v), (2000, len(v)))], axis=1)
        lo, hi = np.percentile(bs, [2.5, 97.5]); m = float(np.median(v)); med[(name, l)] = m
        cells.append(f"{m:5.2f} [{lo:4.2f},{hi:5.2f}]")
        out["ci"].append(dict(estimator=name, labels=l, n=len(ids), median=m, lo=float(lo), hi=float(hi)))
    print(f"  {name:36s} n={len(ids):2d}  " + "  ".join(f"{l}: {c}" for l, c in zip(labels, cells)))

print("\n(2) Kendall tau between estimator rankings (by median q-error)")
names = sorted(EST)
def tau(x, y):
    c = d = 0
    for a, b in itertools.combinations(names, 2):
        s = (med[(a, x)] - med[(b, x)]) * (med[(a, y)] - med[(b, y)])
        c += s > 0; d += s < 0
    return (c - d) / (c + d)
for x, y in itertools.combinations(labels, 2):
    t = tau(x, y); out["kendall"].append(dict(a=x, b=y, tau=t)); print(f"  {x} vs {y}: tau = {t:.2f}")
samp = [n for n in names if n.startswith("Sampling")]
def tau_s(x, y):
    c = d = 0
    for a, b in itertools.combinations(samp, 2):
        s = (med[(a, x)] - med[(b, x)]) * (med[(a, y)] - med[(b, y)]); c += s > 0; d += s < 0
    return (c - d) / (c + d)
for x, y in itertools.combinations(labels, 2):
    print(f"  sampling estimators only, {x} vs {y}: tau = {tau_s(x, y):.2f}")

print("\n(3) noise floor vs sampling rate (binomial simulation, 400 draws per query and rate)")
rates = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0]
def samp_q(sel, n, f):
    m = max(1, round(f * n)); k = rng.binomial(m, sel, 400); est = k / f
    return float(np.median([qe(e, sel * n) for e in est]))
for ref, other, tag in [("GPT", "4B", "cross-model GPT vs 4B"), ("GPT", "8B", "cross-model GPT vs 8B"), ("4B", "4B-run2", "same model 4B vs 4B rerun")]:
    ids = sorted(i for i in GT[ref] if i in GT[other])
    floor = {i: qe(GT[other][i], GT[ref][i]) for i in ids}
    need = []
    for i in ids:
        n = N[i]; sel = GT[ref][i] / n
        fstar = next((f for f in rates if samp_q(sel, n, f) <= max(floor[i], 1.0001)), 1.0)
        need.append(fstar)
    cnt = collections.Counter(need)
    print(f"  {tag}: median floor {statistics.median(floor.values()):.2f}; sampling rate at which sampling error <= floor:")
    print("     " + ", ".join(f"{int(f*100)}%: {cnt.get(f,0)}" for f in rates) + f"  (of {len(ids)} queries)")
    out["floor"].append(dict(comparison=tag, median_floor=statistics.median(floor.values()), rate_counts={str(f): cnt.get(f, 0) for f in rates}))
# empirical: GPT sampling at increasing rates vs GPT GT, against the floors
print("\n  empirical median q-error of GPT sampling vs GPT labels:", ", ".join(f"{k.split()[1]} {med[(k,'GPT')]:.2f}" for k in samp if k.endswith("(gpt)")))
json.dump(out, open(sys.argv[1], "w"), indent=1)
