"""E6: does the label source change filter-ordering decisions?  No new LLM calls.
Virtual conjunctions "P1 AND P2" over every pair of SemCEB filter queries on the same table (SF1000).
Executing P1 first costs n + |P1| LLM calls (P2 runs only on rows that passed P1), so the optimal order
runs the smaller result first. Exact under the real row labels: no independence assumption needed.
Each estimator picks the order by its estimated cardinality; regret is measured under each label source.
Run from the SemCEB dir: python -I e6_ordering.py <out.json>
"""
import json, re, sys, difflib, itertools, statistics, collections
qs = {q["id"]: q for q in map(json.loads, open("benchmark_queries/queries.jsonl"))}
def norm(t): return re.sub(r"\{[^}]*\}", "{}", t)
texts = {i: norm(q.get("filter") or "") for i, q in qs.items()}
def cache(path):
    out = {}
    for k, v in json.load(open(path)).items():
        body = norm(re.search(r"\| query='(.*)'$", k, re.S).group(1))
        i = max(texts, key=lambda j: difflib.SequenceMatcher(None, texts[j], body).ratio())
        out[i] = v["cardinality"]
    return out
GT = {"GPT": cache("benchmark_queries/ground_truth_cache_gpt-5.4-nano_sf1000.json"),
      "4B": cache("benchmark_queries/ground_truth_cache_hosted_vllm__qwen3-vl-4b_sf1000.json"),
      "8B": cache("benchmark_queries/ground_truth_cache_hosted_vllm__qwen3-vl-8b_sf1000_8b.json"),
      "Min3B": cache("benchmark_queries/ground_truth_cache_hosted_vllm__ministral-3b_sf1000_ministral.json"),
      "Gem4B": cache("benchmark_queries/ground_truth_cache_hosted_vllm__gemma3-4b_sf1000_gemma.json")}
N = {"products": 1000, "reviews": 10335}
table = {i: ("products" if "products" in q["datasets"][0] else "reviews") for i, q in qs.items() if "Base-Table" in q["type"]}
EST = collections.defaultdict(dict)
for r in json.load(open("/path/to/work/analysis/cross_score_sf1000.json")):
    EST[f'{r["alg"]} ({r["src"]})'][r["id"]] = r["est"]
for i, t in table.items():
    EST["Fixed selectivity 0.2 (PLOP-style)"][i] = 0.2 * N[t]   # ties -> no information
EST = {k: v for k, v in EST.items() if len(v) >= 30}
pairs = [(a, b) for t in N for a, b in itertools.combinations(sorted(i for i in table if table[i] == t and all(i in g for g in GT.values())), 2)]
print(f"{len(pairs)} same-table pairs ({sum(table[a]=='products' for a,_ in pairs)} products, {sum(table[a]=='reviews' for a,_ in pairs)} reviews)")

def cost(first, other, g, n): return n + g[first]
def regret(est, g, a, b):
    n = N[table[a]]; opt = n + min(g[a], g[b])
    if est[a] == est[b]:  # tie: expected cost of a random order
        c = (cost(a, b, g, n) + cost(b, a, g, n)) / 2
    else:
        c = cost(a, b, g, n) if est[a] < est[b] else cost(b, a, g, n)
    return c / opt - 1, c - opt

# 1. do the label sources agree on the optimal order?
print("\nOptimal order disagreement between label sources (pairs where both orders differ by >5% cost):")
for x, y in itertools.combinations(GT, 2):
    gx, gy = GT[x], GT[y]; dis = tot = 0
    for a, b in pairs:
        n = N[table[a]]
        if abs(gx[a] - gx[b]) / (n + min(gx[a], gx[b])) < 0.05 and abs(gy[a] - gy[b]) / (n + min(gy[a], gy[b])) < 0.05: continue
        tot += 1; dis += (gx[a] < gx[b]) != (gy[a] < gy[b]) and gx[a] != gx[b] and gy[a] != gy[b]
    print(f"  {x} vs {y}: {dis}/{tot} pairs ({dis/tot:.1%}) flip the optimal order")

# 2. estimator regret under each label source
rows = []
print(f"\n{'estimator':44s} " + " ".join(f"{'regret% '+k:>13s}" for k in GT) + "   wrong-order% (GPT/4B/8B)")
for name, est in sorted(EST.items()):
    P = [(a, b) for a, b in pairs if a in est and b in est]
    line = f"{name:44s} "; wr = []
    for k, g in GT.items():
        rel = [regret(est, g, a, b)[0] for a, b in P]
        wrong = sum(1 for a, b in P if g[a] != g[b] and est[a] != est[b] and (est[a] < est[b]) != (g[a] < g[b]))
        line += f"{100*statistics.mean(rel):13.2f}"; wr.append(100 * wrong / len(P))
        rows.append(dict(estimator=name, labels=k, pairs=len(P), mean_regret=statistics.mean(rel), wrong_order=wrong / len(P)))
    print(line + "   " + "/".join(f"{w:.1f}" for w in wr) + f"   (n={len(P)})")
json.dump(rows, open(sys.argv[1], "w"), indent=1)
