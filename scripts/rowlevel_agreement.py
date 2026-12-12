"""Row-level agreement between two ground-truth models on SemCEB filter queries.

Usage: python rowlevel_agreement.py <sf> <model_a_prefix> <model_b_prefix> <out.json>
Reads results/raw/query_results/<prefix>_sf<sf>_q<id>.parquet (the rows each model judged True) and
the ground-truth caches for N (= cardinality / selectivity). Reports Cohen's kappa, and B-vs-A precision/recall.
"""
import json, re, sys, collections, statistics
import pandas as pd
sf, A, B, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
qs = {q["id"]: q for q in map(json.loads, open("benchmark_queries/queries.jsonl"))}

rows = []
for qid, q in sorted(qs.items()):
    if "Base-Table" not in q["type"]:
        continue
    try:
        a = pd.read_parquet(f"results/raw/query_results/{A}_sf{sf}_q{qid}.parquet")
        b = pd.read_parquet(f"results/raw/query_results/{B}_sf{sf}_q{qid}.parquet")
    except FileNotFoundError:
        continue
    cols = sorted(set(a.columns) & set(b.columns))
    sa = set(map(tuple, a[cols].astype(str).values)); sb = set(map(tuple, b[cols].astype(str).values))
    table = "reviews" if "reviews_filtered" in q["datasets"][0] else "products"
    rows.append(dict(id=qid, type=q["type"], cat=q["category"], table=table, a=len(sa), b=len(sb), both=len(sa & sb)))

# N per query from model B's cache (cardinality / selectivity), matched to query ids by text similarity
import difflib
def norm(t):
    return re.sub(r"\{[^}]*\}", "{}", t)
texts = {qid: norm(q.get("filter") or q.get("join") or "") for qid, q in qs.items()}
N = {}
for prefix in (B, A):
    for k, v in json.load(open(f"benchmark_queries/ground_truth_cache_{prefix}_sf{sf}.json")).items():
        if v["selectivity"] <= 0:
            continue
        body = norm(re.search(r"\| query='(.*)'$", k, re.S).group(1))
        qid = max(texts, key=lambda i: difflib.SequenceMatcher(None, texts[i], body).ratio())
        N.setdefault(qid, round(v["cardinality"] / v["selectivity"]))
def kappa(r, n):
    tp, fp, fn = r["both"], r["b"] - r["both"], r["a"] - r["both"]
    tn = n - tp - fp - fn
    po = (tp + tn) / n
    pe = ((r["a"] / n) * (r["b"] / n)) + ((1 - r["a"] / n) * (1 - r["b"] / n))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0, tn
for r in rows:
    n = N.get(r["id"]) or (1000 if r["table"] == "products" else None)
    r["n"] = n
    r["kappa"], r["tn"] = kappa(r, n)
    r["prec_b_vs_a"] = r["both"] / r["b"] if r["b"] else None   # of B's positives, share A agrees with
    r["rec_b_vs_a"] = r["both"] / r["a"] if r["a"] else None
    r["sel_a"], r["sel_b"] = r["a"] / n, r["b"] / n

def summ(rs):
    k = [r["kappa"] for r in rs]
    return f"n={len(rs):3d} kappa med {statistics.median(k):.2f} mean {statistics.mean(k):.2f} | sel A {statistics.mean(r['sel_a'] for r in rs):.3f} B {statistics.mean(r['sel_b'] for r in rs):.3f}"
print(f"A={A}  B={B}  SF={sf}  queries={len(rows)}")
print(f"{'ALL':34s}", summ(rows))
groups = collections.defaultdict(list)
for r in rows:
    groups["TYPE " + r["type"]].append(r); groups["TABLE " + r["table"]].append(r)
    for c in r["cat"]: groups[c].append(r)
for g in sorted(groups):
    print(f"{g:34s}", summ(groups[g]))
print("lowest kappa:", [(r["id"], r["cat"], r["a"], r["b"], r["both"], round(r["kappa"], 2)) for r in sorted(rows, key=lambda r: r["kappa"])[:8]])
json.dump(rows, open(out, "w"), indent=1)
