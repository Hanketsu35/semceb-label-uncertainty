"""Consensus / interval ground truth over all label sources (SF1000, 62 filter queries). No LLM calls.
Sources: GPT-B (SF1000 parquet), GPT-C (SF10000 parquet restricted to SF1000 rows), Qwen3-VL-4B, Qwen3-VL-8B,
Ministral-3-3B, Gemma-3-4B.  Per row: number of sources that say True.  Per query:
  majority cardinality (>= 4 of 6, and >= 3 of 5 without Gemma), label interval [min, max] over sources,
  each source's kappa / q-error vs the majority, estimators re-scored against consensus and interval.
Run from the SemCEB dir: python -I consensus.py <out.json>
"""
import json, sys, statistics, collections, duckdb, pandas as pd
DATA = "data/datasets/amazon-reviews"; R = "results/raw"
qs = {q["id"]: q for q in map(json.loads, open("benchmark_queries/queries.jsonl"))}
with duckdb.connect() as con:
    rows = con.execute(f"SELECT file_row_number FROM read_parquet('{DATA}/products_filtered_with_embeddings.parquet', file_row_number=true) ORDER BY file_row_number").df()
    rows = rows.sample(frac=1.0, replace=False, random_state=42).reset_index(drop=True).head(1000)
    con.register("sel", rows)
    asins = set(con.execute(f"SELECT p.parent_asin FROM read_parquet('{DATA}/products_filtered_with_embeddings.parquet', file_row_number=true) p JOIN sel s ON p.file_row_number = s.file_row_number").df()["parent_asin"])
N = {"products": 1000, "reviews": 10335}
SRC = {"GPT-B": f"{R}/query_results/gpt-5.4-nano_sf1000_q{{}}.parquet",
       "GPT-C": f"{R}/query_results/gpt-5.4-nano_sf10000_q{{}}.parquet",
       "4B": f"{R}/query_results/hosted_vllm__qwen3-vl-4b_sf1000_q{{}}.parquet",
       "8B": f"{R}/query_results_8b/hosted_vllm__qwen3-vl-8b_sf1000_q{{}}.parquet",
       "Min3B": f"{R}/query_results_ministral/hosted_vllm__ministral-3b_sf1000_q{{}}.parquet",
       "Gem4B": f"{R}/query_results_gemma/hosted_vllm__gemma3-4b_sf1000_q{{}}.parquet"}
KEYC = None
def rowset(src, i):
    d = pd.read_parquet(SRC[src].format(i))
    if src == "GPT-C":
        d = d[d["asin"].isin(asins)] if "asin" in d.columns else d[d["parent_asin"].isin(asins)]
    keys = sorted(c for c in d.columns if c in ("asin", "parent_asin", "user_id", "timestamp_ms"))
    return set(map(tuple, d[keys].astype(str).values))
def kappa(a, b, n):
    tp = len(a & b); fp = len(b - a); fn = len(a - b); tn = n - tp - fp - fn
    po = (tp + tn) / n; pa, pb = len(a) / n, len(b) / n; pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
def qerr(e, g): e, g = max(e, 1), max(g, 1); return max(e / g, g / e)

per = []
for i in range(62):
    q = qs[i]; t = "reviews" if "reviews_filtered" in q["datasets"][0] else "products"; n = N[t]
    S = {s: rowset(s, i) for s in SRC}
    votes = collections.Counter(r for s in S.values() for r in s)
    nog = collections.Counter(r for k, s in S.items() if k != "Gem4B" for r in s)
    maj6 = {r for r, v in votes.items() if v >= 4}
    maj5 = {r for r, v in nog.items() if v >= 3}
    card = {s: len(v) for s, v in S.items()}
    c5 = [card[s] for s in SRC if s != "Gem4B"]
    per.append(dict(id=i, type=q["type"], cat=q["category"], table=t, n=n, card=card,
                    maj6=len(maj6), maj5=len(maj5), lo5=min(c5), hi5=max(c5), lo6=min(card.values()), hi6=max(card.values()),
                    unanimous_rows=sum(1 for v in votes.values() if v == 6) + 0,  # rows all 6 call True
                    contested5=sum(1 for v in nog.values() if 1 <= v <= 4),
                    kappa_vs_maj5={s: kappa(maj5, S[s], n) for s in SRC},
                    q_vs_maj5={s: qerr(card[s], len(maj5)) for s in SRC}))

def med(x): return statistics.median(x)
print("=== Label interval width (max/min cardinality over sources), 62 filter queries")
for tag, lo, hi in (("5 sources (no Gemma)", "lo5", "hi5"), ("6 sources", "lo6", "hi6")):
    w = [qerr(r[hi], r[lo]) for r in per]
    print(f"  {tag:22s}: width median {med(w):.2f}x  p75 {sorted(w)[46]:.2f}x  max {max(w):.1f}x;  >1.5x in {sum(x>1.5 for x in w)}/62, >2x in {sum(x>2 for x in w)}/62")
ct = [r["contested5"] / r["n"] for r in per]
print(f"  rows not unanimous among the 5 non-Gemma sources: mean {statistics.mean(ct):.1%} of rows per query")

print("\n=== Each source vs the 5-source majority (>=3 of 5, Gemma excluded from the vote)")
print(f"  {'source':6s} {'kappa med':>9s} {'|q| med':>8s} {'|q| p90':>8s}")
for s in SRC:
    k = [r["kappa_vs_maj5"][s] for r in per]; qq = sorted(r["q_vs_maj5"][s] for r in per)
    print(f"  {s:6s} {med(k):9.3f} {med(qq):8.2f} {qq[55]:8.2f}")

# estimators vs consensus and the interval
EST = collections.defaultdict(dict)
for r in json.load(open("/path/to/work/analysis/cross_score_sf1000.json")):
    EST[f'{r["alg"]} ({r["src"]})'][r["id"]] = r["est"]
P = {r["id"]: r for r in per}
print("\n=== Estimators: q-error vs 5-source majority, and share of queries whose estimate lies INSIDE the label interval")
print(f"  {'estimator':38s} {'n':>3s} {'q vs GPT-B':>10s} {'q vs maj5':>9s} {'in [lo5,hi5]':>12s} {'in noise band*':>14s}")
est_rows = []
for name, e in sorted(EST.items()):
    ids = [i for i in e if i in P]
    if len(ids) < 30: continue
    qg = med([qerr(e[i], P[i]["card"]["GPT-B"]) for i in ids]); qm = med([qerr(e[i], P[i]["maj5"]) for i in ids])
    inside = sum(P[i]["lo5"] <= e[i] <= P[i]["hi5"] for i in ids) / len(ids)
    # noise band: the estimate is no further from the majority than the worst non-Gemma source is
    band = sum(qerr(e[i], P[i]["maj5"]) <= max(P[i]["q_vs_maj5"][s] for s in SRC if s != "Gem4B") for i in ids) / len(ids)
    print(f"  {name:38s} {len(ids):3d} {qg:10.2f} {qm:9.2f} {inside:12.0%} {band:14.0%}")
    est_rows.append(dict(estimator=name, n=len(ids), q_vs_gptb=qg, q_vs_maj5=qm, inside_interval=inside, inside_noise_band=band))
print("  * estimate no further from the majority than the furthest non-Gemma label source")

# verifiable queries (E3b): is the consensus closer to the computed truth than single sources?
ver = collections.defaultdict(dict)
for r in json.load(open("/path/to/work/analysis/e3b_verifiable_all.json")):
    ver[(r["q"], r["reading"], r["truth"])][r["source"]] = r["n"]
print("\n=== Verifiable queries (E3b): q-error vs computed truth, best reading per query")
best = collections.defaultdict(lambda: collections.defaultdict(lambda: 1e9))
for (qid, reading, truth), d in ver.items():
    if qid not in P: continue
    vals = dict(P[qid]["card"]); vals["Maj5"] = P[qid]["maj5"]; vals["Maj6"] = P[qid]["maj6"]
    for s, v in vals.items():
        best[qid][s] = min(best[qid][s], qerr(v, truth))
srcs = list(SRC) + ["Maj5", "Maj6"]
print("  " + " ".join(f"{s:>6s}" for s in ["q"] + srcs))
for qid in sorted(best):
    print("  " + f"{qid:>6d} " + " ".join(f"{best[qid][s]:6.2f}" for s in srcs))
print("  med   " + " ".join(f"{med([best[q][s] for q in best]):6.2f}" for s in srcs))
json.dump(dict(per_query=per, estimators=est_rows, verifiable={str(q): dict(v) for q, v in best.items()}), open(sys.argv[1], "w"), indent=1)
