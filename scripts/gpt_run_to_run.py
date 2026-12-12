"""GPT label stability: SemCEB ships two separate gpt-5.4-nano runs that cover the same SF1000 rows
(the SF1000 row-level parquet, and the SF10000 parquet restricted to SF1000's rows; sampling is nested:
seed-42 shuffle, then head(sf)). Compare them row by row."""
import json, statistics, collections, duckdb, pandas as pd, sys
DATA = "data/datasets/amazon-reviews"
out = sys.argv[1]
with duckdb.connect() as con:
    rows = con.execute(f"SELECT file_row_number FROM read_parquet('{DATA}/products_filtered_with_embeddings.parquet', file_row_number=true) ORDER BY file_row_number").df()
    rows = rows.sample(frac=1.0, replace=False, random_state=42).reset_index(drop=True).head(1000)
    con.register("sel", rows)
    asins = set(con.execute(f"SELECT p.parent_asin FROM read_parquet('{DATA}/products_filtered_with_embeddings.parquet', file_row_number=true) p JOIN sel s ON p.file_row_number = s.file_row_number").df()["parent_asin"])
    con.register("a", pd.DataFrame({"asin": list(asins)}))
    n_reviews = con.execute(f"SELECT count(*) FROM read_parquet('{DATA}/reviews_filtered_with_embeddings.parquet') WHERE asin IN (SELECT asin FROM a)").fetchone()[0]
print(f"SF1000 population: {len(asins)} products, {n_reviews} reviews")
qs = {q["id"]: q for q in map(json.loads, open("benchmark_queries/queries.jsonl"))}
res = []
for i in range(62):
    a = pd.read_parquet(f"results/raw/query_results/gpt-5.4-nano_sf1000_q{i}.parquet")
    b = pd.read_parquet(f"results/raw/query_results/gpt-5.4-nano_sf10000_q{i}.parquet")
    if "asin" in b.columns:
        b = b[b["asin"].isin(asins)]; n = n_reviews; table = "reviews"
    else:
        b = b[b["parent_asin"].isin(asins)]; n = len(asins); table = "products"
    cols = list(a.columns)
    sa = set(map(tuple, a[cols].astype(str).values)); sb = set(map(tuple, b[cols].astype(str).values))
    tp = len(sa & sb); fp = len(sb - sa); fn = len(sa - sb); tn = n - tp - fp - fn
    po = (tp + tn) / n; pa, pb = len(sa) / n, len(sb) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    qe = max(max(len(sa), 1) / max(len(sb), 1), max(len(sb), 1) / max(len(sa), 1))
    res.append(dict(id=i, type=qs[i]["type"], cat=qs[i]["category"], table=table, n=n, run1=len(sa), run2=len(sb), flips=fp + fn, kappa=kappa, qerr=qe))
k = [r["kappa"] for r in res]
print(f"62 filter queries: kappa median {statistics.median(k):.3f} mean {statistics.mean(k):.3f} min {min(k):.3f}")
print(f"labels flipped: {sum(r['flips'] for r in res)} of {sum(r['n'] for r in res)} row-judgements ({sum(r['flips'] for r in res)/sum(r['n'] for r in res):.2%})")
qq = [r["qerr"] for r in res]
print(f"cardinality |q-error| between the two GPT runs: median {statistics.median(qq):.2f} max {max(qq):.2f}")
g = collections.defaultdict(list)
for r in res:
    for c in r["cat"]: g[c].append(r)
    g["TABLE " + r["table"]].append(r)
for c, rs in sorted(g.items()):
    print(f"  {c:16s} n={len(rs):2d} kappa med {statistics.median(x['kappa'] for x in rs):.3f}  |q| med {statistics.median(x['qerr'] for x in rs):.2f}")
print("least stable:", [(r["id"], r["cat"], r["run1"], r["run2"], round(r["kappa"], 2)) for r in sorted(res, key=lambda r: r["kappa"])[:6]])
json.dump(res, open(out, "w"), indent=1)
