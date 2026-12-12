"""Row-level agreement between any two ground-truth runs on the SF1000 filter queries.

Each source is <dir>:<prefix>:<sf>, e.g. results/raw/query_results:gpt-5.4-nano:10000.
Rows outside the SF1000 population (seed-42 shuffle, head(1000) products; their reviews) are dropped,
so an SF10000 run can be compared on SF1000's rows.
Usage (from SemCEB dir): python pair_agreement.py <srcA> <srcB> [out.json]
"""
import json, statistics, collections, sys, duckdb, pandas as pd
DATA = "data/datasets/amazon-reviews"
def parse(s):
    d, p, sf = s.split(":"); return d, p, sf
A, B = parse(sys.argv[1]), parse(sys.argv[2])
with duckdb.connect() as con:
    rows = con.execute(f"SELECT file_row_number FROM read_parquet('{DATA}/products_filtered_with_embeddings.parquet', file_row_number=true) ORDER BY file_row_number").df()
    rows = rows.sample(frac=1.0, replace=False, random_state=42).reset_index(drop=True).head(1000)
    con.register("sel", rows)
    asins = set(con.execute(f"SELECT p.parent_asin FROM read_parquet('{DATA}/products_filtered_with_embeddings.parquet', file_row_number=true) p JOIN sel s ON p.file_row_number = s.file_row_number").df()["parent_asin"])
    con.register("a", pd.DataFrame({"asin": list(asins)}))
    n_reviews = con.execute(f"SELECT count(*) FROM read_parquet('{DATA}/reviews_filtered_with_embeddings.parquet') WHERE asin IN (SELECT asin FROM a)").fetchone()[0]
qs = {q["id"]: q for q in map(json.loads, open("benchmark_queries/queries.jsonl"))}
def load(src, i):
    d, p, sf = src
    df = pd.read_parquet(f"{d}/{p}_sf{sf}_q{i}.parquet")
    if "asin" in df.columns:
        return df[df["asin"].isin(asins)], n_reviews, "reviews"
    return df[df["parent_asin"].isin(asins)], len(asins), "products"
res = []
for i in range(62):
    try:
        a, n, table = load(A, i); b, _, _ = load(B, i)
    except FileNotFoundError:
        continue
    cols = sorted(set(a.columns) & set(b.columns))
    sa = set(map(tuple, a[cols].astype(str).values)); sb = set(map(tuple, b[cols].astype(str).values))
    tp = len(sa & sb); fp = len(sb - sa); fn = len(sa - sb); tn = n - tp - fp - fn
    po = (tp + tn) / n; pa, pb = len(sa) / n, len(sb) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    qe = max(max(len(sa), 1) / max(len(sb), 1), max(len(sb), 1) / max(len(sa), 1))
    res.append(dict(id=i, cat=qs[i]["category"], table=table, n=n, a=len(sa), b=len(sb), flips=fp + fn, kappa=kappa, qerr=qe))
k = [r["kappa"] for r in res]; qq = sorted(r["qerr"] for r in res)
print(f"{sys.argv[1]}  vs  {sys.argv[2]}: {len(res)} queries")
print(f"  kappa median {statistics.median(k):.3f} mean {statistics.mean(k):.3f} min {min(k):.3f}")
print(f"  flipped {sum(r['flips'] for r in res)} / {sum(r['n'] for r in res)} row judgements ({sum(r['flips'] for r in res)/sum(r['n'] for r in res):.2%})")
print(f"  cardinality |q| median {statistics.median(qq):.2f} p90 {qq[int(.9*(len(qq)-1))]:.2f} max {max(qq):.2f}")
g = collections.defaultdict(list)
for r in res:
    for c in r["cat"]: g[c].append(r)
print("  by category:", ", ".join(f"{c} {statistics.median(x['kappa'] for x in rs):.2f}" for c, rs in sorted(g.items())))
if len(sys.argv) > 3:
    json.dump(res, open(sys.argv[3], "w"), indent=1)
