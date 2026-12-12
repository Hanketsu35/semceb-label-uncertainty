"""E7: robust sampling estimators, simulated exactly on the existing row-level labels (no new LLM calls).
Every population row of the 62 SF1000 filter queries is labelled by 6 sources (GPT-B, GPT-C, 4B, 8B, Min3B, Gem4B),
so drawing a sample and reading its labels reproduces what a sampling estimator would have seen.
Estimators (cost = LLM calls as a fraction of the table):
  SRS-X@f       simple random sample of f*n rows labelled by source X                 cost f
  STR-X@f       same, stratified into 4 strata by query-row embedding similarity      cost f
  ENS3@f        SRS, the same rows labelled by 4B, 8B and Ministral, majority vote    cost 3f
  ENS3-STR@f    stratified version                                                    cost 3f
  RANGE3@f      interval [min, max] of the three local single-model estimates         cost 3f
  WILSON-X@f    95% Wilson interval of one model's sample proportion                  cost f
  UNION3@f      union of the three local models' Wilson intervals                     cost 3f
References: the source's own full-table count (pure sampling error), GPT-B, GPT-C, and the computed truth for the
8 verifiable queries (E3b, best reading).  Run from the SemCEB dir: python -I e7_robust.py <out.json>
"""
import json, re, sys, math, statistics, collections, duckdb, numpy as np, pandas as pd
rng = np.random.default_rng(0)
B = 300
DATA = "data/datasets/amazon-reviews"; R = "results/raw"
qs = {q["id"]: q for q in map(json.loads, open("benchmark_queries/queries.jsonl"))}
con = duckdb.connect()
rows = con.execute(f"SELECT file_row_number FROM read_parquet('{DATA}/products_filtered_with_embeddings.parquet', file_row_number=true) ORDER BY file_row_number").df()
rows = rows.sample(frac=1.0, replace=False, random_state=42).reset_index(drop=True).head(1000)
con.register("sel", rows)
emb_p = [c for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{DATA}/products_filtered_with_embeddings.parquet')").df()["column_name"] if c.endswith(("_qwen_qwen3_embedding_0_6b", "_google_siglip2_base_patch16_224"))]
P = con.execute(f"SELECT p.parent_asin, {', '.join('p.' + c for c in emb_p)} FROM read_parquet('{DATA}/products_filtered_with_embeddings.parquet', file_row_number=true) p JOIN sel s ON p.file_row_number = s.file_row_number").df()
con.register("a", pd.DataFrame({"asin": P["parent_asin"]}))
emb_r = [c for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{DATA}/reviews_filtered_with_embeddings.parquet')").df()["column_name"] if c.endswith(("_qwen_qwen3_embedding_0_6b", "_google_siglip2_base_patch16_224"))]
RV = con.execute(f"SELECT asin, parent_asin, timestamp_ms, user_id, {', '.join(emb_r)} FROM read_parquet('{DATA}/reviews_filtered_with_embeddings.parquet') WHERE asin IN (SELECT asin FROM a)").df()
print(f"population: {len(P)} products, {len(RV)} reviews", flush=True)
POP = {"products": P, "reviews": RV}
KEY = {"products": ["parent_asin"], "reviews": ["asin", "parent_asin", "timestamp_ms", "user_id"]}
index = {t: {k: i for i, k in enumerate(map(tuple, POP[t][KEY[t]].astype(str).values))} for t in POP}
SRC = {"GPT-B": f"{R}/query_results/gpt-5.4-nano_sf1000_q{{}}.parquet",
       "GPT-C": f"{R}/query_results/gpt-5.4-nano_sf10000_q{{}}.parquet",
       "4B": f"{R}/query_results/hosted_vllm__qwen3-vl-4b_sf1000_q{{}}.parquet",
       "8B": f"{R}/query_results_8b/hosted_vllm__qwen3-vl-8b_sf1000_q{{}}.parquet",
       "Min3B": f"{R}/query_results_ministral/hosted_vllm__ministral-3b_sf1000_q{{}}.parquet",
       "Gem4B": f"{R}/query_results_gemma/hosted_vllm__gemma3-4b_sf1000_q{{}}.parquet"}
LOCAL3 = ["4B", "8B", "Min3B"]
def labels(src, i, t):
    d = pd.read_parquet(SRC[src].format(i))
    v = np.zeros(len(POP[t]), bool)
    for k in map(tuple, d[KEY[t]].astype(str).values):
        j = index[t].get(k)
        if j is not None: v[j] = True
    return v
def unit(x): x = np.asarray(x, float); return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)
def similarity(q, t):
    """mean cosine between the query embedding and the embeddings of the columns the query names (same model)."""
    cols = [c.split(".")[-1] for c in set(re.findall(r"\{([^}]+)\}", q["filter"]))]
    sims = []
    for c in cols:
        for suf, qkey in (("_embeddings_qwen_qwen3_embedding_0_6b", "Qwen/Qwen3-Embedding-0.6B"),
                          ("_embeddings_google_siglip2_base_patch16_224", "google/siglip2-base-patch16-224")):
            col = c + suf
            if col in POP[t].columns and qkey in q["embeddings"]:
                E = np.stack(POP[t][col].map(lambda v: np.asarray(v, float) if v is not None else np.zeros(len(q["embeddings"][qkey]))).values)
                sims.append(unit(E) @ unit(q["embeddings"][qkey])); break
    return np.mean(sims, axis=0) if sims else None
def strata(sim, n, H=4):
    if sim is None: return [np.arange(n)]
    cuts = np.quantile(sim, np.linspace(0, 1, H + 1)[1:-1])
    lab = np.searchsorted(cuts, sim)
    return [np.where(lab == h)[0] for h in range(H) if (lab == h).any()]
def srs(n, m): return rng.choice(n, m, replace=False)
def strat(S, n, m):
    """proportional allocation; returns (indices, weights) so that sum(w * y) estimates the count."""
    idx, w = [], []
    for s in S:
        mh = max(1, round(m * len(s) / n))
        pick = rng.choice(s, min(mh, len(s)), replace=False)
        idx.append(pick); w.append(np.full(len(pick), len(s) / len(pick)))
    return np.concatenate(idx), np.concatenate(w)
def qerr(e, g): e, g = max(e, 1), max(g, 1); return max(e / g, g / e)
def wilson(k, m, z=1.96):
    p = k / m; d = 1 + z * z / m; c = p + z * z / (2 * m); h = z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m))
    return (c - h) / d, (c + h) / d
truth = collections.defaultdict(dict)
for r in json.load(open("/path/to/work/analysis/e3b_verifiable_all.json")):
    truth[r["q"]][r["reading"]] = r["truth"]

FR = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45, 0.60]
res = collections.defaultdict(list)    # (estimator, ref) -> per-query median q-error
cover = collections.defaultdict(list)  # (interval, ref) -> per-query coverage rate
width = collections.defaultdict(list)
for i in range(62):
    q = qs[i]; t = "reviews" if "reviews_filtered" in q["datasets"][0] else "products"; n = len(POP[t])
    L = {s: labels(s, i, t) for s in SRC}
    card = {s: int(v.sum()) for s, v in L.items()}
    maj3 = (L["4B"].astype(int) + L["8B"] + L["Min3B"]) >= 2
    S = strata(similarity(q, t), n)
    refs = {"own": None, "GPT-B": card["GPT-B"], "GPT-C": card["GPT-C"]}
    if i in truth:
        refs["truth"] = None  # best reading per draw
    for f in FR:
        m = max(1, round(f * n))
        acc = collections.defaultdict(list)
        cov = collections.defaultdict(list)
        for _ in range(B):
            a = srs(n, m); si, sw = strat(S, n, m)
            est = {}
            for s in ("GPT-B", "4B", "8B", "Min3B"):
                est[f"SRS-{s}"] = (float(L[s][a].mean() * n), s)
                est[f"STR-{s}"] = (float((L[s][si] * sw).sum()), s)
            if f <= 0.20:
                est["ENS3"] = (float(maj3[a].mean() * n), "maj3"); est["ENS3-STR"] = (float((maj3[si] * sw).sum()), "maj3")
                lo, hi = min(L[s][a].mean() * n for s in LOCAL3), max(L[s][a].mean() * n for s in LOCAL3)
                wl = wilson(int(L["4B"][a].sum()), m); wlo, whi = wl[0] * n, wl[1] * n
                ws = [wilson(int(L[s][a].sum()), m) for s in LOCAL3]
                ulo, uhi = min(w[0] for w in ws) * n, max(w[1] for w in ws) * n
                for ref in ("GPT-B", "GPT-C"):
                    cov[("UNION3", ref)].append(float(ulo <= card[ref] <= uhi))
                if i in truth:
                    cov[("UNION3", "truth")].append(float(any(ulo <= v <= uhi for v in truth[i].values())))
                cov[("UNION3", "_width")].append(qerr(uhi, ulo))
                for ref in ("GPT-B", "GPT-C"):
                    cov[("RANGE3", ref)].append(float(lo <= card[ref] <= hi))
                    cov[("WILSON-4B", ref)].append(float(wlo <= card[ref] <= whi))
                cov[("WILSON-4B", "own")].append(float(wlo <= card["4B"] <= whi))
                if i in truth:
                    cov[("RANGE3", "truth")].append(float(any(lo <= v <= hi for v in truth[i].values())))
                    cov[("WILSON-4B", "truth")].append(float(any(wlo <= v <= whi for v in truth[i].values())))
                cov[("RANGE3", "_width")].append(qerr(hi, lo)); cov[("WILSON-4B", "_width")].append(qerr(whi, wlo))
            for name, (e, s) in est.items():
                own = int(maj3.sum()) if s == "maj3" else card[s]
                acc[(name, "own")].append(qerr(e, own))
                acc[(name, "GPT-B")].append(qerr(e, card["GPT-B"])); acc[(name, "GPT-C")].append(qerr(e, card["GPT-C"]))
                if i in truth: acc[(name, "truth")].append(min(qerr(e, v) for v in truth[i].values()))
        for (name, ref), v in acc.items():
            res[(name, f, ref)].append(statistics.median(v))
        for (name, ref), v in cov.items():
            (width if ref == "_width" else cover)[(name, f, ref)].append(statistics.mean(v) if ref != "_width" else statistics.median(v))
    print(f"q{i} done", file=sys.stderr, flush=True)

def M(k): v = res.get(k); return statistics.median(v) if v else float("nan")
print("\n=== 1. Pure sampling error (vs the same source's full-table count): SRS vs embedding-stratified, median over queries")
print(f"{'source':6s} " + " ".join(f"{'f='+str(int(f*100))+'%':>14s}" for f in FR[:6]))
for s in ("GPT-B", "4B", "8B", "Min3B"):
    print(f"{s:6s} " + " ".join(f"{M(('SRS-'+s,f,'own')):6.3f}/{M(('STR-'+s,f,'own')):6.3f}" for f in FR[:6]) + "   (SRS/STR)")
print("\n=== 2. Equal LLM-call budget: one local model on a bigger sample vs 3 local models (majority) on a smaller one")
print("    q-error median over queries; reference = GPT-B / GPT-C / computed truth (8 verifiable queries)")
print(f"{'budget':>6s}  {'estimator':16s} {'vs GPT-B':>8s} {'vs GPT-C':>8s} {'vs truth':>8s}")
for budget in (0.15, 0.30, 0.45, 0.60):
    f3 = round(budget / 3, 2)
    for name, f in (("SRS-4B", budget), ("SRS-8B", budget), ("SRS-Min3B", budget), ("ENS3", f3), ("ENS3-STR", f3)):
        if (name, f, "GPT-B") not in res: continue
        print(f"{int(budget*100):5d}%  {name+'@'+str(int(round(f*100)))+'%':16s} {M((name,f,'GPT-B')):8.3f} {M((name,f,'GPT-C')):8.3f} {M((name,f,'truth')):8.3f}")
print("    (for comparison, GPT itself: SRS-GPT-B@15% vs GPT-C "
      f"{M(('SRS-GPT-B',0.15,'GPT-C')):.3f}, vs truth {M(('SRS-GPT-B',0.15,'truth')):.3f})")
print("\n=== 3. Interval estimates: how often does the interval contain another labeller's count / the computed truth?")
print(f"{'interval':10s} {'f':>4s} {'cover own':>9s} {'cover GPT-B':>11s} {'cover GPT-C':>11s} {'cover truth':>11s} {'width med':>9s}")
def C(k): v = cover.get(k); return statistics.mean(v) if v else float("nan")
for name in ("WILSON-4B", "RANGE3", "UNION3"):
    for f in (0.05, 0.10, 0.20):
        wv = width.get((name, f, "_width"))
        print(f"{name:10s} {int(f*100):3d}% {C((name,f,'own')):9.0%} {C((name,f,'GPT-B')):11.0%} {C((name,f,'GPT-C')):11.0%} {C((name,f,'truth')):11.0%} {statistics.median(wv):9.2f}")
out = dict(res={f"{k[0]}|{k[1]}|{k[2]}": v for k, v in res.items()},
           cover={f"{k[0]}|{k[1]}|{k[2]}": v for k, v in cover.items()},
           width={f"{k[0]}|{k[1]}|{k[2]}": v for k, v in width.items()})
json.dump(out, open(sys.argv[1], "w"))
