"""SF100 review x review joins (q91, q93), Qwen3-VL-4B vs GPT counts, and an LLM-free answer for q93.
q93 asks for (r1, r2) where r2 is another review by the same user that has helpful votes.
Run from the SemCEB dir: python join_rr_analyze.py"""
import json, pandas as pd
from semceb.data.loader import DataLoader
data = DataLoader().load(["amazon-reviews/reviews_filtered_with_embeddings AS r"], scale_factor=100)
rv = next(v for v in data.values() if "review_text" in v.columns)
rv = rv[["asin", "user_id", "parent_asin", "timestamp_ms", "helpful_vote"]].reset_index(drop=True)
print("reviews at SF100:", len(rv), "| users:", rv.user_id.nunique(), "| users with >1 review:", int((rv.user_id.value_counts() > 1).sum()))
key = ["asin", "user_id", "parent_asin", "timestamp_ms"]
pairs = rv.merge(rv, on="user_id", suffixes=("_1", "_2"))
other = pairs[[any(pairs[f"{k}_1"].iloc[i] != pairs[f"{k}_2"].iloc[i] for k in ("asin", "timestamp_ms")) for i in range(len(pairs))]]
truth_other = other[other.helpful_vote_2 > 0]
truth_incl_self = pairs[pairs.helpful_vote_2 > 0]
print(f"q93 truth: same user, r2 is a different review with helpful votes = {len(truth_other)} pairs; "
      f"if r2 may be the same review = {len(truth_incl_self)}")
def tup(df, a, b): return set(zip(*(df[c].astype(str) for c in a)), ) if b is None else None
truth = set(zip(truth_other.asin_1.astype(str), truth_other.user_id.astype(str), truth_other.timestamp_ms_1.astype(str),
                truth_other.asin_2.astype(str), truth_other.timestamp_ms_2.astype(str)))
gpt = {}
for k, v in json.load(open("benchmark_queries/ground_truth_cache_gpt-5.4-nano_sf100.json")).items():
    if "Review text 1" in k: gpt[91] = v["cardinality"]
    if "helpful votes on their other" in k: gpt[93] = v["cardinality"]
out = {}
for mode in ("s0", "full"):
    for q in (91, 93):
        try: d = pd.read_parquet(f"results/raw/query_results_joinrr_{mode}/hosted_vllm__qwen3-vl-4b_sf100_q{q}.parquet")
        except FileNotFoundError: continue
        row = {"n": len(d), "gpt": gpt.get(q)}
        same_user = int((d["r1.user_id"] == d["r2.user_id"]).sum())
        selfpair = int(((d["r1.asin"] == d["r2.asin"]) & (d["r1.timestamp_ms"] == d["r2.timestamp_ms"]) & (d["r1.user_id"] == d["r2.user_id"])).sum())
        row.update(same_user=same_user, self_pairs=selfpair)
        if q == 93:
            got = set(zip(d["r1.asin"].astype(str), d["r1.user_id"].astype(str), d["r1.timestamp_ms"].astype(str), d["r2.asin"].astype(str), d["r2.timestamp_ms"].astype(str)))
            tp = len(got & truth); row.update(tp=tp, precision=tp / max(len(got), 1), recall=tp / max(len(truth), 1))
        if q == 91:  # symmetric relation: R(a,b) should equal R(b,a)
            s = set(zip(d["r1.asin"].astype(str) + d["r1.user_id"] + d["r1.timestamp_ms"].astype(str), d["r2.asin"].astype(str) + d["r2.user_id"] + d["r2.timestamp_ms"].astype(str)))
            nonself = {p for p in s if p[0] != p[1]}
            one_dir = sum((b, a) not in s for a, b in nonself)
            row.update(nonself=len(nonself), one_directional=one_dir, one_dir_share=one_dir / max(len(nonself), 1))
        out[f"{mode}_q{q}"] = row; print(mode, q, row)
json.dump(dict(truth_q93=len(truth_other), truth_q93_incl_self=len(truth_incl_self), runs=out), open("/path/to/work/analysis/join_rr_sf100.json", "w"), indent=1)
