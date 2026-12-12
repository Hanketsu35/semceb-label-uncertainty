"""Score the same estimator outputs against two ground truths (GPT vs local model) at one SF.

Usage: python cross_score.py <sf> <gpt_results.jsonl> <local_results.jsonl> <out.json>
- gpt_results: SemCEB's shipped results (estimates made with gpt-5.4-nano, scored vs GPT ground truth)
- local_results: our run (estimates made with the local model, scored vs local ground truth)
Each estimate is re-scored against the *other* ground truth too, so one can see whether
estimator rankings depend on which model produced the labels.
"""
import json, sys, re, difflib, statistics, collections
sf, gpt_res, loc_res, out = sys.argv[1:5]
qs = {q["id"]: q for q in map(json.loads, open("benchmark_queries/queries.jsonl"))}
def norm(t): return re.sub(r"\{[^}]*\}", "{}", t)
texts = {i: norm(q.get("filter") or q.get("join") or "") for i, q in qs.items()}
def gt_by_id(path):
    out = {}
    for k, v in json.load(open(path)).items():
        body = norm(re.search(r"\| query='(.*)'$", k, re.S).group(1))
        i = max(texts, key=lambda j: difflib.SequenceMatcher(None, texts[j], body).ratio())
        assert i not in out, f"two cache keys map to query {i}"
        out[i] = v["cardinality"]
    return out
G = gt_by_id(f"benchmark_queries/ground_truth_cache_gpt-5.4-nano_sf{sf}.json")
L = gt_by_id(f"benchmark_queries/ground_truth_cache_hosted_vllm__qwen3-vl-4b_sf{sf}.json")
def q(est, gt):
    e, g = max(est, 1), max(gt, 1)
    return max(e / g, g / e)
rows = []
for src, path in (("gpt", gpt_res), ("local", loc_res)):
    for line in open(path):
        x = json.loads(line); i = x["query"]["id"]; a = x["algorithm"]
        if i not in G or i not in L:
            continue
        own_gt = a["cardinality_ground_truth"]
        rows.append(dict(id=i, type=x["query"]["type"], cat=x["query"]["category"], src=src, alg=a["name"],
                         est=a["cardinality_estimation"], gt_gpt=G[i], gt_local=L[i],
                         q_vs_gpt=q(a["cardinality_estimation"], G[i]), q_vs_local=q(a["cardinality_estimation"], L[i]),
                         own_gt=own_gt, calls=a["cost_stats"]["llm_calls"]))
# sanity: shipped GPT results' own GT should equal the GPT cache
mism = [(r["id"], r["own_gt"], r["gt_gpt"]) for r in rows if r["src"] == "gpt" and r["own_gt"] != r["gt_gpt"]]
print(f"SF{sf}: {len(rows)} scored estimates; GPT-result GT vs GPT cache mismatches: {len(mism)} {mism[:5]}")
print(f"{'estimator (labels by)':42s} {'n':>3s} {'med|q| vs GPT':>13s} {'med|q| vs local':>15s} {'p90 vs GPT':>10s} {'p90 vs local':>12s}")
by = collections.defaultdict(list)
for r in rows: by[(r["alg"], r["src"])].append(r)
def p90(v): v = sorted(v); return v[int(0.9 * (len(v) - 1))]
for (alg, src), rs in sorted(by.items(), key=lambda kv: statistics.median(r["q_vs_gpt"] for r in kv[1])):
    a = [r["q_vs_gpt"] for r in rs]; b = [r["q_vs_local"] for r in rs]
    print(f"{alg + ' (' + src + ')':42s} {len(rs):3d} {statistics.median(a):13.2f} {statistics.median(b):15.2f} {p90(a):10.2f} {p90(b):12.2f}")
gt_q = [q(L[i], G[i]) for i in G if i in L and "Base-Table" in qs[i]["type"]]
print(f"GT-vs-GT (local labels as an 'estimate' of GPT labels), filter queries: n={len(gt_q)} median {statistics.median(gt_q):.2f} p90 {p90(gt_q):.2f} max {max(gt_q):.2f}")
json.dump(rows, open(out, "w"), indent=1)
