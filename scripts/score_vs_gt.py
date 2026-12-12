"""Re-score saved cross_score rows (estimates) against an additional ground-truth cache.
Usage: python score_vs_gt.py <cross_score_rows.json> <extra_gt_cache.json> <label>
Run from the SemCEB dir."""
import json, sys, re, difflib, statistics, collections
rows_path, cache, label = sys.argv[1:4]
qs = {q["id"]: q for q in map(json.loads, open("benchmark_queries/queries.jsonl"))}
def norm(t): return re.sub(r"\{[^}]*\}", "{}", t)
texts = {i: norm(q.get("filter") or q.get("join") or "") for i, q in qs.items()}
X = {}
for k, v in json.load(open(cache)).items():
    body = norm(re.search(r"\| query='(.*)'$", k, re.S).group(1))
    i = max(texts, key=lambda j: difflib.SequenceMatcher(None, texts[j], body).ratio())
    assert i not in X; X[i] = v["cardinality"]
q = lambda e, g: max(max(e, 1) / max(g, 1), max(g, 1) / max(e, 1))
p90 = lambda v: sorted(v)[int(0.9 * (len(v) - 1))]
rows = [r for r in json.load(open(rows_path)) if r["id"] in X]
by = collections.defaultdict(list)
for r in rows: by[(r["alg"], r["src"])].append(r)
print(f"{len(X)} GT entries ({label}); {len(rows)} estimates")
print(f"{'estimator (labels by)':42s} {'n':>3s} {'vs GPT':>7s} {'vs 4B':>7s} {'vs '+label:>8s}   p90 GPT/4B/{label}")
for (alg, src), rs in sorted(by.items(), key=lambda kv: statistics.median(q(r['est'], X[r['id']]) for r in kv[1])):
    a = [r["q_vs_gpt"] for r in rs]; b = [r["q_vs_local"] for r in rs]; c = [q(r["est"], X[r["id"]]) for r in rs]
    print(f"{alg + ' (' + src + ')':42s} {len(rs):3d} {statistics.median(a):7.2f} {statistics.median(b):7.2f} {statistics.median(c):8.2f}   {p90(a):.2f}/{p90(b):.2f}/{p90(c):.2f}")
ids = sorted({r["id"] for r in rows})
G = {r["id"]: r["gt_gpt"] for r in rows}; L = {r["id"]: r["gt_local"] for r in rows}
for nm, D in (("GPT", G), ("4B", L)):
    v = [q(X[i], D[i]) for i in ids]
    print(f"GT {label} vs GT {nm}: median |q| {statistics.median(v):.2f} p90 {p90(v):.2f} max {max(v):.2f}")
