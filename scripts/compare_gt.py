"""Compare ground-truth cardinalities of two models from SemCEB cache files, per query and per category."""
import json, re, sys, collections, statistics
a_path, b_path, queries = sys.argv[1], sys.argv[2], "benchmark_queries/queries.jsonl"
def strip(k):  # drop model_name so keys from both models line up
    return re.sub(r"^model_name='[^']*' \| ", "", k)
A = {strip(k): v for k, v in json.load(open(a_path)).items()}
B = {strip(k): v for k, v in json.load(open(b_path)).items()}
qs = [json.loads(l) for l in open(queries)]
def qid_for(key):
    m = re.search(r"\| query='(.*)'$", key, re.S)
    body = m.group(1) if m else key
    import difflib
    def norm(t):
        return re.sub(r"\{[^}]*\}", "{}", t)
    best = max(qs, key=lambda q: difflib.SequenceMatcher(None, norm(q.get("filter") or q.get("join") or ""), norm(body)).ratio())
    return best
rows = []
for k in A.keys() & B.keys():
    q = qid_for(k)
    a, b = A[k], B[k]
    qe = max(a["cardinality"], 1) / max(b["cardinality"], 1)
    qe = qe if qe >= 1 else -1 / qe
    rows.append(dict(id=q["id"] if q else None, type=q["type"] if q else "?", cat=q["category"] if q else [],
                     local=a["cardinality"], ref=b["cardinality"], sel_local=a["selectivity"], sel_ref=b["selectivity"], qerr=qe))
rows.sort(key=lambda r: (r["id"] is None, r["id"]))
print(f"matched {len(rows)} queries (A={len(A)}, B={len(B)})")
exact = sum(r["local"] == r["ref"] for r in rows)
absq = [abs(r["qerr"]) for r in rows]
print(f"exact cardinality match: {exact}/{len(rows)}; |q-error| median {statistics.median(absq):.2f}, mean {statistics.mean(absq):.2f}, max {max(absq):.2f}")
by = collections.defaultdict(list)
for r in rows:
    for c in r["cat"]: by[c].append(r)
    by["TYPE: " + r["type"]].append(r)
print(f"{'group':34s} {'n':>3s} {'exact':>5s} {'med|q|':>7s} {'mean sel local':>14s} {'mean sel ref':>12s}")
for g, rs in sorted(by.items()):
    print(f"{g:34s} {len(rs):3d} {sum(r['local']==r['ref'] for r in rs):5d} {statistics.median(abs(r['qerr']) for r in rs):7.2f} {statistics.mean(r['sel_local'] for r in rs):14.3f} {statistics.mean(r['sel_ref'] for r in rs):12.3f}")
json.dump(rows, open(sys.argv[3], "w"), indent=1)
worst = sorted(rows, key=lambda r: -abs(r["qerr"]))[:8]
print("largest disagreements:", [(r["id"], r["type"][:14], r["cat"], r["local"], r["ref"]) for r in worst])
