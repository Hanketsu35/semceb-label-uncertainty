"""Logical consistency of self-join labels (no human labels needed), SF100 product x product joins.
Symmetric relations (same task, same country, ...): R(a,b) must equal R(b,a).
Strict orders (more detailed, newer version, fewer pieces): R(a,b) and R(b,a) must not both hold; R(a,a) must be False.
Run from the SemCEB dir: python -I join_logic.py <tag> <out.json>"""
import json, sys, pandas as pd, os
tag, out = sys.argv[1], sys.argv[2]
SYM = [62, 67, 68, 70, 75, 79, 80, 81, 82, 83, 84, 89]
ORD = [64, 69, 85]
N = 100
rows = []
for i in SYM + ORD:
    f = f"results/raw/query_results_{tag}/hosted_vllm__qwen3-vl-4b_sf100_q{i}.parquet"
    if not os.path.exists(f): continue
    d = pd.read_parquet(f)
    R = set(zip(d["p1.parent_asin"], d["p2.parent_asin"]))
    selfp = sum(a == b for a, b in R)
    offd = {(a, b) for a, b in R if a != b}
    both = sum(1 for a, b in offd if (b, a) in offd) // 2     # unordered pairs true in both directions
    one = len(offd) - 2 * both                                  # unordered pairs true in exactly one direction
    r = dict(id=i, rel="symmetric" if i in SYM else "strict order", true_pairs=len(R), self_true=selfp,
             unordered_both=both, unordered_one_way=one)
    if i in SYM:
        r["violations"] = one; r["violation_rate_of_positive"] = one / max(one + both, 1)
    else:
        r["violations"] = both + selfp; r["violation_rate_of_positive"] = (2 * both + selfp) / max(len(R), 1)
    rows.append(r)
print(f"tag={tag}  (100 products -> 10,000 ordered pairs, 4,950 unordered off-diagonal pairs, 100 self pairs)")
print(f"{'q':>3s} {'relation':13s} {'True':>5s} {'self':>4s} {'both dir':>8s} {'one dir':>7s}  violation")
for r in rows:
    what = "one-direction pairs (should be 0)" if r["rel"] == "symmetric" else "both-direction pairs + self (should be 0)"
    print(f"{r['id']:3d} {r['rel']:13s} {r['true_pairs']:5d} {r['self_true']:4d} {r['unordered_both']:8d} {r['unordered_one_way']:7d}  "
          f"{r['violations']} {what}; {r['violation_rate_of_positive']:.0%} of positive labels involved")
json.dump(rows, open(out, "w"), indent=1)
