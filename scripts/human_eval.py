"""Score every label source against the user's blind human labels (Etiketleme_SF1000, 207 rows).
Run from the SemCEB dir: python -I human_eval.py <labelled.xlsx> <out.json>"""
import sys, json, math, collections, openpyxl, pandas as pd
xlsx, out = sys.argv[1], sys.argv[2]
qs = {q["id"]: q for q in map(json.loads, open("benchmark_queries/queries.jsonl"))}
wb = openpyxl.load_workbook(xlsx, data_only=True)
human = {int(r[0]): str(r[3]).strip() for r in wb["Etiketle"].iter_rows(min_row=4, values_only=True) if r[0] is not None and str(r[0]).isdigit()}
key = json.load(open("/path/to/work/analysis/labeling_key.json"))
R = "results/raw"
SRC = {"GPT-B": f"{R}/query_results/gpt-5.4-nano_sf1000_q{{}}.parquet", "GPT-C": f"{R}/query_results/gpt-5.4-nano_sf10000_q{{}}.parquet",
       "4B": f"{R}/query_results/hosted_vllm__qwen3-vl-4b_sf1000_q{{}}.parquet", "4B-run2": f"{R}/query_results_run2/hosted_vllm__qwen3-vl-4b_sf1000_q{{}}.parquet",
       "8B": f"{R}/query_results_8b/hosted_vllm__qwen3-vl-8b_sf1000_q{{}}.parquet",
       "Min3B": f"{R}/query_results_ministral/hosted_vllm__ministral-3b_sf1000_q{{}}.parquet",
       "Gem4B": f"{R}/query_results_gemma/hosted_vllm__gemma3-4b_sf1000_q{{}}.parquet"}
cache = {}
def pos(src, qid):
    if (src, qid) not in cache:
        idc = list(pd.read_parquet(SRC["GPT-B"].format(qid)).columns)
        d = pd.read_parquet(SRC[src].format(qid))
        cache[(src, qid)] = set(map(tuple, d[idc].astype(str).values))
    return cache[(src, qid)]
items = []
for k in key:
    h = human[k["item_id"]]
    lab = {s: tuple(map(str, k["row_key"])) in pos(s, k["query_id"]) for s in SRC}
    assert lab["4B"] == k["local"] and lab["GPT-B"] == k["gpt"], k
    q = qs[k["query_id"]]
    items.append(dict(item=k["item_id"], q=k["query_id"], kind=k["kind"], human=h, cat=q["category"],
                      table="reviews" if "reviews_filtered" in q["datasets"][0] else "products", **lab))
def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d
srcs = list(SRC) + ["Maj5"]
for it in items:
    it["Maj5"] = sum(it[s] for s in ("GPT-B", "GPT-C", "4B", "8B", "Min3B")) >= 3
def acc(rows, s):
    dec = [r for r in rows if r["human"] in ("True", "False")]
    k = sum((r["human"] == "True") == r[s] for r in dec)
    return k, len(dec)
def line(title, rows):
    dec = [r for r in rows if r["human"] in ("True", "False")]
    amb = sum(r["human"] == "Belirsiz" for r in rows)
    cells = []
    for s in srcs:
        k, n = acc(rows, s); lo, hi = wilson(k, n)
        cells.append(f"{100*k/n:5.1f}" if n else "  -  ")
    print(f"{title:34s} n={len(dec):3d} (+{amb:2d} Belirsiz) " + " ".join(f"{c:>7s}" for c in cells))
print(f"{'accuracy vs human (%)':34s} {'':17s} " + " ".join(f"{s:>7s}" for s in srcs))
dis = [r for r in items if r["kind"] != "control"]; ctl = [r for r in items if r["kind"] == "control"]
line("ALL 207 rows", items)
line("disagreement rows (4B != GPT)", dis)
line("  4B says True, GPT False", [r for r in dis if r["4B"]])
line("  GPT says True, 4B False", [r for r in dis if not r["4B"]])
line("control rows (4B = GPT-B = GPT-C)", ctl)
cats = collections.defaultdict(list)
for r in dis:
    for c in r["cat"]: cats[c].append(r)
    cats["TABLE " + r["table"]].append(r)
for c in sorted(cats): line("  dis/" + c, cats[c])
print("\nWilson 95% CI on the disagreement rows (who is right when 4B and GPT disagree):")
for s in ("GPT-B", "4B", "8B", "Min3B", "Gem4B", "Maj5"):
    k, n = acc(dis, s); lo, hi = wilson(k, n); print(f"  {s:6s} {k:3d}/{n} = {100*k/n:5.1f}%  [{100*lo:.1f}, {100*hi:.1f}]")
# human label distribution per category (ambiguity)
print("\n'Belirsiz' share per category (all rows):")
amb = collections.defaultdict(lambda: [0, 0])
for r in items:
    for c in r["cat"]:
        amb[c][0] += r["human"] == "Belirsiz"; amb[c][1] += 1
for c, (a, n) in sorted(amb.items(), key=lambda x: -x[1][0] / x[1][1]): print(f"  {c:12s} {a:2d}/{n:3d} = {100*a/n:4.0f}%")
# human-positive rate on disagreement rows vs each model's positive rate
dd = [r for r in dis if r["human"] in ("True", "False")]
print(f"\nOn decisive disagreement rows: human says True in {sum(r['human']=='True' for r in dd)}/{len(dd)}")
json.dump(items, open(out, "w"), indent=1)
