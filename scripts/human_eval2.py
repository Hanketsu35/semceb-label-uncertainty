"""Two annotators: inter-annotator agreement and model accuracy against each annotator and their agreed labels.
Run from the SemCEB dir: python -I human_eval2.py <annotatorA.xlsx> <annotatorB.xlsx> <out.json>"""
import sys, json, math, collections, openpyxl
A, B, out = sys.argv[1], sys.argv[2], sys.argv[3]
def read(x):
    ws = openpyxl.load_workbook(x, data_only=True)["Etiketle"]
    return {int(r[0]): (str(r[3]).strip(), r[4]) for r in ws.iter_rows(min_row=4, values_only=True) if r[0] is not None and str(r[0]).isdigit()}
ha, hb = read(A), read(B)
items = {r["item"]: r for r in json.load(open("/path/to/work/analysis/human_eval.json"))}  # model labels per item (from human_eval.py)
assert set(items) == set(ha) == set(hb)
cats3 = ["True", "False", "Belirsiz"]
def kappa(pairs, cats):
    n = len(pairs); po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in cats)
    return (po - pe) / (1 - pe), po, n
k3 = kappa([(ha[i][0], hb[i][0]) for i in items], cats3)
dec = [i for i in items if ha[i][0] in ("True", "False") and hb[i][0] in ("True", "False")]
k2 = kappa([(ha[i][0], hb[i][0]) for i in dec], ["True", "False"])
print(f"Inter-annotator, 3 classes (True/False/Belirsiz): kappa {k3[0]:.3f}, raw agreement {k3[1]:.1%}, n={k3[2]}")
print(f"Inter-annotator, both decisive: kappa {k2[0]:.3f}, raw agreement {k2[1]:.1%}, n={k2[2]}")
conf = collections.Counter((ha[i][0], hb[i][0]) for i in items)
print("confusion (A, B):", dict(conf))
dis = [i for i in items if items[i]["kind"] != "control"]
for sub, ids in (("disagreement rows", dis), ("control rows", [i for i in items if items[i]["kind"] == "control"])):
    kk = kappa([(ha[i][0], hb[i][0]) for i in ids if ha[i][0] in ("True","False") and hb[i][0] in ("True","False")], ["True", "False"])
    print(f"  {sub}: both-decisive kappa {kk[0]:.3f}, agreement {kk[1]:.1%}, n={kk[2]}")
bycat = collections.defaultdict(list)
for i in items:
    for c in items[i]["cat"]: bycat[c].append(i)
print("  agreement per category (3 classes):", {c: f"{sum(ha[i][0]==hb[i][0] for i in v)}/{len(v)}" for c, v in sorted(bycat.items())})
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d
srcs = ["GPT-B", "4B", "8B", "Min3B", "Gem4B", "Maj5"]
print("\nAccuracy on the disagreement rows (4B != GPT), Wilson 95% CI:")
print(f"{'source':6s} {'vs annotator A':>22s} {'vs annotator B':>22s} {'vs agreed label (A=B)':>24s}")
res = {}
for s in srcs:
    cells = []
    for name, ref in (("A", lambda i: ha[i][0]), ("B", lambda i: hb[i][0]), ("AB", lambda i: ha[i][0] if ha[i][0] == hb[i][0] else None)):
        ids = [i for i in dis if ref(i) in ("True", "False")]
        k = sum((ref(i) == "True") == items[i][s] for i in ids); lo, hi = wilson(k, len(ids))
        cells.append(f"{100*k/len(ids):5.1f}% [{100*lo:4.1f},{100*hi:4.1f}] n={len(ids)}"); res[f"{s}|{name}"] = (k, len(ids))
    print(f"{s:6s} " + "  ".join(cells))
ctl = [i for i in items if items[i]["kind"] == "control" and ha[i][0] == hb[i][0] and ha[i][0] in ("True", "False")]
print(f"\ncontrol rows with an agreed decisive human label: {len(ctl)}; unanimous-model label correct in {sum((ha[i][0]=='True')==items[i]['4B'] for i in ctl)}")
json.dump(dict(kappa3=k3, kappa2=k2, confusion={f'{a}|{b}': v for (a, b), v in conf.items()}, acc=res), open(out, "w"), indent=1)
