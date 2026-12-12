"""E3b: filter queries whose answer can be computed from structured fields (no LLM).
For each such query, compute the true row set (sometimes under several readings) on the SF1000 product
population and score every label source (precision / recall / cardinality q-error).
Run from the SemCEB dir: python -I e3b_verifiable.py <out.json>
"""
import json, re, sys, unicodedata
import pandas as pd
p = pd.read_parquet("data/datasets/amazon-reviews/products_filtered_with_embeddings.parquet",
                    columns=["parent_asin", "details_json", "features_json", "product_title"])
pop = p.sample(frac=1, random_state=42).head(1000).reset_index(drop=True)
J = lambda x: (json.loads(x) if isinstance(x, str) else x) or {}
det = [J(d) if isinstance(J(d), dict) else {} for d in pop.details_json]
feat = [json.dumps(J(f), ensure_ascii=False) for f in pop.features_json]
A = list(pop.parent_asin)
num = lambda s: float(s.replace(",", ""))

def weight_lb(s):
    m = re.search(r"([\d.,]+)\s*(pounds?|lbs?|ounces?|oz|kilograms?|kg|grams?|g)\b", str(s), re.I)
    if not m: return None
    v, u = num(m.group(1)), m.group(2).lower()
    return v if u.startswith(("pound", "lb")) else v / 16 if u.startswith(("ounce", "oz")) else v * 2.20462 if u.startswith(("kilo", "kg")) else v / 453.592

def dims_in(s):
    s = str(s); m = re.findall(r"[\d.]+", s.split(";")[0])
    if len(m) < 2: return None
    f = 1 / 2.54 if re.search(r"centimet|\bcm\b", s, re.I) else 1 / 25.4 if re.search(r"millimet|\bmm\b", s, re.I) else 1.0
    return [float(x) * f for x in m[:3]]

def bsr(d):
    r = d.get("Best Sellers Rank"); return [int(v) for v in r.values()] if isinstance(r, dict) else []

def norm_name(s): return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", str(s)).lower())
EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF\U00002B00-\U00002BFF️]")

Q = {}  # id -> {reading: set}
Q[10] = {"any (sub)category <= 500": {a for a, d in zip(A, det) if bsr(d) and min(bsr(d)) <= 500},
         "main category <= 500": {a for a, d in zip(A, det) if bsr(d) and bsr(d)[0] <= 500}}
W = [weight_lb(d.get("Item Weight")) for d in det]
Q[11] = {"Item Weight > 10 lb": {a for a, w in zip(A, W) if w is not None and w > 10}}
def thick(d):
    for k in ("Product Dimensions", "Item Dimensions LxWxH", "Item Dimensions  LxWxH"):
        if k in d:
            x = dims_in(d[k]); return min(x) if x else None
    return None
T = [thick(d) for d in det]
def thick_any(d):
    xs = [dims_in(v) for k, v in d.items() if "dimension" in k.lower()]
    xs = [min(x) for x in xs if x and len(x) >= 3]
    return min(xs) if xs else None
TA = [thick_any(d) for d in det]
Q[13] = {"min(product dimensions) < 1 inch": {a for a, t in zip(A, T) if t is not None and t < 1},
         "any dimensions field (incl. package) < 1 inch": {a for a, t in zip(A, TA) if t is not None and t < 1}}
def year(d):
    m = re.search(r"(19|20)\d\d", str(d.get("Date First Available", ""))); return int(m.group(0)) if m else None
Y = [year(d) for d in det]
Q[36] = {"Date First Available < 2010": {a for a, y in zip(A, Y) if y is not None and y < 2010}}
# note: many label sources say True when the Brand field is missing entirely
Q[37] = {"Manufacturer == Brand (normalized)": {a for a, d in zip(A, det) if "Manufacturer" in d and "Brand" in d and norm_name(d["Manufacturer"]) == norm_name(d["Brand"])},
         "one name contains the other": {a for a, d in zip(A, det) if "Manufacturer" in d and "Brand" in d and norm_name(d["Brand"]) and norm_name(d["Manufacturer"]) and (norm_name(d["Brand"]) in norm_name(d["Manufacturer"]) or norm_name(d["Manufacturer"]) in norm_name(d["Brand"]))}}
Q[2] = {"no *Dimensions* field": {a for a, d in zip(A, det) if not any("dimension" in k.lower() for k in d)},
        "no dimension field and no 'x .. inches' text": {a for a, d in zip(A, det) if not any("dimension" in k.lower() for k in d) and not re.search(r"\d\s*x\s*\d", json.dumps(d))}}
STRICT = re.compile("[\U0001F300-\U0001FAFF\U0001F000-\U0001F2FF]")
Q[5] = {"strict emoji (U+1F000 and up)": {a for a, f in zip(A, feat) if STRICT.search(f)},
        "emoji incl. symbols/dingbats (e.g. check mark, star)": {a for a, f in zip(A, feat) if EMOJI.search(f)}}
Q[41] = {"no 'warrant' in details": {a for a, d in zip(A, det) if not re.search(r"warrant", json.dumps(d), re.I)}}

def load(path):
    try: return set(pd.read_parquet(path).parent_asin)
    except FileNotFoundError: return None
sources = {
    "GPT-B": "results/raw/query_results/gpt-5.4-nano_sf1000_q{}.parquet",
    "GPT-C": "results/raw/query_results/gpt-5.4-nano_sf10000_q{}.parquet",
    "4B": "results/raw/query_results/hosted_vllm__qwen3-vl-4b_sf1000_q{}.parquet",
    "4B-run2": "results/raw/query_results_run2/hosted_vllm__qwen3-vl-4b_sf1000_q{}.parquet",
    "8B": "results/raw/query_results_8b/hosted_vllm__qwen3-vl-8b_sf1000_q{}.parquet",
    "Ministral-3B": "results/raw/query_results_ministral/hosted_vllm__ministral-3b_sf1000_q{}.parquet",
    "Gemma3-4B": "results/raw/query_results_gemma/hosted_vllm__gemma3-4b_sf1000_q{}.parquet",
}
popset = set(A); out = []
qtext = {q["id"]: q["filter"] for q in map(json.loads, open("benchmark_queries/queries.jsonl"))}
qe = lambda e, g: max(max(e, 1) / max(g, 1), max(g, 1) / max(e, 1))
for qid, readings in Q.items():
    print(f"\nq{qid}: {qtext[qid][:100]}")
    for rname, truth in readings.items():
        print(f"  truth [{rname}]: {len(truth)}")
        for sname, pat in sources.items():
            s = load(pat.format(qid))
            if s is None: continue
            s &= popset; tp = len(s & truth)
            pr = tp / len(s) if s else float("nan"); rc = tp / len(truth) if truth else float("nan")
            f1 = 2 * pr * rc / (pr + rc) if s and truth and (pr + rc) else 0.0
            out.append(dict(q=qid, reading=rname, truth=len(truth), source=sname, n=len(s), precision=pr, recall=rc, f1=f1, qerr=qe(len(s), len(truth))))
            print(f"    {sname:8s} n={len(s):4d}  P={pr:.2f} R={rc:.2f} F1={f1:.2f} q={qe(len(s), len(truth)):.2f}")
json.dump(out, open(sys.argv[1], "w"), indent=1)
