"""E5: logical consistency of negated filters. For each negated query Q (base) and its rewritten positive
form P (complement or contrary), per model: rows labelled True for both (contradiction), False for both
(for a complement pair this means the model accepts neither P nor not-P), and sel(Q) + sel(P).
Run from the SemCEB dir: python -I e5_analyze.py <out.json>
"""
import json, sys
import pandas as pd
V = json.load(open("/path/to/work/experiments/e5_negation_variants.json"))
p = pd.read_parquet("data/datasets/amazon-reviews/products_filtered_with_embeddings.parquet", columns=["parent_asin"])
pop = set(p.sample(frac=1, random_state=42).head(1000).parent_asin); n = len(pop)
M = {"4B": ("results/raw/query_results/hosted_vllm__qwen3-vl-4b_sf1000_q{}.parquet", "results/raw/query_results_e5_4b/hosted_vllm__qwen3-vl-4b_sf1000_q{}.parquet"),
     "8B": ("results/raw/query_results_8b/hosted_vllm__qwen3-vl-8b_sf1000_q{}.parquet", "results/raw/query_results_e5_8b/hosted_vllm__qwen3-vl-8b_sf1000_q{}.parquet"),
     "Ministral-3B": ("results/raw/query_results_ministral/hosted_vllm__ministral-3b_sf1000_q{}.parquet", "results/raw/query_results_e5_ministral/hosted_vllm__ministral-3b_sf1000_q{}.parquet"),
     "Gemma3-4B": ("results/raw/query_results_gemma/hosted_vllm__gemma3-4b_sf1000_q{}.parquet", "results/raw/query_results_e5_gemma/hosted_vllm__gemma3-4b_sf1000_q{}.parquet")}
def load(f):
    try: return set(pd.read_parquet(f).parent_asin) & pop
    except FileNotFoundError: return None
gptB = "results/raw/query_results/gpt-5.4-nano_sf1000_q{}.parquet"
out = []
print(f"{'pair':10s} {'kind':10s} {'model':4s} {'|notP|':>6s} {'|P|':>5s} {'sum':>5s} {'both T':>7s} {'both F':>7s}   (GPT |notP|)")
for v in V:
    for m, (fb, fp) in M.items():
        b, c = load(fb.format(v["base"])), load(fp.format(v["id"]))
        if b is None or c is None: continue
        both_t = len(b & c); both_f = n - len(b | c)
        out.append(dict(base=v["base"], pos=v["id"], kind=v["kind"], model=m, neg=len(b), pos_n=len(c), both_true=both_t, both_false=both_f))
        g = load(gptB.format(v["base"]))
        print(f"q{v['base']:<3d}/{v['id']:<5d} {v['kind']:10s} {m:4s} {len(b):6d} {len(c):5d} {len(b)+len(c):5d} {both_t:7d} {both_f:7d}   ({len(g) if g is not None else '-'})")
json.dump(out, open(sys.argv[1], "w"), indent=1)
