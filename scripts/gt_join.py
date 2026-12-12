"""Ground truth only for SemCEB join queries (no estimators), separate cache + result dir.

Usage (from the SemCEB dir): python gt_join.py <model_name> <tag> <sf> <mode> <ids.json>
  mode = lotus : SemCEB/LOTUS as shipped (LOTUS sem_join shows ONE column per side, picked by set order)
  mode = full  : every referenced column of each side is packed into one context column, so the model
                 sees all the columns the query names (claim text keeps the column names as plain words)
Writes benchmark_queries/ground_truth_cache_<model>_sf<sf>_<tag>.json and
results/raw/query_results_<tag>/<model>_sf<sf>_q<id>.parquet. Resumable: finished queries are skipped.
"""
import sys, time, json, re, tomllib
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(usecwd=True))
from semceb.run import configure_local_llm_runtime
configure_local_llm_runtime()
import os
from litellm.llms.custom_httpx import http_handler as _hh
assert os.environ.get("SEMCEB_LITELLM_THREAD_LOCAL") == "1", ".env not loaded (run from the SemCEB dir)"
assert _hh._get_httpx_client.__name__ == "_thread_local_httpx_client", "thread-local httpx patch not active"
import pandas as pd
from semceb.benchmark.benchmark import BenchmarkRunner
from semceb.llm_backends.lotus_backend import LotusBackend

model, tag, sf, mode, ids_path = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
assert mode in ("lotus", "full")
ids = set(json.load(open(ids_path)))
cfg = tomllib.load(open("config.toml", "rb"))
g = cfg["general"]
prompt = g["ground_truth"]["system_prompt"]
runner = BenchmarkRunner(algorithms=[], default_ground_truth_model_name=model, default_ground_truth_system_prompt=prompt,
                         scale_factor=sf, join_scale_factor=sf, categories=[], types=["Simple Join", "Complex Join"])
specs = [q for q in runner.queries_specs if runner._query_matches_selection(q) and q.id in ids]
data = runner._load_required_datasets(specs, sf)
print(f"mode={mode}: {len(specs)} join queries; tables {({k: len(v) for k, v in data.items()})}", flush=True)

REF = re.compile(r"\{([A-Za-z0-9_]+):(left|right)\}")

def full_join(b, q, left, right):
    """Same cache/result handling as LotusBackend.joining_query, but all referenced columns reach the model."""
    query_str = b._format_joining_query(q, left, right)
    key = b._make_cache_key(query_type="join", query_spec=q, query_str=query_str + " ||full-context")
    hit = b._get_cached_cardinality(key)
    if hit is not None:
        return hit
    cols = {"left": [], "right": []}
    for c, side in REF.findall(query_str):
        if c not in cols[side]:
            cols[side].append(c)
    l, r = left.copy(), right.copy()
    l["ctx_all"] = l[cols["left"]].astype(str).apply(lambda row: "\n".join(f"{c}: {v}" for c, v in row.items()), axis=1)
    r["ctx_all"] = r[cols["right"]].astype(str).apply(lambda row: "\n".join(f"{c}: {v}" for c, v in row.items()), axis=1)
    side_word = {"left": "first", "right": "second"}
    claim = REF.sub(lambda m: f"<{side_word[m.group(2)]} item's {m.group(1)}>", query_str)
    instr = claim + " {ctx_all:left} {ctx_all:right}"
    idc = [c for c in ("parent_asin", "asin", "user_id", "timestamp_ms") if c in l.columns]
    idr = [c for c in ("parent_asin", "asin", "user_id", "timestamp_ms") if c in r.columns]
    out = l[["ctx_all"] + idc].sem_join(r[["ctx_all"] + idr], instr)
    b._set_cached_cardinality(key, int(out.shape[0]), out.shape[0] / (len(l) * len(r)))
    dl, dr = q.datasets
    out = b._prefix_join_output_columns(out, l[["ctx_all"] + idc], r[["ctx_all"] + idr], dl.alias, dr.alias)
    b._save_query_result(q, out)
    return int(out.shape[0])

t0 = time.time()
for i, q in enumerate(specs):
    b = LotusBackend(model_name=model, system_prompt=prompt, scale_factor=sf)
    b.cache_path = b.cache_path.with_name(b.cache_path.stem + f"_{tag}.json")
    b.cache = b._load_cache()
    b.query_results_dir = Path("results") / "raw" / f"query_results_{tag}"
    dl, dr = q.datasets
    left, right = data[dl.table_ref], data[dr.table_ref]
    t = time.time()
    if mode == "lotus":
        n = b.joining_query(q, left, right, dl.alias, dr.alias)
    else:
        n = full_join(b, q, left, right)
    print(f"[{i+1}/{len(specs)}] q{q.id}: {n} rows in {time.time()-t:.0f}s (total {(time.time()-t0)/60:.1f} min)", flush=True)
print("done", flush=True)
