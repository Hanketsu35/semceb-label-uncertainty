"""Ground truth only (no estimators) for SemCEB filter queries, into a separate cache + result dir.

Usage (from the SemCEB dir): python gt_only.py <model_name> <tag> <sf>
  e.g. python gt_only.py hosted_vllm/qwen3-vl-4b run2 1000
Writes benchmark_queries/ground_truth_cache_<model>_sf<sf>_<tag>.json and
results/raw/query_results_<tag>/<model>_sf<sf>_q<id>.parquet. Resumable: finished queries are skipped.
"""
import sys, time, tomllib
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(usecwd=True))
from semceb.run import configure_local_llm_runtime
configure_local_llm_runtime()
import os
from litellm.llms.custom_httpx import http_handler as _hh
assert os.environ.get("SEMCEB_LITELLM_THREAD_LOCAL") == "1", ".env not loaded (run from the SemCEB dir)"
assert _hh._get_httpx_client.__name__ == "_thread_local_httpx_client", "thread-local httpx patch not active"
print("thread-local httpx clients: active", flush=True)
from semceb.benchmark.benchmark import BenchmarkRunner
from semceb.llm_backends.lotus_backend import LotusBackend

model, tag, sf = sys.argv[1], sys.argv[2], int(sys.argv[3])
cfg = tomllib.load(open("config.toml", "rb"))
g = cfg["general"]
prompt = g["ground_truth"]["system_prompt"]
runner = BenchmarkRunner(algorithms=[], default_ground_truth_model_name=model, default_ground_truth_system_prompt=prompt,
                         scale_factor=sf, join_scale_factor=g["data"]["join_scale_factor"], categories=[],
                         types=["Simple Base-Table Predicate", "Complex Base-Table Predicate"])
specs = [q for q in runner.queries_specs if runner._query_matches_selection(q)]
data = runner._load_required_datasets(specs, sf)
print(f"{len(specs)} filter queries; tables {({k: len(v) for k, v in data.items()})}", flush=True)
t0 = time.time()
for i, q in enumerate(specs):
    b = LotusBackend(model_name=model, system_prompt=prompt, scale_factor=sf)
    b.cache_path = b.cache_path.with_name(b.cache_path.stem + f"_{tag}.json")
    b.cache = b._load_cache()
    b.query_results_dir = Path("results") / "raw" / f"query_results_{tag}"
    t = time.time()
    n = b.filtering_query(q, data[q.datasets[0].table_ref])
    print(f"[{i+1}/{len(specs)}] q{q.id}: {n} rows in {time.time()-t:.0f}s (total {(time.time()-t0)/60:.1f} min)", flush=True)
print("done", flush=True)
