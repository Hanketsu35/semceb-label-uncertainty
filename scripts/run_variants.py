"""Label modified filter queries (E5 negation complements) or the original queries under another system prompt (E2b).

Usage (from the SemCEB dir):
  python run_variants.py <model> <tag> <variants.json> [<prompt.txt>]
variants.json: list of {"id": <new id>, "base": <original query id>, "filter": <filter template or null to keep>}
Writes results/raw/query_results_<tag>/<model>_sf1000_q<new id>.parquet and a cache
benchmark_queries/ground_truth_cache_<model>_sf1000_<tag>.json. Resumable.
"""
import sys, time, json, tomllib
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
# E1 follow-up: LOTUS parse_cols() returns list(set(cols)), i.e. a column order that depends on PYTHONHASHSEED.
# LOTUS_COL_ORDER=sorted|reversed fixes the order so its effect can be measured.
import os as _os
if _os.environ.get("LOTUS_COL_ORDER") in ("sorted", "reversed"):
    import lotus.nl_expression as _nle
    _orig_parse_cols = _nle.parse_cols
    _rev = _os.environ["LOTUS_COL_ORDER"] == "reversed"
    _nle.parse_cols = lambda text: sorted(set(_orig_parse_cols(text)), reverse=_rev)
    print(f"column order fixed: {_os.environ['LOTUS_COL_ORDER']}", flush=True)
from semceb.queries.query_specification import QuerySpecification

model, tag, vpath = sys.argv[1], sys.argv[2], sys.argv[3]
SF = 1000
cfg = tomllib.load(open("config.toml", "rb"))
prompt = open(sys.argv[4]).read().strip() if len(sys.argv) > 4 else cfg["general"]["ground_truth"]["system_prompt"]
print("system prompt:", repr(prompt[:120]), flush=True)
# SemCEB sets lm.system_prompt, but LOTUS never reads it: sem_filter only uses its `system_prompt` argument and
# otherwise sends its built-in default (verified 2026-12-12). So a custom prompt must be passed to sem_filter itself.
if len(sys.argv) > 4:
    import lotus.sem_ops.sem_filter as _sf
    _orig_call = _sf.SemFilterDataframe.__call__
    def _call_with_prompt(self, *a, **k):
        k.setdefault("system_prompt", prompt)
        return _orig_call(self, *a, **k)
    _sf.SemFilterDataframe.__call__ = _call_with_prompt
    print("custom system prompt is passed to sem_filter", flush=True)
raw = {q["id"]: q for q in map(json.loads, open("benchmark_queries/queries.jsonl"))}
specs = []
for v in json.load(open(vpath)):
    d = dict(raw[v["base"]]); d["id"] = v["id"]
    if v.get("filter"): d["filter"] = v["filter"]
    specs.append(QuerySpecification.from_dict(d))
runner = BenchmarkRunner(algorithms=[], default_ground_truth_model_name=model, default_ground_truth_system_prompt=prompt,
                         scale_factor=SF, join_scale_factor=10, categories=[], types=["Simple Base-Table Predicate", "Complex Base-Table Predicate"])
data = runner._load_required_datasets(specs, SF)
print(f"{len(specs)} variant queries; tables {({k: len(v) for k, v in data.items()})}", flush=True)
t0 = time.time()
for i, q in enumerate(specs):
    b = LotusBackend(model_name=model, system_prompt=prompt, scale_factor=SF)
    b.cache_path = b.cache_path.with_name(b.cache_path.stem + f"_{tag}.json")
    b.cache = b._load_cache()
    b.query_results_dir = Path("results") / "raw" / f"query_results_{tag}"
    t = time.time()
    n = b.filtering_query(q, data[q.datasets[0].table_ref])
    print(f"[{i+1}/{len(specs)}] q{q.id}: {n} rows in {time.time()-t:.0f}s (total {(time.time()-t0)/60:.1f} min)", flush=True)
print("done", flush=True)
