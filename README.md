# Whose Ground Truth? Label Uncertainty in Cardinality Estimation Benchmarks for Semantic Operators

Artifacts for the paper of the same name: row-level labels from four open models, the human annotations, the analysis scripts, and the experiment configurations used on the [SemCEB](https://github.com/utndatasystems/SemCEB) benchmark.

All labels were produced with open-weight models served by vLLM on a single 12 GB consumer GPU (RTX 5070), at temperature 0, through SemCEB's own LOTUS (v1.2.4) backend.

## Contents

| Folder | What it holds |
|---|---|
| `labels/` | Row-level output of every labelling run (one Parquet file per query; each file lists the IDs of the rows labelled True). |
| `human_labels/annotations.csv` | 207 product-filter rows labelled independently by two annotators, with the 4B and GPT labels for each row. `scripts/build_labeling.py` builds the blinded workbook they used (its instructions are in Turkish). |
| `caches/` | SemCEB ground-truth caches (count per query) for every local run. |
| `analysis/` | JSON outputs of the analysis scripts (agreement, consensus, estimator scoring, joins, E1–E7). |
| `scripts/` | Labelling runners and analysis scripts. |
| `experiments/` | Query subsets, prompt variants and the GPU job scripts. |
| `serving/` | vLLM start scripts for each model. |
| `patches/` | Changes made to SemCEB for local runs (see below). |
| `figures/` | Figures and LaTeX tables of the paper. |

The data itself (Amazon products and reviews) is not included; download it with SemCEB. The GPT-5.4-nano labels (runs B and C in the paper) are the files `gpt-5.4-nano_sf1000_q*.parquet` and `gpt-5.4-nano_sf10000_q*.parquet` shipped in SemCEB's `results/raw/query_results/`; run C is the SF10000 output restricted to the SF1000 rows.

## Label sources (`labels/`)

SF1000, 62 filter queries (43 on products, 19 on reviews):

| Folder | Model | Notes |
|---|---|---|
| `qwen3-vl-4b` | Qwen/Qwen3-VL-4B-Instruct-FP8 | main local run |
| `qwen3-vl-4b_run2` | same | second full run |
| `qwen3-vl-8b` | cyankiwi/Qwen3-VL-8B-Instruct-AWQ-4bit | official FP8 weights do not fit in 12 GB |
| `ministral3-3b` | Ministral 3 3B (16-bit) | |
| `gemma3-4b` | RedHatAI/gemma-3-4b-it-quantized.w4a16 | |

Variants with Qwen3-VL-4B (subsets of the 62 queries):

| Folder | Experiment |
|---|---|
| `colorder_sorted`, `colorder_reversed` | 25 multi-column queries, column order fixed alphabetical / reverse alphabetical |
| `e1_seed{0,1}_{a,b}` | 5 unstable queries, two runs each under `PYTHONHASHSEED` 0 and 1 |
| `e1_bi_{a,b}`, `e1_binopc_{a,b}` | same 5 queries with vLLM batch-invariant mode, with and without prefix caching |
| `e1_cold_{1,2,3}` | q34 three times in one server lifetime (cold-start check) |
| `e2b_paraphrase`, `e2b_evidence_rule` | 21 stratified queries with two alternative system prompts (`experiments/e2b_prompt_*.txt`) |
| `e5_{4b,8b,ministral,gemma}` | positive forms of 8 negated product predicates (`experiments/e5_negation_variants.json`) |

SF100 joins (Qwen3-VL-4B):

| Folder | Experiment |
|---|---|
| `join_s{0,1,2}` | 20 product×product joins (s0) and the 8 multi-column ones under hash seeds 1 and 2 |
| `join_full` | the 8 multi-column product×product joins with all referenced columns shown |
| `joinpr_s0`, `joinpr_full` | 18 product×review joins, and the 8 multi-column ones with all columns shown |
| `joinrr_s0`, `joinrr_full` | 2 review×review joins (q91, q93), and q93 with all columns shown |

## Human labels (`human_labels/annotations.csv`)

- `row_kind = disagree` (177 rows): GPT runs B and C agree with each other and Qwen3-VL-4B disagrees. `control` (30 rows): all three agree.
- Annotators saw the predicate and the context the model saw, but no model's answer, and chose `True`, `False` or `Undecidable`.
- `row_key` identifies the row in SemCEB's data (`parent_asin` for products).
- Only text predicates on the product table are included.

## Changes to SemCEB and LOTUS behaviour

- `patches/semceb_run.diff` and `patches/litellm_threadlocal.py`: opt-in settings for local runs. One HTTP connection pool per worker thread (with one shared pool, LOTUS's 256-thread batches occasionally handed one connection to two requests, causing `Bad file descriptor` errors or hangs); logging of unparseable answers, which LOTUS counts as True; LiteLLM retries.
- SemCEB's configured system prompt is not passed to LOTUS, which always sends its own default. `scripts/run_variants.py` passes the prompt to `sem_filter` directly.
- LOTUS 1.2.4 returns the columns of a predicate as `list(set(...))`, so their order in the prompt depends on `PYTHONHASHSEED`. Its `sem_join` keeps only the last column of each side. `scripts/gt_join.py` in mode `full` packs all referenced columns into one context instead.

## Reproducing

Scripts were run on the original machine; absolute paths were replaced by `/path/to/SemCEB` (a SemCEB checkout with its virtual environment) and `/path/to/work` (a working directory holding `scripts/`, `experiments/`, `analysis/` and logs). Adjust these before running.

1. Install SemCEB and download its data; apply the patch in `patches/`.
2. Start a model with a script from `serving/` (vLLM 0.35, CUDA 13).
3. Filter ground truth: `scripts/gt_only.py`; variants: `scripts/run_variants.py`; joins: `scripts/gt_join.py`. The job scripts in `experiments/` show the exact invocations and environment variables.
4. Analysis: `rowlevel_agreement.py`, `consensus.py`, `cross_score.py`, `e3b_verifiable.py`, `e4_stats.py`, `e5_analyze.py`, `e6_ordering.py`, `e7_robust.py`, `join_analyze*.py`, `join_rr_analyze.py`, `join_logic.py`, `human_eval*.py`; figures: `make_figures.py`.

One labelling of the 62 SF1000 filter queries takes about two hours with Qwen3-VL-4B.
