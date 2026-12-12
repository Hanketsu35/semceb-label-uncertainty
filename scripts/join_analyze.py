"""SF100 product x product joins: local 4B (LOTUS as shipped, seeds 0/1/2; full-context) vs GPT SF100 cache.
Run from the SemCEB dir: python -I join_analyze.py <out.json>"""
import json, re, sys, difflib, statistics, subprocess, os
qs = {q["id"]: q for q in map(json.loads, open("benchmark_queries/queries.jsonl"))}
def norm(t): return re.sub(r"\{[^}]*\}", "{}", t)
texts = {i: norm(q["filter"]) for i, q in qs.items() if "Join" in q["type"]}
def cache(path):
    out = {}
    if not os.path.exists(path): return out
    for k, v in json.load(open(path)).items():
        body = norm(re.search(r"\| query='(.*)'$", k, re.S).group(1)).replace(" ||full-context", "")
        i = max(texts, key=lambda j: difflib.SequenceMatcher(None, texts[j], body).ratio())
        out[i] = v["cardinality"]
    return out
B = "benchmark_queries/ground_truth_cache_"
G = {"GPT": cache(B + "gpt-5.4-nano_sf100.json")}
for t in ("join_s0", "join_s1", "join_s2", "join_full"):
    G[t] = cache(B + f"hosted_vllm__qwen3-vl-4b_sf100_{t}.json")
pp = json.load(open("/path/to/work/experiments/join_pp.json")); multi = json.load(open("/path/to/work/experiments/join_pp_multi.json"))
def qerr(e, g): e, g = max(e, 1), max(g, 1); return max(e / g, g / e)
# which column per side LOTUS shows, per hash seed (parse_cols on the formatted LOTUS join string)
def shown(seed, s):
    code = ("import lotus.nl_expression as n,sys,json\ncols=n.parse_cols(sys.argv[1]);L=R=None\n"
            "for c in cols:\n    if ':left' in c: L=c\n    elif ':right' in c: R=c\nprint(json.dumps([L,R]))")
    return json.loads(subprocess.run([sys.executable, "-c", code, s], env={**os.environ, "PYTHONHASHSEED": str(seed)}, capture_output=True, text=True).stdout)
REF = re.compile(r"\{([A-Za-z0-9_]+)\.([A-Za-z0-9_]+)\}")
rows = []
for i in pp:
    q = qs[i]; aliases = [d.split()[-1] for d in q["datasets"]]
    lotus_str = REF.sub(lambda m: "{%s:%s}" % (m.group(2), "left" if m.group(1) == aliases[0] else "right"), q["filter"])
    r = dict(id=i, type=q["type"], cat=q["category"], multi=i in multi, **{k: G[k].get(i) for k in G})
    if i in multi:
        r["shown"] = {s: shown(s, lotus_str) for s in (0, 1, 2)}
    rows.append(r)
print(f"{'q':>3s} {'type':13s} {'cat':22s} {'GPT':>6s} {'4B s0':>6s} {'s1':>6s} {'s2':>6s} {'full':>6s}  shown cols (s0 | s1 | s2)")
for r in rows:
    sh = " | ".join("/".join(c.split(':')[0] for c in r["shown"][s]) for s in (0, 1, 2)) if r["multi"] else ""
    f = lambda v: f"{v:6d}" if isinstance(v, int) else f"{'-':>6s}"
    print(f"{r['id']:3d} {r['type']:13s} {','.join(r['cat']):22s} {f(r['GPT'])} {f(r['join_s0'])} {f(r['join_s1'])} {f(r['join_s2'])} {f(r['join_full'])}  {sh}")
def summ(name, pairs):
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    if not pairs: return
    qq = sorted(qerr(a, b) for a, b in pairs)
    print(f"  {name:44s} n={len(qq):2d}  |q| median {statistics.median(qq):.2f}  max {qq[-1]:.1f}")
print("\nCardinality disagreement (pairs of label sources):")
summ("GPT vs 4B s0, all 20 p x p joins", [(r["GPT"], r["join_s0"]) for r in rows])
summ("GPT vs 4B s0, single-column joins", [(r["GPT"], r["join_s0"]) for r in rows if not r["multi"]])
summ("GPT vs 4B s0, multi-column joins", [(r["GPT"], r["join_s0"]) for r in rows if r["multi"]])
for a, b in (("join_s0", "join_s1"), ("join_s0", "join_s2"), ("join_s1", "join_s2")):
    summ(f"4B {a} vs {b} (multi-column, same model)", [(r[a], r[b]) for r in rows if r["multi"]])
summ("4B full-context vs 4B s0 (multi-column)", [(r["join_full"], r["join_s0"]) for r in rows if r["multi"]])
summ("4B full-context vs GPT (multi-column)", [(r["join_full"], r["GPT"]) for r in rows if r["multi"]])
json.dump(rows, open(sys.argv[1], "w"), indent=1)
