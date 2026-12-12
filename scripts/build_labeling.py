"""Build a blind labeling workbook from rows where the local model and GPT disagree (SF1000 filters).

Picks rows where GPT run B (SF1000 parquet) and GPT run C (SF10000 parquet on SF1000 rows) agree with each
other but the local model disagrees, plus a few control rows where all three agree. Image queries are skipped.
Usage (from SemCEB dir): python build_labeling.py <out.xlsx> <key.json>
"""
import json, random, re, sys
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.comments import Comment
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(usecwd=True))
from semceb.benchmark.benchmark import BenchmarkRunner

out_xlsx, out_key = sys.argv[1], sys.argv[2]
PER_QUERY, CONTROL, MAXLEN = 4, 30, 6000
random.seed(541)
runner = BenchmarkRunner(algorithms=[], default_ground_truth_model_name="x", default_ground_truth_system_prompt="x",
                         scale_factor=1000, join_scale_factor=10, categories=[],
                         types=["Simple Base-Table Predicate", "Complex Base-Table Predicate"])
specs = [q for q in runner.queries_specs if runner._query_matches_selection(q)]
data = runner._load_required_datasets(specs, 1000)
qs = {q["id"]: q for q in map(json.loads, open("benchmark_queries/queries.jsonl"))}
PH = re.compile(r"\{(?:\w+\.)?(\w+)\}")

def keyset(df, cols):
    return set(map(tuple, df[cols].astype(str).values))

disagree, control = [], []
for spec in specs:
    q = qs[spec.id]
    cols_used = PH.findall(q["filter"])
    if any("image" in c for c in cols_used):
        continue
    table = spec.datasets[0].table_ref
    df = data[table]
    L = pd.read_parquet(f"results/raw/query_results/hosted_vllm__qwen3-vl-4b_sf1000_q{spec.id}.parquet")
    B = pd.read_parquet(f"results/raw/query_results/gpt-5.4-nano_sf1000_q{spec.id}.parquet")
    C = pd.read_parquet(f"results/raw/query_results/gpt-5.4-nano_sf10000_q{spec.id}.parquet")
    idc = list(B.columns)
    df_keys = list(map(tuple, df[idc].astype(str).values))
    sl, sb, sc = keyset(L, idc), keyset(B, idc), keyset(C, idc)
    pos = {k: i for i, k in enumerate(df_keys)}
    cand, agree = [], []
    for k, i in pos.items():
        l, b, c = k in sl, k in sb, k in sc
        if b == c and l != b:
            cand.append((k, i, l, b))
        elif l == b == c:
            agree.append((k, i, l, b))
    random.shuffle(cand)
    # balance the two disagreement directions where possible
    fp = [x for x in cand if x[2] and not x[3]][: PER_QUERY // 2]
    fn = [x for x in cand if not x[2] and x[3]][: PER_QUERY // 2]
    pick = fp + fn
    rest = [x for x in cand if x not in pick]
    pick += rest[: PER_QUERY - len(pick)]
    for x in pick:
        disagree.append((spec.id, x))
    if agree:
        control.append((spec.id, random.choice(agree)))
random.shuffle(control)
items = disagree + control[:CONTROL]
random.shuffle(items)

def claim(qid, row):
    txt = PH.sub(lambda m: str(row[m.group(1)]), qs[qid]["filter"])
    return txt if len(txt) <= MAXLEN else txt[:MAXLEN] + " …[kısaltıldı]"

wb = Workbook()
ws = wb.active; ws.title = "Etiketle"
arial = Font(name="Arial", size=10); bold = Font(name="Arial", size=10, bold=True)
yellow = PatternFill("solid", start_color="FFFF00")
ws["A1"] = "Her satırdaki iddiayı okuyun ve D sütununa (sarı) True / False / Belirsiz yazın (açılır listeden seçilebilir). E sütunu isteğe bağlı not. Modellerin cevapları gizli; 2. satır örnektir, sayılmaz."
ws["A1"].font = bold; ws.merge_cells("A1:E1"); ws["A1"].alignment = Alignment(wrap_text=True)
ws.row_dimensions[1].height = 32
headers = ["item_id", "sorgu_id", "kategori", "etiketiniz (True/False/Belirsiz)", "not", "iddia ve bağlam (modelin gördüğü metin)"]
# put the long text last so the label column stays visible
for j, h in enumerate(headers, 1):
    c = ws.cell(row=2, column=j, value=h); c.font = bold
example = ["örnek", 9, "ordinal", "False", "özelliklerde ağırlık yazmıyor",
           "The package weight is less than one pound: ['Durable steel', 'Size: 12 x 8 in'] (ÖRNEK SATIR, sayılmaz)"]
for j, v in enumerate(example, 1):
    c = ws.cell(row=3, column=j, value=v); c.font = Font(name="Arial", size=10, italic=True, color="808080")
dv = DataValidation(type="list", formula1='"True,False,Belirsiz"', allow_blank=True)
ws.add_data_validation(dv)
key = []
for n, (qid, (k, i, l, b)) in enumerate(items, 1):
    r = 3 + n
    row = data[[s for s in specs if s.id == qid][0].datasets[0].table_ref].iloc[i]
    vals = [n, qid, ", ".join(qs[qid]["category"]), None, None, claim(qid, row)]
    for j, v in enumerate(vals, 1):
        c = ws.cell(row=r, column=j, value=v); c.font = arial; c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.cell(row=r, column=4).fill = yellow
    dv.add(f"D{r}")
    key.append(dict(item_id=n, query_id=qid, row_key=list(k), local=l, gpt=b, kind="control" if l == b else "disagree"))
for col, w in zip("ABCDEF", (8, 9, 18, 16, 28, 120)):
    ws.column_dimensions[col].width = w
ws.freeze_panes = "A4"
last = 3 + len(items)

# hidden answer key + summary formulas
ks = wb.create_sheet("Anahtar")
ks.append(["item_id", "yerel_model", "gpt"])
for kk in key:
    ks.append([kk["item_id"], str(kk["local"]), str(kk["gpt"])])
ks.sheet_state = "hidden"
ss = wb.create_sheet("Özet")
rng_lab, rng_loc, rng_gpt = f"Etiketle!$D$4:$D${last}", f"Anahtar!$B$2:$B${len(key)+1}", f"Anahtar!$C$2:$C${len(key)+1}"
rows = [
    ("Toplam satır", f"=COUNTA(Etiketle!$A$4:$A${last})"),
    ("Etiketlenen (True/False)", f'=COUNTIF({rng_lab},"True")+COUNTIF({rng_lab},"False")'),
    ("Belirsiz", f'=COUNTIF({rng_lab},"Belirsiz")'),
    ("Yerel model sizinle aynı", f'=SUMPRODUCT((({rng_lab}="True")+({rng_lab}="False"))*(UPPER({rng_lab})=UPPER({rng_loc})))'),
    ("GPT sizinle aynı", f'=SUMPRODUCT((({rng_lab}="True")+({rng_lab}="False"))*(UPPER({rng_lab})=UPPER({rng_gpt})))'),
    ("Yerel model doğruluğu", "=IF(B3=0,0,B5/B3)"),
    ("GPT doğruluğu", "=IF(B3=0,0,B6/B3)"),
]
ss["A1"] = "Özet: etiketledikçe otomatik güncellenir (cevap anahtarı gizli 'Anahtar' sayfasında)"; ss["A1"].font = bold
for i, (a, f) in enumerate(rows, 2):
    ss.cell(row=i, column=1, value=a).font = arial
    c = ss.cell(row=i, column=2, value=f); c.font = arial
    if "doğruluğu" in a:
        c.number_format = "0.0%"
ss["A10"] = (f"Not: {len(disagree)} satırda yerel model ile GPT ayrışıyor (GPT'nin iki çalışması kendi arasında aynı); "
             f"{min(CONTROL, len(control))} kontrol satırında üçü de aynı. Görsel içeren sorgular dahil değil. SF1000, seed 541.")
ss["A10"].font = Font(name="Arial", size=9, italic=True)
ss.column_dimensions["A"].width = 30; ss.column_dimensions["B"].width = 12
wb.save(out_xlsx)
json.dump(key, open(out_key, "w"), indent=1)
print(f"{len(items)} rows ({len(disagree)} disagreements, {min(CONTROL, len(control))} controls) -> {out_xlsx}")
from collections import Counter
print("disagreement direction (local True / GPT True):", Counter("local+" if x[1][2] else "gpt+" for x in disagree))
