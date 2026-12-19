"""Review sheets: AI labels for every row, validated against a blinded human sample.

    citation_audit.csv               87 claims from the end-to-end answers     S / P / U
    gold_evidence_review.csv         200 gold answers (validation + test)      Y / P / N
    private/pdf_check_judgments.csv  121 pooled passages from the two PDFs     Y / P / N

Claude (Anthropic) labelled every row as an LLM judge following docs/labeling_guidelines.md; the
labels are in data/review/ai_labels/ and were committed before any human label was seen. The
student labelled a seeded random sample of 30 rows per sheet without seeing the AI labels, and
agreement between the two shows how far the AI labels can be trusted.

    python -m evals.review sample      # draw the sample; write the manifest and the student's workbook
    python -m evals.review collect [workbook]  # copy the student's marks, without document text, to a CSV
    python -m evals.review agreement   # AI vs student agreement (percent and Cohen's kappa)
    python -m evals.review rates       # citation support, gold validity and robustness, from the AI labels

The workbook quotes the uploaded PDFs, so it lives in the git-ignored data/review/private/.
`sample` and `collect` need openpyxl; the other commands use only the committed CSV files.
"""
import csv
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

SERVICE = Path(__file__).resolve().parents[1]
REVIEW = SERVICE.parent / "data" / "review"
AI = REVIEW / "ai_labels"
MANIFEST = REVIEW / "human_sample_manifest.csv"
WORKBOOK = REVIEW / "private" / "human_sample.xlsx"
HUMAN = REVIEW / "human_sample_labels.csv"
RESULTS = SERVICE / "evals" / "results" / "review"
SEED, PER_SHEET = 42, 30

SHEETS = {
    "citation": dict(path=REVIEW / "citation_audit.csv", key="audit_no", labels="SPU",
                     task="A · Citation check", prompt="Does Text 2 support the claim in Text 1?"),
    "gold": dict(path=REVIEW / "gold_evidence_review.csv", key="review_no", labels="YPN",
                 task="B · Answer-key check", prompt="Does Text 2 answer the question in Text 1?"),
    "pdf": dict(path=REVIEW / "private" / "pdf_check_judgments.csv", key="judge_no", labels="YPN",
                task="C · PDF passage check", prompt="Does the passage in Text 2 contain the answer to Text 1?"),
}
TO_COMMON = {"S": "Y", "P": "P", "U": "N", "Y": "Y", "N": "N"}  # citation S/P/U read on the Y/P/N scale


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ai_labels(sheet):
    """AI verdicts for one sheet, keyed by the sheet's row number; every row must be labelled once."""
    spec = SHEETS[sheet]
    rows = read(AI / f"{sheet}.csv")
    labels = {int(r[spec["key"]]): r["verdict"].strip().upper() for r in rows}
    expected = {int(r[spec["key"]]) for r in read(spec["path"])} if spec["path"].exists() else set(labels)
    bad = {k: v for k, v in labels.items() if v not in spec["labels"]}
    if len(labels) != len(rows) or bad or set(labels) != expected:
        sys.exit(f"{sheet}: AI labels incomplete or invalid (duplicates, bad values {bad}, "
                 f"missing {sorted(expected - set(labels))[:10]})")
    return labels


# ----------------------------------------------------------------- the human sample and workbook

def sample():
    if WORKBOOK.exists():
        sys.exit(f"{WORKBOOK} exists and may hold the student's marks; move it away to rebuild.")
    rng = random.Random(SEED)
    manifest, items = [], []
    for sheet, spec in SHEETS.items():
        rows = read(spec["path"])
        picked = rng.sample(rows, PER_SHEET)
        for r in picked:
            items.append((sheet, r))
    for n, (sheet, r) in enumerate(items, 1):
        manifest.append(dict(sample_no=n, sheet=sheet, row=r[SHEETS[sheet]["key"]], seed=SEED))
    write(MANIFEST, manifest)
    build_workbook(items)
    print(f"Sample of {len(items)} rows: {MANIFEST} and {WORKBOOK}")


def texts(sheet, r):
    if sheet == "citation":
        return r["claim"], r["cited_text"], f"Question asked: {r['question']}"
    if sheet == "gold":
        return r["question"], r["gold_answer"], f"This answer was written for: {r['gold_source_question']}"
    return r["question"], r["passage_text"], f"{r['document']}, {r['page']}"


def build_workbook(items):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    font, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    title = Font(name="Arial", size=14, bold=True)
    yellow = PatternFill("solid", fgColor="FFFF00")
    header_fill = PatternFill("solid", fgColor="D9D9D9")
    wrap = Alignment(wrap_text=True, vertical="top")
    thin = Side(style="thin", color="BFBFBF")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)

    wb = Workbook()
    guide = wb.active
    guide.title = "Instructions"
    guide.column_dimensions["A"].width = 120
    lines = [
        ("Your review sample: 90 rows (about 45 minutes)", title),
        ("", font),
        ("What to do", bold),
        ("1. Open the tab 'Your sample'. Only fill the two yellow columns: 'Your mark' and 'Note'.", font),
        ("2. For each row, read Text 1, then Text 2. 'Context' helps but is not what you judge.", font),
        ("3. Choose Y, P or N from the dropdown in 'Your mark'. Add a note only if you are unsure or something looks odd.", font),
        ("4. Judge only from the texts shown. You do not need legal knowledge, and please do not look anything up.", font),
        ("5. Please do not open any other review files until you finish, so your marks stay independent.", font),
        ("6. Save (Ctrl+S) as .xlsx in the same place, then tell Claude you are done.", font),
        ("", font),
        ("What the marks mean", bold),
        ("A · Citation check: Text 1 is one sentence from an AI-written answer; Text 2 is the passage it cites.", font),
        ("     Y = the passage says everything in the sentence.  P = it says part of it, but a detail is missing (a law's name, a number, a condition).  N = the passage does not say it.", font),
        ("B · Answer-key check: Text 1 is a test question; Text 2 is the answer our dataset says is correct.", font),
        ("     Y = the answer directly answers the question.  P = same topic, answers part of it.  N = it does not answer the question.", font),
        ("C · PDF passage check: Text 1 is a question about your PDFs; Text 2 is one passage the system found.", font),
        ("     Y = the passage contains the answer.  P = related and useful, but the specific answer is not in it.  N = not helpful.", font),
        ("If unsure between two marks, choose P and write a short note.", font),
        ("", font),
        ("Examples (not part of your sample)", bold),
        ("A · Text 1: 'A Muslim wife is entitled to Mahr, a dower paid or promised by the husband.'", font),
        ("     Text 2: '...the wife is entitled to Mahr (obligatory dower paid or promised by the husband) and may recover Kaikuli...'   ->  Y", font),
        ("B · Text 1: 'What property rights does a Muslim wife have on divorce?'", font),
        ("     Text 2: 'Muslim spouses keep separate property, and the wife is entitled to Mahr from the husband.'   ->  P (related, but says nothing specific about divorce)", font),
        ("C · Text 1: 'What is Kaikuli?'", font),
        ("     Text 2: a passage listing Thesawalamai property categories (Mudusam, Chidenam, Thediathetam)   ->  N", font),
    ]
    for i, (text, f) in enumerate(lines, 1):
        cell = guide.cell(row=i, column=1, value=text)
        cell.font, cell.alignment = f, Alignment(wrap_text=True, vertical="top")

    ws = wb.create_sheet("Your sample")
    headers = ["No.", "Task", "What to check", "Text 1", "Text 2 (the evidence)", "Context",
               "Your mark (Y/P/N)", "Note (optional)", "Ref"]
    widths = [5, 16, 22, 42, 85, 30, 11, 28, 11]
    for c, (h, w) in enumerate(zip(headers, widths), 1):
        cell = ws.cell(row=1, column=c, value=h)
        cell.font, cell.fill, cell.alignment, cell.border = bold, header_fill, wrap, box
        ws.column_dimensions[cell.column_letter].width = w
    marks = DataValidation(type="list", formula1='"Y,P,N"', allow_blank=True,
                           showErrorMessage=True, errorTitle="Use Y, P or N",
                           error="Please choose Y, P or N from the dropdown.")
    ws.add_data_validation(marks)
    for n, (sheet, r) in enumerate(items, 1):
        spec = SHEETS[sheet]
        t1, t2, context = (" ".join(t.split()) for t in texts(sheet, r))
        values = [n, spec["task"], spec["prompt"], t1, t2, context, None, None, f"{sheet}:{r[spec['key']]}"]
        row = n + 1
        for c, v in enumerate(values, 1):
            cell = ws.cell(row=row, column=c, value=v)
            cell.font, cell.alignment, cell.border = font, wrap, box
        for c in (7, 8):
            ws.cell(row=row, column=c).fill = yellow
        ws.cell(row=row, column=7).alignment = Alignment(horizontal="center", vertical="top")
        marks.add(ws.cell(row=row, column=7))
        lines_needed = max(math.ceil(len(t2) / 95), math.ceil(len(t1) / 46), math.ceil(len(context) / 32), 1)
        ws.row_dimensions[row].height = min(409, 13 * lines_needed + 6)
    ws.freeze_panes = "D2"
    wb.active = 0
    WORKBOOK.parent.mkdir(parents=True, exist_ok=True)
    wb.save(WORKBOOK)


def collect(path=None):
    """Copy the student's marks (and notes) out of the private workbook into a text-free CSV.

    `path` is the filled-in workbook if it was saved under another name; by default, the one `sample` wrote."""
    from openpyxl import load_workbook

    ws = load_workbook(Path(path) if path else WORKBOOK, read_only=True)["Your sample"]
    manifest = {int(m["sample_no"]): m for m in read(MANIFEST)}
    out = []
    for no, task, _, _, _, _, mark, note, ref in ws.iter_rows(min_row=2, values_only=True):
        if no is None:
            continue
        m = manifest[int(no)]
        if ref != f"{m['sheet']}:{m['row']}":
            sys.exit(f"Row {no}: workbook reference {ref} does not match the manifest")
        mark = (mark or "").strip().upper()[:1]
        if mark not in ("Y", "P", "N"):
            sys.exit(f"Row {no} ({task}): mark missing or not Y/P/N")
        out.append(dict(sample_no=no, sheet=m["sheet"], row=m["row"], human_mark=mark, note=(note or "").strip()))
    write(HUMAN, out)
    print(f"Collected {len(out)} marks into {HUMAN}")


# ----------------------------------------------------------------- agreement

def agreement():
    from sklearn.metrics import cohen_kappa_score

    human = read(HUMAN)
    report, pooled = {}, []
    for sheet in SHEETS:
        ai = ai_labels(sheet)
        pairs = [(TO_COMMON[ai[int(h["row"])]], h["human_mark"]) for h in human if h["sheet"] == sheet]
        pooled += pairs
        report[sheet] = summary(pairs, cohen_kappa_score)
    report["all"] = summary(pooled, cohen_kappa_score)
    report["note"] = ("Labels on the common Y/P/N scale (citation S->Y, U->N). Kappa corrects agreement for "
                      "chance; with skewed label shares it can be low even when agreement is high, so "
                      "both are reported. 'binary' merges P into Y (any support vs none).")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "agreement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def summary(pairs, kappa):
    ai, human = zip(*pairs)
    binary = [("N" if a == "N" else "Y", "N" if h == "N" else "Y") for a, h in pairs]
    safe = lambda f: round(float(f), 3) if not math.isnan(f) else None
    return dict(n=len(pairs),
                agreement=round(mean(a == h for a, h in pairs), 3),
                kappa=safe(kappa(ai, human, labels=["Y", "P", "N"])),
                weighted_kappa=safe(kappa(ai, human, labels=["Y", "P", "N"], weights="linear")),
                binary_agreement=round(mean(a == h for a, h in binary), 3),
                ai_counts=dict(Counter(ai)), human_counts=dict(Counter(human)),
                confusion={f"AI {a} / human {h}": n for (a, h), n in sorted(Counter(pairs).items())})


# ----------------------------------------------------------------- rates from the AI labels

def shares(values, labels):
    c = Counter(values)
    return {k: round(c[k] / len(values), 3) for k in labels} | {"n": len(values)}


def rates():
    from evals.adaptive import router_v2_routes
    from evals.retrieval_benchmark import ROUTES, load

    out = {}
    # Citation support, unblinded per system only now.
    labels = ai_labels("citation")
    audit = read(SHEETS["citation"]["path"])
    system = {k["answer_id"]: k["system"] for k in read(SERVICE / "evals" / "results" / "answers" / "audit_key.csv")}
    citation = {}
    for name in sorted(set(system.values())):
        claims = [r for r in audit if system[r["answer_id"]] == name]
        verdicts = [labels[int(r["audit_no"])] for r in claims]
        answers = {}
        for r in claims:
            answers.setdefault(r["answer_id"], []).append(labels[int(r["audit_no"])])
        citation[name] = dict(claims=shares(verdicts, "SPU"),
                              answers=len(answers),
                              answers_all_supported=round(mean(all(v == "S" for v in vs) for vs in answers.values()), 3),
                              answers_with_unsupported=round(mean(any(v == "U" for v in vs) for vs in answers.values()), 3))
    citation["all"] = dict(claims=shares(list(labels.values()), "SPU"))
    out["citation_support"] = citation

    # Gold validity, and whether the test comparison holds on questions whose gold answer is verified.
    gold_labels = ai_labels("gold")
    gold = read(SHEETS["gold"]["path"])
    out["gold_validity"] = {split: shares([gold_labels[int(r["review_no"])] for r in gold if r["split"] == split], "YPN")
                            for split in ("validation", "test")}
    verdict_by_query = {r["query_id"]: gold_labels[int(r["review_no"])] for r in gold}
    routes = router_v2_routes()
    robustness = {}
    for split in ("validation", "test"):
        rows = load(split)
        best = "Hybrid"  # best fixed strategy, chosen on validation
        def compare(subset):
            if not subset:
                return None
            v2 = mean(r[f"{routes[r['query_id']]}_ndcg"] for r in subset)
            fixed = {s: round(mean(r[f"{s}_ndcg"] for r in subset), 4) for s in ROUTES}
            return dict(questions=len(subset), router_v2=round(v2, 4), **fixed,
                        router_v2_loss_vs_hybrid=round(fixed[best] - v2, 4))
        robustness[split] = dict(all=compare(rows),
                                 gold_Y_only=compare([r for r in rows if verdict_by_query[r["query_id"]] == "Y"]),
                                 gold_Y_or_P=compare([r for r in rows if verdict_by_query[r["query_id"]] in "YP"]))
    out["robustness_to_gold_validity"] = robustness
    out["note"] = ("All rates use the AI labels (Claude as LLM judge, docs/labeling_guidelines.md); "
                   "see agreement.json for their agreement with the student's blinded sample.")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "rates.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    commands = {"sample": sample, "collect": collect, "agreement": agreement, "rates": rates}
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command not in commands:
        sys.exit(f"usage: python -m evals.review {{{'|'.join(commands)}}}")
    commands[command](*sys.argv[2:])
