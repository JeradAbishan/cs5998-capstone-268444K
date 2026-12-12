"""Rebuild data/validation.csv from data/data.json and data/predictions.csv.

The preprocessing notebook needs its companion release ZIP, which is not in this
repository. Query and scenario IDs are SHA-256 hashes of the source ID and question,
so each split row can be matched back to its source record exactly. The method is
checked by rebuilding the committed train.csv and test.csv byte for byte before
validation.csv is written.

    python scripts/rebuild_validation_split.py data
"""
import csv, hashlib, io, json, sys
from pathlib import Path

DATA = Path(sys.argv[1])
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()

# Parse data.json exactly as the notebook does (padded source IDs).
decoder, source = json.JSONDecoder(), {}
lines = (DATA / "data.json").read_bytes().decode("utf-8-sig").splitlines()
for line_no, text in enumerate(lines, 1):
    if line_no == 3741:
        text = text.replace('"given as hereinbefore provided"', r'\"given as hereinbefore provided\"')
    if line_no in (4477, 4479):
        text = text.removesuffix("Thinking")
    slot = 0
    while text.strip():
        text = text.lstrip()
        rec, end = decoder.raw_decode(text)
        slot += 1
        source[f"L{line_no:04d}.{slot}"] = rec
        text = text[end:]
assert len(source) == 4798

DOMAIN = {"marriage formation": "family", "servitudes": "property"}  # notebook output: validation family 48, property 52
pred = list(csv.DictReader((DATA / "predictions.csv").open(encoding="utf-8")))
known = {r["query_id"]: r for f in ("train.csv", "test.csv") for r in csv.DictReader((DATA / f).open(encoding="utf-8"))}

def rebuild(split):
    rows = []
    for p in (r for r in pred if r["split"] == split):
        hits = [sid for sid in source if "Q-" + sha(sid + ":" + p["question"])[:10] == p["query_id"]]
        assert len(hits) == 1, (p["query_id"], hits)
        sid = hits[0]
        assert p["scenario_id"] == "S-" + sha("scenario/" + sid)[:8]
        domain = known[p["query_id"]]["domain"] if split != "validation" else DOMAIN[p["topic"]]
        rows.append(dict(query_id=p["query_id"], question=p["question"], label=p["provisional_target"],
                         label_status="provisional_heuristic", empirical_label=None, source_id=sid,
                         scenario_id=p["scenario_id"], split=split, domain=domain, topic=p["topic"]))
    rows.sort(key=lambda r: r["query_id"])
    out = io.StringIO(newline="")
    w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\r\n")
    w.writeheader(); w.writerows(rows)
    return out.getvalue().encode("utf-8"), rows

for split in ("train", "test"):
    blob, _ = rebuild(split)
    same = blob == (DATA / f"{split}.csv").read_bytes()
    print(f"{split}.csv rebuilt byte-identical: {same}")
    assert same

blob, rows = rebuild("validation")
from collections import Counter
print("validation:", len(rows), Counter(r["label"] for r in rows), Counter(r["domain"] for r in rows),
      "scenarios", len({r["scenario_id"] for r in rows}))
(DATA / "validation.csv").write_bytes(blob)
print("wrote", DATA / "validation.csv", hashlib.sha256(blob).hexdigest())
