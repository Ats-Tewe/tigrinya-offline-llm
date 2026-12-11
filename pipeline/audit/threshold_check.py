import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUTPUT_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "MMLU_Pro_synthetic"

records = []
for fname in ["train.jsonl", "quarantine.jsonl"]:
    path = OUTPUT_DIR / fname
    if not path.exists():
        continue
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("split") == "category_check":
                records.append(r)

print(f"Loaded {len(records)} category_check records with stored scores\n")

for threshold in [0.45, 0.50, 0.55, 0.60, 0.65]:
    accepted = 0
    for r in records:
        scores = r["roundtrip_scores"]
        all_scores = [scores["question_score"]] + scores["option_scores"]
        if all(s >= threshold for s in all_scores):
            accepted += 1
    rate = accepted / len(records) * 100 if records else 0
    print(f"Threshold {threshold}: {accepted}/{len(records)} accepted ({rate:.1f}%)")
