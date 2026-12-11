"""
Split english_news_cleaned.jsonl back into per-source .txt files,
mirroring the Gutenberg_cleaned folder structure.

Output layout:
  data/cleaned/english/<Source>/<filename>.txt   (one file per article)

The source field in the JSONL is "SourceName:filename.txt", so we
just parse that to get the folder and filename.
"""

import json
from pathlib import Path

ROOT     = Path(__file__).parent.parent
IN_FILE  = ROOT / "data" / "cleaned" / "english" / "english_news_cleaned.jsonl"
OUT_DIR  = ROOT / "data" / "cleaned" / "english"

counts = {}

with open(IN_FILE, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)

        source_field = rec.get("source", "")
        if ":" in source_field:
            source, filename = source_field.split(":", 1)
        else:
            source, filename = "unknown", source_field

        folder = OUT_DIR / source
        folder.mkdir(parents=True, exist_ok=True)

        out_path = folder / filename
        out_path.write_text(rec["text"], encoding="utf-8")

        counts[source] = counts.get(source, 0) + 1

print("Done. Files written:")
for src, n in sorted(counts.items()):
    print(f"  {src:15s}  {n:5,} files  →  {OUT_DIR / src}")
print(f"\nTotal: {sum(counts.values()):,} files")
