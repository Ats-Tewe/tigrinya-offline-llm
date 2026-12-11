"""
Export MMLU-Pro into the Project's Organized Data Folder
=====================================================================
Pulls TIGER-Lab/MMLU-Pro out of the Hugging Face cache (where
load_dataset() stores it by default) and exports a clean, flat JSONL
copy into this project's organized data structure -- matching the
non-destructive export convention already established for every other
dataset (Script 38 / PROJECT_LOG Part IV Section 12.7).

Placed under a new 'English_Source_For_Translation' category rather
than under Tigrinya or Amharic, since this is untranslated English
source material at this stage, not yet a Tigrinya/Amharic dataset --
it becomes Tigrinya content only after translate_mmlu_pro.py runs.

Output:
  data/Downloaded Datasets/English_Source_For_Translation/MMLU_Pro/test.jsonl
  data/Downloaded Datasets/English_Source_For_Translation/MMLU_Pro/validation.jsonl

Usage:
    python scripts/export_mmlu_pro.py
"""

import os
os.environ["HF_HUB_DISABLE_XET"] = "1"

import json
from pathlib import Path
from datasets import load_dataset

ROOT = Path(__file__).parent.parent
OUTPUT_DIR = ROOT / "data" / "Downloaded Datasets" / "English_Source_For_Translation" / "MMLU_Pro"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def export_split(split_name: str):
    print(f"Loading '{split_name}' split...")
    ds = load_dataset("TIGER-Lab/MMLU-Pro", "default", split=split_name)
    out_path = OUTPUT_DIR / f"{split_name}.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for row in ds:
            f.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
    print(f"  Exported {len(ds)} rows -> {out_path}")


def main():
    export_split("test")
    export_split("validation")
    print(f"\nDone. Dataset now available at:\n  {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
