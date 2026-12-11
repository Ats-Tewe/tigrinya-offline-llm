"""
One-off: find the raw source token(s) behind a specific segmentation
output, to determine whether an apparent character duplication is a
bug in the segmentation logic or genuine duplication already present
in the raw OCR text.

Usage:
    python scripts/check_raw_token.py <substring>
"""

import sys
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
SRC = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "telegram_s2" / "telegram_s2_training_ready.jsonl"


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/check_raw_token.py <substring>")
        return
    target = sys.argv[1]

    with open(SRC, encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            text = d.get("text", "")
            for tok in text.split():
                if target in tok:
                    print(f"line {line_no}: token = '{tok}'  (length {len(tok)})")


if __name__ == "__main__":
    main()
