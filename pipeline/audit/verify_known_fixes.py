"""
Verify specific known-bad words from the original bug report are now fixed.
=============================================================================
One-off check, not part of the production pipeline. Confirms whether the
exact problem words flagged at the start of this cleaning effort are:
  (a) absent from CLEANED_v2.jsonl in their corrupted form (good sign), and
  (b) present in their corrected form at a reasonable frequency (confirms
      the fix actually landed, not just that the corrupted form disappeared
      for unrelated reasons), or
  (c) present in EXCLUDED_v2.jsonl (means still unresolved -- expected for
      the harder cases, these should show up in the LLM-assist batch)

Usage:
    python scripts/verify_known_fixes.py
"""

import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
SRC_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "telegram_s2"
CLEANED = SRC_DIR / "telegram_s2_CLEANED_v2.jsonl"
EXCLUDED = SRC_DIR / "telegram_s2_excluded_unfixable_v2.jsonl"

# (corrupted_form, expected_correct_form) -- taken directly from the
# project owner's original bug report, copied verbatim. Escapes below
# were derived programmatically from the actual characters (ord() on
# copy-pasted text), never hand-typed -- two hand-transcription errors
# were caught in an earlier draft of this exact file and corrected
# before this version was written (worth noting as a live example of
# why this project's "never hand-type Ethiopic escapes either" caution
# is justified even for someone being careful).
TEST_CASES = [
    ("\u1245\u12f4\u121a", "\u1245\u12f5\u121a"),
    ("\u12dc\u12bc\u1290", "\u12dd\u12be\u1290"),
    ("\u12d2\u1207\u121d", "\u12d3\u1208\u121d"),
    ("\u12ad\u12b6\u12cd\u1295", "\u12ad\u12b8\u12cd\u1295"),
    ("\u12d7\u12ed\u1205\u1265", "\u12d8\u12ed\u1205\u1265"),
]

def load_word_freq(path):
    freq = Counter()
    if not path.exists():
        return freq
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            for tok in d.get("text", "").split():
                freq[tok.strip(".,!?")] += 1
    return freq

print("Loading CLEANED_v2.jsonl...")
cleaned_freq = load_word_freq(CLEANED)
print("Loading excluded_unfixable_v2.jsonl...")
excluded_freq = load_word_freq(EXCLUDED)
print(f"Done. {sum(cleaned_freq.values()):,} tokens in cleaned, {sum(excluded_freq.values()):,} in excluded.\n")

for bad, good in TEST_CASES:
    print(f"'{bad}':")
    print(f"    still in CLEANED (bad form)?    freq={cleaned_freq.get(bad, 0)}")
    print(f"    still in EXCLUDED (bad form)?   freq={excluded_freq.get(bad, 0)}")
    print(f"    corrected form '{good}' in CLEANED? freq={cleaned_freq.get(good, 0)}")
    print()
