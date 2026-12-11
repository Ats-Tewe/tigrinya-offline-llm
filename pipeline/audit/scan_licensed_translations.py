"""
Scan GoodTigrignaBooks_s2 for Licensed-Translation Provenance Signals
=====================================================================
Diagnostic-only, does not modify any files. Checks every file in this
folder for the same "translated with publisher permission" signal
pattern confirmed present in one real file (Cleaned_barberpole.txt) --
an explicit acknowledgments passage thanking a named publisher for
permission to translate and distribute the book.

Reports ONLY which files match, not their content -- this project
avoids reproducing potentially-copyrighted material, so this scanner
is built to flag files for human review, not to display or extract
their text.

Usage:
    python scripts/scan_licensed_translations.py
"""

import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
FOLDER = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "GoodTigrignaBooks_s2"

# Already-excluded for other confirmed reasons (severe OCR garbage,
# leftover test artifact) -- not relevant to this scan either way
ALREADY_EXCLUDED = ["Cleaned_eng-tig-ital-1", "Cleaned_statue_SEGMENTED_TEST"]

TRANSLATION_SIGNALS = ['ምትርጓም', 'ተርጒመ', 'ተርጒሙ', 'ትርጉም ናይዛ']
PERMISSION_SIGNALS = ['ፓብሊሽርስ', 'ፐብሊሸርስ', 'ስለ ዝፈቀዱለይ']


def looks_like_licensed_translation(text: str) -> bool:
    """REFINED: the original version included a bare 'ፍቓድ' signal,
    which is genuinely ambiguous in Tigrinya -- it means both
    'permission' and 'God's will,' the latter an extremely common
    phrase in ordinary religious/devotional content unrelated to any
    publisher licensing. CONFIRMED via direct testing that this caused
    a real false positive on ordinary religious text discussing 'God's
    will' with no actual publisher context at all. Now relies only on
    signals specific enough to reliably indicate genuine
    publisher-permission language: the transliterated loanword
    'Publishers,' and the fuller phrase 'because they granted me
    permission' (far less likely to appear in an unrelated religious
    sense than the bare word alone)."""
    has_translation = any(sig in text for sig in TRANSLATION_SIGNALS)
    has_permission = any(sig in text for sig in PERMISSION_SIGNALS)
    return has_translation and has_permission


def main():
    txt_files = sorted(FOLDER.glob("*.txt"))
    txt_files = [f for f in txt_files if f.stem not in ALREADY_EXCLUDED]

    flagged = []
    clean = []

    for txt_file in txt_files:
        try:
            with open(txt_file, "r", encoding="utf-8") as f:
                text = f.read()
        except Exception as e:
            print(f"  [WARN] Could not read {txt_file.name}: {e}")
            continue

        if looks_like_licensed_translation(text):
            flagged.append(txt_file.name)
        else:
            clean.append(txt_file.name)

    print(f"Scanned {len(txt_files)} files (already-excluded files not re-checked)\n")
    print(f"FLAGGED -- show signals of being a licensed translation ({len(flagged)}):")
    for name in flagged:
        print(f"  {name}")

    print(f"\nNo signal found ({len(clean)}):")
    for name in clean:
        print(f"  {name}")

    print(f"\nNote: this is a conservative, evidence-based signal check, not a")
    print(f"guarantee. Absence of a match doesn't confirm a file is definitely")
    print(f"unproblematic -- it means this specific acknowledgments-style pattern")
    print(f"wasn't found. Worth a human skim of the 'flagged' list's actual files")
    print(f"before deciding, and worth spot-checking a few 'no signal' files too")
    print(f"if you want higher confidence.")


if __name__ == "__main__":
    main()
