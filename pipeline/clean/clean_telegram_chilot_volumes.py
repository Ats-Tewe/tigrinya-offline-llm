"""
Clean telegram_s2 Chilot Law Volumes 2-8 (continuation of Chilot_Laws)
=====================================================================
Confirmed: these 7 files are a continuation of the existing Chilot_Laws
volume series (volume_1_.txt already exists there). Official regional
government legal gazette (Negarit Gazette) -- not creative/copyrighted
work.

Confirmed real issues (direct read):
  - Heavy U+FFFD corruption
  - Word-merging (same known limitation, not auto-fixed)
  - Intentional bilingual (Tigrinya+Amharic) parallel publication --
    NOT scraping contamination. Chunk-level Amharic detection (same
    conservative detector proven on TGHAT) separates these correctly.
  - Latin-letter substitution within Ethiopic words (e.g. 'E' for
    'እ') -- likely a legacy pre-Unicode font/keyboard artifact from
    1990s-2000s Tigrinya word processing. No reliable fix exists
    (same risk class as word-segmentation); flagged as metadata only.

Output:
  data/cleaned/final/tigrinya/Chilot_Laws/telegram_volumes_2-8_training_ready.jsonl
"""

import re
import json
import hashlib
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
SRC_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "telegram_s2"
OUT_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "Chilot_Laws"
OUT_FILE = OUT_DIR / "telegram_volumes_2-8_training_ready.jsonl"

FILES = [
    "Cleaned_Volume_2_ 1994-1997 ዝወፁ_compressed.txt",
    "Cleaned_Volume_3_ 1998-99 ዝወፁ_compressed.txt",
    "Cleaned_Volume_4_ 2000-2001 ዝወፁ_compressed.txt",
    "Cleaned_Volume_5- 2002 ዝወፁ_compressed.txt",
    "Cleaned_Volume_6_2003 ዝወፁ_compressed.txt",
    "Cleaned_Volume_7_2004 ዝወፁ_compressed.txt",
    "Cleaned_Volume_8_2005 ዝወፁ_compressed.txt",
]

CHUNK_MIN, CHUNK_MAX = 150, 500
ETHIOPIC_RE = re.compile(r"[\u1200-\u137f\u1380-\u139f]")
AMHARIC_PREFIX_RE = re.compile(r'(?:^|\s)\u12e8[\u1200-\u137f]')
AMHARIC_COPULA_RE = re.compile(r'(?:^|\s)(?:\u1290\u12cd|\u1293\u1275|\u1293\u129b)(?=\s|$|[\u1362\u1363!?])')

def clean_text(t): return re.sub(r"\s+", " ", t).strip()

def remove_corrupted(t):
    return " ".join(w for w in t.split() if '\ufffd' not in w)

def is_mostly_ethiopic(t, r=0.5):
    if not t.strip(): return False
    ns = len(re.sub(r"\s", "", t))
    return ns > 0 and len(ETHIOPIC_RE.findall(t)) / ns >= r

def looks_amharic(t, min_words=5):
    words = t.split()
    if len(words) < min_words: return False
    return len(AMHARIC_PREFIX_RE.findall(t)) >= 2 and len(AMHARIC_COPULA_RE.findall(t)) >= 1

def count_latin_in_ethiopic_words(t):
    """Flags words that are MOSTLY Ethiopic but contain 1-2 stray Latin
    letters embedded within (e.g. 'ዘኽEሉ') -- legacy font/keyboard
    artifact, no reliable fix, metadata only."""
    count = 0
    for w in t.split():
        eth = len(ETHIOPIC_RE.findall(w))
        lat = len(re.findall(r'[A-Za-z]', w))
        if eth >= 2 and 0 < lat <= 2:
            count += 1
    return count

def chunk_text(t, mn=CHUNK_MIN, mx=CHUNK_MAX):
    sents = re.split(r'(?<=[.!?።])\s+', t)
    chunks, cur = [], ""
    for s in sents:
        if len(cur) + len(s) > mx and cur:
            if len(cur) >= mn: chunks.append(cur.strip())
            cur = s
        else:
            cur = (cur + " " + s).strip()
    if len(cur) >= mn: chunks.append(cur.strip())
    return chunks

def is_repetitive(t, thr=0.3):
    w = t.split()
    if len(w) < 8: return False
    grams = [" ".join(w[i:i+4]) for i in range(len(w)-4)]
    if not grams: return False
    c = Counter(grams)
    return sum(v-1 for v in c.values() if v > 1) / len(grams) > thr

def h(t): return hashlib.md5(re.sub(r"\s+", " ", t).strip().encode()).hexdigest()

def main():
    seen = set()
    stats = Counter()
    with open(OUT_FILE, "w", encoding="utf-8") as out:
        for fname in FILES:
            path = SRC_DIR / fname
            if not path.exists():
                print(f"[WARN] missing: {fname}")
                continue
            raw = path.read_text(encoding="utf-8")
            for chunk in chunk_text(clean_text(raw)):
                if '\ufffd' in chunk:
                    chunk = remove_corrupted(chunk)
                if len(chunk) < CHUNK_MIN or not is_mostly_ethiopic(chunk):
                    stats["short_or_nonethiopic"] += 1
                    continue
                if looks_amharic(chunk):
                    stats["amharic_excluded"] += 1
                    continue
                if is_repetitive(chunk):
                    stats["repetitive"] += 1
                    continue
                key = h(chunk)
                if key in seen:
                    stats["duplicate"] += 1
                    continue
                seen.add(key)
                rec = {
                    "text": chunk,
                    "source": f"telegram_s2:{fname}",
                    "latin_in_ethiopic_word_count": count_latin_in_ethiopic_words(chunk),
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["written"] += 1

    print(f"Written: {stats['written']:,}")
    print(f"Short/non-Ethiopic: {stats['short_or_nonethiopic']:,}")
    print(f"Amharic excluded: {stats['amharic_excluded']:,}")
    print(f"Repetitive: {stats['repetitive']:,}")
    print(f"Duplicate: {stats['duplicate']:,}")
    print(f"Output: {OUT_FILE}")

if __name__ == "__main__":
    main()
