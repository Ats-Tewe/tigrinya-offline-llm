"""
Strict Amharic Removal - 6 Bilingual Proclamation Files
=====================================================================
Confirmed: paragraph-level Tigrinya/Amharic alternation (whole
paragraphs switch language, not word-mixed). Filters at PARAGRAPH
level (stronger signal than chunk-level) using the same proven
Amharic detector, before reflow/chunking -- more reliable for a
"remove everything" requirement than filtering after chunking.

FIXED: the broader marker list previously had corrupted characters
from hand-embedding Ethiopic text in a tool call (documented,
reproducible risk in this project). Now uses \\uXXXX escape sequences
exclusively, computed and verified programmatically before deployment.

Output:
  data/cleaned/final/tigrinya/telegram_s2/<name>_no_amharic.jsonl
"""

import re
import json
import hashlib
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
SRC_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "telegram_s2"

FILES = [
    "Cleaned_312_ዝተመሓየሸ_ኣዋጅ_ኣወሃህባ_ፍቃድ_ጥብቅና፣_ምዝገባን_ምሕደራን_ጠበቓታት_ብሄራዊ_ክልላዊ_መንግስቲ.txt",
    "Cleaned_314ዝተመሓየሸ_ኣዋጅ_ሰራሕተኛ_መንግስቲ_ብሄራዊ_ክልላዊ_መንግስቲ_ትግራይ.txt",
    "Cleaned_326_ዝተመሓየሸ_ኣዋጅ_ኣወሃህባ_ፍቓድ_ጥብቅና፣_ምዝገባን_ምሕደራን_ጠበቓታት_ብሄራዊ_ክልላዊ_መንግስቲ.txt",
    "Cleaned_327_ምዝገባን_ምሕደራን_ማሕበራትን_ትካላት_ግብረ_ሰናይን_ብሄራዊ_ክልላዊ_መንግስቲ_ትግራይ.txt",
    "Cleaned_2012»_337_ወረዳታት_ብሄራዊ_ክልላዊ_መንግስቲ_ትግራይ_ዳግም_ንምጥያሽ_ዝወፀ_ኣዋጅ.txt",
    "Cleaned_2012»_338_ኣወዳድባን_ስልጣንን_ተግባርን_ከተማታት_ትግራይ_ዝወፀ_ኣዋጅ_2012.txt",
]

CHUNK_MIN, CHUNK_MAX = 150, 500
ETHIOPIC_RE = re.compile(r"[\u1200-\u137f\u1380-\u139f]")
AMHARIC_PREFIX_RE = re.compile(r'(?:^|\s)\u12e8[\u1200-\u137f]')
AMHARIC_COPULA_RE = re.compile(r'(?:^|\s)(?:\u1290\u12cd|\u1293\u1275|\u1293\u129b)(?=\s|$|[\u1362\u1363!?])')
AMHARIC_SUBJUNCTIVE_RE = re.compile(r'(?:^|\s)\u12a5\u1295\u12f5[\u1200-\u137f]')
AMHARIC_EXTRA_MARKERS = ['\u12a5\u1293', '\u130d\u1295', '\u12a0\u1208\u1260\u1275', '\u12a0\u1208\u12cd',
                         '\u1293\u1278\u12cd', '\u130b\u122d', '\u12cd\u1235\u1325', '\u12a8\u1206\u1290',
                         '\u12e8\u121a\u120d', '\u1270\u1328\u121d\u122e\u1260\u1273\u120d', '\u1206\u1296']

def looks_amharic_paragraph(t, min_words=8):
    """Applied at PARAGRAPH level (much stronger signal than a short
    chunk). CONFIRMED via direct testing: the original narrow signal
    set (single 'ye-' prefix + specific copula list) missed a real
    Amharic paragraph in production. Now also checks a broader set of
    distinctive Amharic function words/morphemes, confirmed via direct
    testing to score 0 on real Tigrinya text and 4+ on real Amharic
    text from the same document pair."""
    words = t.split()
    if len(words) < min_words:
        return False
    prefix_hits = len(AMHARIC_PREFIX_RE.findall(t))
    copula_hits = len(AMHARIC_COPULA_RE.findall(t)) + len(AMHARIC_SUBJUNCTIVE_RE.findall(t))
    extra_hits = sum(t.count(m) for m in AMHARIC_EXTRA_MARKERS)
    return (prefix_hits >= 2 and copula_hits >= 1) or extra_hits >= 2

def is_mostly_ethiopic(t, r=0.5):
    if not t.strip(): return False
    ns = len(re.sub(r"\s", "", t))
    return ns > 0 and len(ETHIOPIC_RE.findall(t)) / ns >= r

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

def h(t): return hashlib.md5(re.sub(r"\s+", " ", t).strip().encode()).hexdigest()

def process_file(fname):
    path = SRC_DIR / fname
    if not path.exists():
        print(f"[WARN] missing: {fname}")
        return
    raw = path.read_text(encoding="utf-8")
    paragraphs = [p for p in raw.split("\n\n") if p.strip()]

    kept_paragraphs = []
    amharic_dropped = 0
    for para in paragraphs:
        para = re.sub(r"\s+", " ", para).strip()
        if looks_amharic_paragraph(para):
            amharic_dropped += 1
            continue
        kept_paragraphs.append(para)

    out_stem = Path(fname).stem
    out_file = SRC_DIR / f"{out_stem}_no_amharic.jsonl"
    seen = set()
    written = 0
    with open(out_file, "w", encoding="utf-8") as out:
        for para in kept_paragraphs:
            for chunk in chunk_text(para):
                if not is_mostly_ethiopic(chunk):
                    continue
                key = h(chunk)
                if key in seen:
                    continue
                seen.add(key)
                out.write(json.dumps({"text": chunk, "source": f"telegram_s2:{fname}"}, ensure_ascii=False) + "\n")
                written += 1

    print(f"{fname}: {len(paragraphs)} paragraphs, {amharic_dropped} Amharic dropped, {written} chunks written -> {out_file.name}")

def main():
    for fname in FILES:
        process_file(fname)

if __name__ == "__main__":
    main()
