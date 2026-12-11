"""
clean_tigray_genocide.py — quality-filter TigrayGenocide_synthetic for CPT
=============================================================================
Prepares `tigray_genocide_training_ready.jsonl` (10,871 records, 1.4 M chars)
for inclusion in the CPT Stage 1 TRANSLATED pile.

WHY THIS SOURCE NEEDED A DEDICATED SCRIPT
─────────────────────────────────────────
Script 54 cannot do this job. Its core gate is LaBSE margin scoring between a
source sentence and its translation, and while this source *does* retain
`english_original`, the defects here are not semantic-drift defects — they are
OCR artefacts in the source document that survived translation as literal
garbage strings in the Tigrinya output. A semantic scorer does not see them:
consistently-garbled input round-trips to consistently-garbled output and
scores well.

WHAT IS ACTUALLY WRONG WITH IT (measured, not assumed)
──────────────────────────────────────────────────────
An initial reading of record #1 suggested pervasive OCR corruption. That was
wrong — a single unrepresentative sample. Measured across all 10,871 records:

    roundtrip_score   min 0.554  p10 0.815  median 0.923  p90 0.972
    English-side OCR-garbage token rate:  median 0.000, p90 0.037, p99 0.120
    records with >10% garbage tokens:  165  (1.5%)

The corpus is predominantly clean. The real defects are concentrated and
specific:

 1. TABLE-OF-CONTENTS AND PAGE FURNITURE. Dot-leader lines from the PDF's
    contents pages were OCR'd into runs like "«00... eee 242" and translated
    verbatim, so the Tigrinya carries strings such as
    "cece esseeeeeeeeeeeeeeeeseeees 248". These are not text in any language.
 2. LATIN GARBAGE RUNS surviving into the Tigrinya field.
 3. REPLACEMENT AND QUERY ARTEFACTS ("??", U+FFFD) mid-sentence.
 4. VERY SHORT FRAGMENTS (minimum length 11 characters) — heading scraps.

FILTER ORDER is cheapest-first so the expensive checks see fewer records.
Every rejection is counted and written to a rejects file with its reason, so
the yield is auditable and the per-reason rates are reportable.

Originals are never modified. Output is a new file.

Usage
─────
    python scripts/clean_tigray_genocide.py --diagnostic
    python scripts/clean_tigray_genocide.py --run
"""

import os
import re
import sys
import json
import hashlib
import argparse
import importlib.util
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DEFAULT_SRC = os.path.join(ROOT, "data", "consolidated", "ALL_TRAINING_READY",
                           "tigrinya", "TigrayGenocide_synthetic",
                           "tigray_genocide_training_ready.jsonl")
DEFAULT_OUT = os.path.join(ROOT, "data", "consolidated", "ALL_TRAINING_READY",
                           "tigrinya", "TigrayGenocide_synthetic",
                           "tigray_genocide_CLEANED.jsonl")

MIN_CHARS          = 40      # below this it is a heading scrap, not prose
MIN_ETHIOPIC       = 0.70
MIN_ROUNDTRIP      = 0.75    # p10 is 0.815; this keeps the lower shoulder
MAX_EN_GARBAGE     = 0.10    # English-side OCR-garbage token rate
MAX_DOT_RUN        = 3       # "..." dot-leader signature

# LATIN RUNS: acronyms are content, OCR sludge is not — and a naive length cap
# cannot tell them apart. Measured on this corpus, the top Latin runs are:
#     endf 493 | citg 416 | survey 248 | damage 178 | sgbv 110 | tvet 44
# ENDF (Ethiopian National Defense Force) and CITG (Commission of Inquiry on
# Tigray Genocide) are the two central named entities in the entire source.
# A blanket "reject any run of 4+ Latin letters" discarded 2,216 records (20%),
# gutting the corpus of precisely its subject matter.
#
# The real garbage looks like this, from OCR'd contents-page dot leaders:
#     "ceccccccsecccccsssssssessessesssesssssssssssecccccsssseeeee"
# It is long and has almost no character variety. Real words and acronyms are
# short, or varied, or both. Two discriminators, no word list required:
#     (a) long AND low-variety      -> garbage
#     (b) 2 or fewer distinct chars -> garbage  ("cece", "eeee")
GARBAGE_MIN_LEN    = 12      # (a) only applies above this length
GARBAGE_MAX_VARIETY = 0.35   # (a) unique chars / length below this is sludge
GARBAGE_MAX_UNIQUE = 2       # (b) runs built from <=2 distinct letters

_LATIN_RUN = re.compile(r"[A-Za-z]{4,}")
_DOT_RUN   = re.compile(r"\.{%d,}" % MAX_DOT_RUN)


def latin_garbage(text):
    """Return the first OCR-sludge Latin run found, or None. Acronyms pass."""
    for run in _LATIN_RUN.findall(text):
        u = len(set(run.lower()))
        if len(run) >= 4 and u <= GARBAGE_MAX_UNIQUE:
            return run
        if len(run) > GARBAGE_MIN_LEN and u / len(run) < GARBAGE_MAX_VARIETY:
            return run
    return None
_QUERY_RUN = re.compile(r"\?{2,}")
_TOC_TAIL  = re.compile(r"\d{1,4}\s*$")


def load_gen_module(path):
    spec = importlib.util.spec_from_file_location("gen55", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_ETH_LETTER = re.compile(r"[ሀ-፿ᎀ-᎟]")
_LAT_LETTER = re.compile(r"[A-Za-z]")


def script_ratio(text):
    """Ethiopic share of LETTERS only — digits and punctuation excluded.

    The project's standard ethiopic_ratio() divides by all characters, which
    penalises legitimate Tigrinya prose that quotes figures. Measured on this
    source, a sentence such as "... ENDF (2.27 million USD), EDF (1.75 ...)"
    scores 0.600 on the all-character metric and is rejected, despite being
    ordinary prose with two acronyms and some numerals.

    Restricting the denominator to letters keeps that sentence (0.78) while
    still rejecting the statistical tables and contents pages this filter is
    aimed at, which have few Ethiopic letters relative to Latin ones.
    """
    e = len(_ETH_LETTER.findall(text))
    l = len(_LAT_LETTER.findall(text))
    if e + l == 0:
        return 0.0
    return e / (e + l)


def en_garbage_rate(s):
    """Fraction of whitespace tokens in the English source that look OCR-broken."""
    toks = re.findall(r"\S+", s or "")
    if not toks:
        return 1.0
    bad = 0
    for t in toks:
        core = re.sub(r"^[^\w]+|[^\w]+$", "", t)
        if not core:
            continue
        if re.search(r"[a-z][A-Z]", core):                       # WEsdt
            bad += 1
        elif re.search(r"\d", core) and re.search(r"[A-Za-z]", core):
            bad += 1
        elif len(core) > 2 and core.isupper() and not core.isalpha():
            bad += 1
        elif re.search(r"[^\x00-\x7f]", core):
            bad += 1
    return bad / len(toks)


def clean(args):
    m55 = load_gen_module(args.gen_script)
    drift = m55.AMHARIC_ONLY
    print(f"[init] filters imported from generate_sft.py: {len(drift)} drift tokens")

    rows = []
    with open(args.src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    print(f"[read] {len(rows):,} records from {os.path.basename(args.src)}")

    kept, rejected, rej = [], [], Counter()
    seen = set()

    for r in rows:
        text = (r.get("text") or "").strip()
        en = r.get("english_original") or ""

        if len(text) < MIN_CHARS:
            rej["too_short"] += 1
            rejected.append({"reason": "too_short", "text": text[:120]}); continue

        key = hashlib.md5(text.encode("utf-8")).hexdigest()
        if key in seen:
            rej["duplicate"] += 1
            rejected.append({"reason": "duplicate", "text": text[:120]}); continue

        # dot-leader / contents-page signature
        if _DOT_RUN.search(text):
            rej["dot_leader_toc"] += 1
            rejected.append({"reason": "dot_leader_toc", "text": text[:120]}); continue

        # Latin OCR sludge surviving translation — acronyms deliberately kept
        sludge = latin_garbage(text)
        if sludge:
            rej["latin_ocr_sludge"] += 1
            rejected.append({"reason": "latin_ocr_sludge", "match": sludge[:40],
                             "text": text[:120]}); continue

        if _QUERY_RUN.search(text) or "�" in text:
            rej["replacement_artefact"] += 1
            rejected.append({"reason": "replacement_artefact", "text": text[:120]}); continue

        # bare heading + page number, no sentence content
        if len(text.split()) < 8 and _TOC_TAIL.search(text):
            rej["heading_fragment"] += 1
            rejected.append({"reason": "heading_fragment", "text": text[:120]}); continue

        eth = script_ratio(text)
        if eth < MIN_ETHIOPIC:
            rej["low_ethiopic_letters"] += 1
            rejected.append({"reason": "low_ethiopic_letters", "eth": round(eth, 3),
                             "text": text[:120]}); continue
        # a record can be letter-dominated by Ethiopic yet still be a data row;
        # require that actual prose is present, not just numerals with a caption
        if len(_ETH_LETTER.findall(text)) < 30:
            rej["insufficient_prose"] += 1
            rejected.append({"reason": "insufficient_prose", "text": text[:120]})
            continue

        rs = r.get("roundtrip_score")
        if rs is not None and float(rs) < MIN_ROUNDTRIP:
            rej["low_roundtrip"] += 1
            rejected.append({"reason": "low_roundtrip", "rs": rs,
                             "text": text[:120]}); continue

        g = en_garbage_rate(en)
        if g > MAX_EN_GARBAGE:
            rej["english_source_ocr_garbage"] += 1
            rejected.append({"reason": "english_source_ocr_garbage",
                             "garbage_rate": round(g, 3), "en": en[:120]}); continue

        if any(t in drift for t in text.split()):
            rej["amharic_drift"] += 1
            rejected.append({"reason": "amharic_drift", "text": text[:120]}); continue

        seen.add(key)
        kept.append({
            "text": text,
            "source": "TigrayGenocide_synthetic",
            "provenance": "machine_translated",
            "roundtrip_score": rs,
            "en_garbage_rate": round(g, 4),
            "ethiopic_ratio": round(eth, 4),
        })

    if not args.diagnostic:
        with open(args.out, "w", encoding="utf-8") as f:
            for k in kept:
                f.write(json.dumps(k, ensure_ascii=False) + "\n")
        rp = args.out.replace(".jsonl", "_rejected.jsonl")
        with open(rp, "w", encoding="utf-8") as f:
            for k in rejected:
                f.write(json.dumps(k, ensure_ascii=False) + "\n")

    chars_in = sum(len(r.get("text") or "") for r in rows)
    chars_out = sum(len(k["text"]) for k in kept)
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  read        : {len(rows):,} records, {chars_in/1e6:.2f} M chars")
    print(f"  kept        : {len(kept):,} records ({100*len(kept)/len(rows):.1f}%), "
          f"{chars_out/1e6:.2f} M chars ({100*chars_out/chars_in:.1f}%)")
    print(f"  rejected    : {sum(rej.values()):,}")
    for reason, n in rej.most_common():
        print(f"      {reason:<28}{n:>6,}  ({100*n/len(rows):.2f}%)")
    print(f"  output      : {args.out if not args.diagnostic else '(diagnostic)'}")
    if kept:
        print("\n  SAMPLE OF 3 KEPT RECORDS")
        for k in kept[:3]:
            print(f"    [rs={k['roundtrip_score']} eth={k['ethiopic_ratio']}] "
                  f"{k['text'][:100]}")
    return kept


def main():
    p = argparse.ArgumentParser(description="Clean TigrayGenocide_synthetic for CPT")
    p.add_argument("--src", default=DEFAULT_SRC)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--gen-script", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                        "sft", "generate_sft.py"))
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    if not (args.diagnostic or args.run):
        p.error("pass --diagnostic first, then --run")
    if os.path.abspath(args.src) == os.path.abspath(args.out):
        sys.exit("refusing to overwrite the source file")
    for path in (args.src, args.gen_script):
        if not os.path.exists(path):
            sys.exit(f"missing input: {path}")
    clean(args)


if __name__ == "__main__":
    main()
