#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Amharic/Tigrigna OCR Corpus Cleaning Pipeline — 4 Stages + Deduplication

Folder layout (auto-created on first run):
  data\\raw\\ocr\\amharic\\    ← put raw Amharic .txt files here
  data\\raw\\ocr\\tigrigna\\   ← put raw Tigrigna .txt files here
  data\\cleaned\\ocr\\amharic\\ ← cleaned output written here
  data\\cleaned\\ocr\\tigrigna\\
  logs\\ocr\\                   ← per-file stats

Run from the project root:
  python scripts\\clean_ocr_corpus.py
"""

import re
import os
import unicodedata
from typing import Tuple, Dict
from datetime import datetime

# ── Folder layout ─────────────────────────────────────────────────────────────
BASE_DIR    = r"f:\Amharic - Tigrigna Project"
RAW_DIR     = os.path.join(BASE_DIR, "data", "raw", "ocr")
CLEANED_DIR = os.path.join(BASE_DIR, "data", "cleaned", "ocr")
LOGS_DIR    = os.path.join(BASE_DIR, "logs", "ocr")
LANGUAGES   = ["amharic", "tigrigna"]


def setup_folders():
    """Create structured folder layout on first run."""
    for lang in LANGUAGES:
        os.makedirs(os.path.join(RAW_DIR, lang), exist_ok=True)
        os.makedirs(os.path.join(CLEANED_DIR, lang), exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    print(f"Folders ready under: {BASE_DIR}")
    print(f"  Raw input : {RAW_DIR}\\<language>\\")
    print(f"  Cleaned   : {CLEANED_DIR}\\<language>\\")
    print(f"  Logs      : {LOGS_DIR}\\\n")


# ── Pipeline class ────────────────────────────────────────────────────────────
class AmharicCorpusCleanerPipeline:
    """4-stage + deduplication Amharic/Tigrigna text cleaning pipeline."""

    # Ethiopic character range U+1200–U+137F (core range present in all OCR)
    ETHIOPIC_RE  = re.compile(r'[ሀ-፿]')
    SENTENCE_END = re.compile(r'[።?!？！]\s*$')   # ። ? ! ？ ！
    SEPARATOR_RE = re.compile(r'^[\.\-_=*~•–—]{3,}$')
    PAGE_NUM_RE  = re.compile(r'^[\[\(]?\d{1,4}[\]\)]?$')
    URL_RE       = re.compile(
        r'https?://\S+|www\.\S+|doi\.org\S*|bit\.ly\S*',
        re.IGNORECASE
    )
    EMAIL_RE = re.compile(r'\b[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}\b')

    # Mojibake signatures — these characters mean the encoding went wrong
    MOJIBAKE = ('ï¿½', 'â€™', 'â€œ', '�')

    def count_ethiopic(self, text: str) -> int:
        return len(self.ETHIOPIC_RE.findall(text))

    def has_ethiopic(self, text: str) -> bool:
        return bool(self.ETHIOPIC_RE.search(text))

    # ── Normalisation (runs before Stage 1) ───────────────────────────────────
    def normalize(self, text: str) -> str:
        text = unicodedata.normalize('NFC', text)
        # BOM and invisible/zero-width characters
        for ch in ('﻿', '​', '‌', '‍', '­'):
            text = text.replace(ch, '')
        # Smart quotes → straight
        text = text.replace('“', '"').replace('”', '"')
        text = text.replace('‘', "'").replace('’', "'")
        # Consistent line endings
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        return text

    # ── STAGE 1: Coarse noise removal (targets ~40-60% of noise) ─────────────
    def stage_1_coarse(self, text: str) -> Tuple[str, dict]:
        """
        Remove obvious structural artifacts:
        - Isolated page numbers (whole line is a bare number)
        - Visual separator lines (-----, =====, .....)
        - Standalone URLs
        - Pure non-Amharic lines (English metadata, labels, etc.)
        - TOC lines (dot leaders, dash leaders)
        - Ethiopic text fused directly to a trailing page number
        - Front-matter metadata labels (first 50 lines only)
        """
        lines = text.split('\n')
        out, removed = [], 0

        for i, raw in enumerate(lines):
            s = raw.strip()

            # ── Blank line: allow at most one consecutive ──────────────────
            if not s:
                if out and out[-1] == '':
                    removed += 1
                else:
                    out.append('')
                continue

            # Whole line is a bare page number  (e.g. "12" or "[5]")
            if self.PAGE_NUM_RE.fullmatch(s):
                removed += 1; continue

            # Visual separator  (----, ====, ....)
            if self.SEPARATOR_RE.fullmatch(s):
                removed += 1; continue

            # Whole line is a URL
            if self.URL_RE.fullmatch(s):
                removed += 1; continue

            # Line contains an email but no Ethiopic → boilerplate
            if self.EMAIL_RE.search(s) and not self.has_ethiopic(s):
                removed += 1; continue

            # Pure non-Amharic: < 15% Ethiopic among alphabetic characters
            alpha = sum(1 for c in s if c.isalpha())
            if alpha > 5 and self.count_ethiopic(s) / alpha < 0.15:
                removed += 1; continue

            # TOC dot-leader  (e.g.  "ምዕራፍ 1.........12")
            if re.search(r'\.{3,}', s):
                removed += 1; continue

            # TOC dash-leader  (e.g.  "ማጠቃለያ -------- 8")
            if re.search(r'[-_]{4,}', s):
                removed += 1; continue

            # Ethiopic word fused directly to trailing page number with no punctuation
            # e.g. "ምዕራፍ3" or "ሆቴሎች42"
            if re.search(r'[ሀ-፿]\d+\s*$', s) and not self.SENTENCE_END.search(s):
                removed += 1; continue

            # Front-matter metadata labels (author, institution, etc.) — first 50 lines
            if i < 50 and self._is_metadata_label(s):
                removed += 1; continue

            out.append(s)

        result = '\n'.join(out).strip() + '\n'
        return result, {'removed': removed, 'kept': len(out)}

    def _is_metadata_label(self, line: str) -> bool:
        """
        Conservative check: only remove lines that are clearly bibliographic
        labels, not ordinary Amharic content words.
        Deliberately avoids words like ክፍል / ዩኒቨርሲቲ that appear in body text.
        """
        if len(line) > 100:          # Long lines are body text, not labels
            return False
        if not self.has_ethiopic(line) and len(line) > 2:
            # Pure Latin/ASCII in an Amharic file → header/label
            return True
        if self.EMAIL_RE.search(line):
            return True
        # Only very specific bibliographic label prefixes
        for label in ('ISBN', 'ISSN', 'DOI', 'Publisher:', 'Author:', 'Edition:'):
            if line.startswith(label):
                return True
        return False

    # ── STAGE 2: Intermediate refinement (targets ~20-40% of remaining noise) ─
    def stage_2_intermediate(self, text: str) -> Tuple[str, dict]:
        """
        Remove subtler noise:
        - Isolated section headers with no body (e.g. a line that is ONLY "ምዕራፍ 2")
        - Lines consisting entirely of Ethiopic punctuation
        - Lines dominated by mojibake / replacement characters
        - Fix OCR stutter (consecutive duplicate words)
        - Tiny OCR fragments with almost no Ethiopic
        """
        lines = text.split('\n')
        out, removed = [], 0

        for line in lines:
            s = line.strip()

            if not s:
                out.append('')
                continue

            # Isolated structural header  (ONLY the keyword, possibly + number)
            if self._is_isolated_header(s):
                removed += 1; continue

            # Line is ONLY Ethiopic punctuation  (e.g. "።።།" after bad OCR)
            if re.fullmatch(r'[።፣፤፡\s]+', s):
                removed += 1; continue

            # Replacement / mojibake characters dominate (> 25%)
            garbled = sum(1 for c in s if c in ('�', '□'))
            if garbled > len(s) * 0.25:
                removed += 1; continue

            # Fix OCR stutter: consecutive duplicate words
            s = self._fix_word_repeat(s)

            # Tiny fragment with almost no Ethiopic content
            if len(s) < 5 and self.count_ethiopic(s) < 2:
                removed += 1; continue

            out.append(s)

        result = '\n'.join(out).strip() + '\n'
        return result, {'removed': removed, 'kept': len(out)}

    def _is_isolated_header(self, line: str) -> bool:
        """True if line is ONLY a structural keyword (optionally followed by a number)."""
        HEADERS = [
            'ምዕራፍ', 'መግቢያ', 'ማጠቃለያ', 'አባሪ', 'ምንጮች',
            'ይዘቶች', 'ማውጫ', 'ድምዳሜ', 'መደምደሚያ',
            'References', 'Contents', 'Abstract', 'Introduction',
            'Conclusion', 'Appendix',
        ]
        for h in HEADERS:
            if re.fullmatch(rf'{re.escape(h)}\s*\d*\.?', line, re.IGNORECASE):
                return True
        return False

    def _fix_word_repeat(self, line: str) -> str:
        """Remove consecutive duplicate words caused by OCR stutter."""
        words = line.split()
        fixed = []
        for w in words:
            if not fixed or w != fixed[-1]:
                fixed.append(w)
        return ' '.join(fixed)

    # ── STAGE 3: Sentence reconstruction (joins broken OCR lines) ─────────────
    def stage_3_reconstruct(self, text: str) -> Tuple[str, dict]:
        """
        Join sentence fragments that were split across lines by OCR/PDF export.
        Stops joining at:
          - A blank line (paragraph boundary)
          - A line that ends with sentence-ending punctuation (። ? !)
        Also normalizes repeated Ethiopic punctuation.
        """
        lines = text.split('\n')
        out = []
        joined = 0
        i = 0

        while i < len(lines):
            line = lines[i].strip()
            # Collapse multiple spaces / tabs
            line = re.sub(r'[ \t]+', ' ', line)

            if not line:
                out.append('')
                i += 1
                continue

            # Keep joining until a sentence-end marker or paragraph boundary
            safety = 0
            while (i + 1 < len(lines) and
                   not self.SENTENCE_END.search(line) and
                   safety < 10):
                nxt = lines[i + 1].strip()
                if not nxt:
                    break   # paragraph boundary — do not join across it
                line = line + ' ' + nxt
                lines[i + 1] = ''   # mark consumed
                i += 1
                joined += 1
                safety += 1

            # Normalize repeated Ethiopic punctuation (OCR sometimes doubles them)
            line = re.sub('።{2,}', '።', line)  # ።
            line = re.sub('፣{2,}', '፣', line)  # ፣
            line = re.sub('፤{2,}', '፤', line)  # ፤

            # Non-breaking space → regular space
            line = line.replace(' ', ' ')

            out.append(line)
            i += 1

        result = '\n'.join(out).strip() + '\n'
        return result, {'joined': joined, 'kept': len(out)}

    # ── Deduplication (between Stage 3 and Stage 4) ───────────────────────────
    def deduplicate(self, text: str) -> Tuple[str, dict]:
        """Remove exact duplicate lines (keeps first occurrence)."""
        lines = text.split('\n')
        seen, out, dupes = set(), [], 0
        for line in lines:
            if not line.strip():
                out.append('')
                continue
            if line in seen:
                dupes += 1
            else:
                seen.add(line)
                out.append(line)
        result = '\n'.join(out).strip() + '\n'
        return result, {'duplicates_removed': dupes}

    # ── STAGE 4: Precision audit (final quality gate) ─────────────────────────
    def stage_4_audit(self, text: str) -> Tuple[str, dict]:
        """
        Final line-by-line validation:
        - Reject lines containing mojibake signatures
        - Reject lines with no Ethiopic characters at all
        - Reject very short lines that aren't complete sentences
        - Reject suspiciously long lines (likely fused garbage from bad OCR)
        Numbers are left untouched here — they were handled in Stage 1.
        """
        lines = text.split('\n')
        out, removed = [], 0

        for line in lines:
            s = line.strip()

            if not s:
                out.append('')
                continue

            # Mojibake: encoding went wrong during OCR
            if any(sign in s for sign in self.MOJIBAKE):
                removed += 1; continue

            # No Ethiopic characters → not Amharic content
            if not self.has_ethiopic(s):
                removed += 1; continue

            # Too short to be a meaningful training example
            if len(s) < 20 and not self.SENTENCE_END.search(s):
                removed += 1; continue

            # Suspiciously long: likely fused / corrupted OCR line
            if len(s) > 3000:
                removed += 1; continue

            out.append(s)

        # Collapse consecutive blank lines to at most one
        final, blanks = [], 0
        for line in out:
            if not line.strip():
                blanks += 1
                if blanks == 1:
                    final.append('')
            else:
                blanks = 0
                final.append(line)

        content_lines = sum(1 for l in final if l.strip())
        if content_lines < 50:
            print(f"  WARNING: only {content_lines} lines in output — check input quality")

        result = '\n'.join(final).strip() + '\n'
        return result, {'removed': removed, 'kept': len(final)}

    # ── Full pipeline ─────────────────────────────────────────────────────────
    def run(self, text: str, verbose: bool = True) -> Tuple[str, dict]:
        """Run all stages in sequence and return (cleaned_text, stats)."""
        text = self.normalize(text)
        stats: Dict[str, dict] = {
            'original': {
                'lines': text.count('\n'),
                'bytes': len(text.encode())
            }
        }

        STAGES = [
            ('stage_1_coarse',    self.stage_1_coarse),
            ('stage_2_refine',    self.stage_2_intermediate),
            ('stage_3_join',      self.stage_3_reconstruct),
            ('deduplication',     self.deduplicate),
            ('stage_4_audit',     self.stage_4_audit),
        ]

        for label, fn in STAGES:
            text, s = fn(text)
            stats[label] = s
            if verbose:
                removed = s.get('removed', s.get('duplicates_removed', s.get('joined', '?')))
                print(f"    {label:<22} kept={s.get('kept', '?'):<6} removed/joined={removed}")

        stats['final'] = {
            'lines': text.count('\n'),
            'bytes': len(text.encode())
        }
        orig = stats['original']['bytes']
        final = stats['final']['bytes']
        stats['reduction_pct'] = round((1 - final / max(1, orig)) * 100, 1)

        if verbose:
            print(f"    {'reduction':<22} {stats['reduction_pct']}%")

        return text, stats


# ── File processor ────────────────────────────────────────────────────────────
def process_file(cleaner: AmharicCorpusCleanerPipeline,
                 input_path: str,
                 output_path: str,
                 log_path: str) -> None:
    """Read one file, clean it, write output and a log."""
    with open(input_path, 'r', encoding='utf-8-sig', errors='ignore') as f:
        text = f.read()

    cleaned, stats = cleaner.run(text, verbose=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(cleaned)

    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(f"File      : {input_path}\n")
        f.write(f"Output    : {output_path}\n")
        f.write(f"Timestamp : {datetime.now().isoformat()}\n\n")
        for k, v in stats.items():
            f.write(f"{k}: {v}\n")

    out_lines = sum(1 for l in cleaned.splitlines() if l.strip())
    print(f"    Saved  → {output_path}  ({out_lines} lines)\n")


# ── Batch runner ──────────────────────────────────────────────────────────────
def run_batch():
    """Process all .txt files in raw/ocr/<language>/ for each language."""
    setup_folders()
    cleaner = AmharicCorpusCleanerPipeline()
    total = 0

    for lang in LANGUAGES:
        raw_dir     = os.path.join(RAW_DIR, lang)
        cleaned_dir = os.path.join(CLEANED_DIR, lang)

        txt_files = sorted(f for f in os.listdir(raw_dir) if f.lower().endswith('.txt'))
        if not txt_files:
            print(f"[{lang.upper()}] No .txt files found in: {raw_dir}")
            continue

        print(f"[{lang.upper()}] {len(txt_files)} file(s) to process")
        print('=' * 65)

        for idx, filename in enumerate(txt_files, 1):
            stem = os.path.splitext(filename)[0]
            input_path  = os.path.join(raw_dir, filename)
            output_path = os.path.join(cleaned_dir, f"Cleaned_{filename}")
            log_path    = os.path.join(LOGS_DIR, f"{lang}_{stem}.log")

            print(f"  [{idx}/{len(txt_files)}] {filename}")
            print(f"  {'-' * 63}")
            process_file(cleaner, input_path, output_path, log_path)
            total += 1

    print('=' * 65)
    print(f"Done. {total} file(s) processed.")
    print(f"Cleaned : {CLEANED_DIR}")
    print(f"Logs    : {LOGS_DIR}")


if __name__ == '__main__':
    run_batch()
