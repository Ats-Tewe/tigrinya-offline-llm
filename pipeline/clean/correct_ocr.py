"""
`correct_ocr`: OCR post-correction using Google Gemini API  (v3 — sequential rotation).
Languages: Amharic and Tigrinya only (Ge'ez excluded from project).

Key design:
  - Keys rotate SEQUENTIALLY: Key 1 exhausted → Key 2 takes over → Key 3 → Key 4.
    More quota-efficient than parallel — small files use only 1 key and leave
    the remaining keys fresh for subsequent files.
  - Stops immediately when ALL keys are exhausted (no fake .bak files created).
  - Only writes .bak when at least one correction was actually accepted.

Improvements (cumulative):
  1. TARGETED   — only paragraphs with OCR errors are sent to Gemini.
  2. TEMP = 0   — deterministic output.
  3. STRICT PROMPT — "when in doubt, keep the original".
  4. VALIDATION — quality re-measured after each correction; worse = discard.
  5. SEQUENTIAL ROTATION — exhausted key → next key, quota preserved across files.

API keys: GEMINI_API_KEY_1, _2, ... or GEMINI_API_KEY in the
          environment; scripts/gemini_keys.txt is a local fallback
Free tier: ~20 requests/day per key on gemini-2.5-flash

Usage:
  python scripts/correct_ocr.py --folder Tigrinya_GoodAmharicBooks
  python scripts/correct_ocr.py --folder Tigrinya_GoodAmharicBooks --dry-run
  python scripts/correct_ocr.py --folder Tigrinya_GoodAmharicBooks --backup --resume
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

try:
    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types as genai_types
except ImportError:
    print("ERROR: google-genai not installed.  Run:  pip install google-genai")
    sys.exit(1)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).parent.parent
OUT_DIR   = ROOT / "data" / "processed" / "extracted_text"
# ── API keys ──────────────────────────────────────────────────────────────────
# Order: GEMINI_API_KEY_1, _2, _3 ... then GEMINI_API_KEY, then the local file.
# The file is convenient on one machine and is listed in .gitignore. Nothing
# here is ever committed: a key in a file is a key one `git add -A` from being
# public.
KEYS_FILE = Path(__file__).parent / "gemini_keys.txt"


def _keys_from_env() -> list:
    out, i = [], 1
    while True:
        k = os.getenv(f"GEMINI_API_KEY_{i}")
        if not k:
            break
        out.append(k.strip())
        i += 1
    single = os.getenv("GEMINI_API_KEY")
    if single and single.strip() not in out:
        out.append(single.strip())
    return [k for k in out if k]


def _keys_from_file() -> list:
    if not KEYS_FILE.exists():
        return []
    return [ln.strip() for ln in KEYS_FILE.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")]


def _collect_keys() -> list:
    keys = _keys_from_env() or _keys_from_file()
    if not keys:
        print("ERROR: no Gemini API key. Set GEMINI_API_KEY (or "
              "GEMINI_API_KEY_1, _2, ... for rotation), or place one key per "
              f"line in {KEYS_FILE}.", file=sys.stderr)
        sys.exit(1)
    return keys

# ── Tunables ──────────────────────────────────────────────────────────────────
BASE_DELAY          = 6.0   # seconds between API calls (~10 RPM on free tier)
MAX_RETRIES         = 3
MAX_JUNK_TO_ATTEMPT = 0.70  # paragraphs with >70% junk skipped (too garbled)

# ── Quality helpers ───────────────────────────────────────────────────────────
ETH_RE      = re.compile(r"[ሀ-፿]")
ETH_WORD_RE = re.compile(r"[ሀ-፿]{3,}")
JUNK_RE     = re.compile(r"[=<>%$#&|{}\[\]@~^*+/\\0-9]")


def is_clean_line(line: str):
    """None=blank, True=clean, False=has OCR issues."""
    s = line.strip()
    if not s:
        return None
    if len(ETH_WORD_RE.findall(s)) < 2:
        return False
    total = len([c for c in s if not c.isspace()])
    if total == 0:
        return False
    junk      = len(JUNK_RE.findall(s))
    eth_chars = len(ETH_RE.findall(s))
    return (junk / total < 0.12) and (eth_chars / total >= 0.55)


def para_quality(text: str) -> float:
    """Returns fraction of non-blank lines that are clean (0.0–1.0)."""
    results = [is_clean_line(ln) for ln in text.split("\n")]
    total   = sum(1 for r in results if r is not None)
    clean   = sum(1 for r in results if r is True)
    return clean / total if total else 0.0


def needs_llm(para: str) -> bool:
    """True → paragraph has fixable OCR errors. False → clean or too garbled."""
    s = para.strip()
    if not s or len(ETH_RE.findall(s)) < 5:
        return False
    lines = [ln for ln in s.split("\n") if ln.strip()]
    if not lines or not any(is_clean_line(ln) is False for ln in lines):
        return False
    total = len([c for c in s if not c.isspace()])
    junk  = len(JUNK_RE.findall(s))
    return not (total and (junk / total) > MAX_JUNK_TO_ATTEMPT)


def correction_ok(original: str, corrected: str) -> bool:
    """Accept only if corrected quality >= original quality - 5%."""
    if not corrected.strip():
        return False
    return para_quality(corrected) >= para_quality(original) - 0.05


# ── Gemini prompt ─────────────────────────────────────────────────────────────
PROMPT = """\
You are correcting OCR extraction errors in Ethiopic text (Amharic or Tigrinya).

The paragraph below contains OCR errors mixed with valid Ethiopic text.

STRICT RULES — follow exactly:
1. Fix ONLY characters that are obviously wrong OCR errors:
   • Remove garbage symbols (=, <, >, %, [, ], @, #, digits mixed into words)
   • Join words broken by OCR spaces  (e.g. "ክ ፍስ ት" → "ክፍስት" if it makes a word)
   • Replace Latin A → አ, E → እ, I → ኢ only when directly adjacent to Ethiopic characters
2. If a word or sentence looks like valid Amharic/Tigrinya, leave it EXACTLY as written
3. Do NOT paraphrase, rewrite, restructure, or add any new content
4. Do NOT translate anything
5. When in doubt about a word, keep the original text exactly as-is
6. Output ONLY the corrected paragraph — no explanation, no commentary, nothing else

Paragraph to correct:
"""


# ── Sequential key rotator ────────────────────────────────────────────────────
class KeyRotator:
    """
    Sequential rotation: use Key 1 until daily quota exhausted, then Key 2, etc.
    This is more quota-efficient than parallel — a file that needs only 5
    corrections uses 5 calls on Key 1, leaving Keys 2-4 untouched for later files.
    """
    def __init__(self, keys: list[str], model_name: str):
        self.keys          = keys
        self.model_name    = model_name
        self.idx           = 0
        self.all_exhausted = False
        self._connect()

    def _connect(self):
        self.client = genai.Client(api_key=self.keys[self.idx])
        print(f"  [key {self.idx + 1}/{len(self.keys)}]", end=" ", flush=True)

    def rotate(self) -> bool:
        """Switch to next key. Returns False (and sets all_exhausted) if none left."""
        self.idx += 1
        if self.idx >= len(self.keys):
            self.all_exhausted = True
            print(f"\n  All {len(self.keys)} keys exhausted for today — stopping.",
                  flush=True)
            return False
        print(f"\n  → key {self.idx} exhausted, switching to key {self.idx + 1}…",
              end=" ", flush=True)
        self._connect()
        return True

    def generate(self, prompt: str) -> str:
        cfg  = genai_types.GenerateContentConfig(temperature=0.0)
        resp = self.client.models.generate_content(
            model=self.model_name, contents=prompt, config=cfg)
        return resp.text.strip()


def load_keys() -> list[str]:
    return _collect_keys()


# ── API call with retry + sequential rotation ─────────────────────────────────
def call_gemini(rotator: KeyRotator, paragraph: str, delay: float) -> str:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result = rotator.generate(PROMPT + paragraph)
            time.sleep(delay)
            return result
        except genai_errors.ClientError as e:
            msg = str(e).lower()
            if "quota" in msg or "429" in msg or "resource_exhausted" in msg:
                if not rotator.rotate():
                    raise RuntimeError("all_keys_exhausted")
                # retry with new key immediately (no extra sleep)
            elif "503" in msg or "unavailable" in msg or "overloaded" in msg:
                wait = 30 * attempt
                print(f"\n    Overloaded (attempt {attempt}) — waiting {wait}s…",
                      end="", flush=True)
                time.sleep(wait)
            else:
                raise
        except Exception:
            raise
    raise RuntimeError(f"Gemini failed after {MAX_RETRIES} retries")


# ── Per-file correction ───────────────────────────────────────────────────────
def correct_file(path: Path, rotator: KeyRotator, delay: float, dry_run: bool):
    """
    Returns (output_text, stats_dict, all_exhausted).
    Only saves corrections when at least one paragraph was accepted.
    Stops mid-file and returns if all keys become exhausted.
    """
    text       = path.read_text(encoding="utf-8")
    paragraphs = text.split("\n\n")

    stats = dict(clean=0, skipped_garbage=0, sent=0,
                 accepted=0, rejected=0, api_calls=0)
    output_parts = []

    for para in paragraphs:
        if not needs_llm(para):
            s = para.strip()
            if s and len(ETH_RE.findall(s)) >= 5:
                stats["clean"] += 1
            elif s:
                stats["skipped_garbage"] += 1
            output_parts.append(para)
            continue

        stats["sent"] += 1
        if dry_run:
            output_parts.append(para)
            continue

        try:
            corrected = call_gemini(rotator, para.strip(), delay)
            stats["api_calls"] += 1
            if correction_ok(para, corrected):
                output_parts.append(corrected)
                stats["accepted"] += 1
                print("+", end="", flush=True)
            else:
                output_parts.append(para)
                stats["rejected"] += 1
                print("✗", end="", flush=True)
        except RuntimeError as e:
            if "all_keys_exhausted" in str(e):
                # Append remaining paragraphs unchanged and stop
                output_parts.append(para)
                remaining = paragraphs[len(output_parts):]
                output_parts.extend(remaining)
                return "\n\n".join(output_parts), stats, True
            print(f"\n    ERROR: {e}")
            output_parts.append(para)
            stats["rejected"] += 1
        except Exception as e:
            print(f"\n    ERROR: {e}")
            output_parts.append(para)
            stats["rejected"] += 1

    return "\n\n".join(output_parts), stats, False


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Targeted OCR post-correction — sequential key rotation"
    )
    parser.add_argument("--folder",  required=True,
                        help="Subfolder under data/processed/extracted_text/")
    parser.add_argument("--model",   default="gemini-2.5-flash")
    parser.add_argument("--delay",   type=float, default=BASE_DELAY,
                        help=f"Seconds between API calls (default: {BASE_DELAY})")
    parser.add_argument("--backup",  action="store_true",
                        help="Save original as .txt.bak before overwriting")
    parser.add_argument("--resume",  action="store_true",
                        help="Skip files that already have a .txt.bak")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be sent without calling the API")
    cfg = parser.parse_args()

    folder_path = OUT_DIR / cfg.folder
    if not folder_path.exists():
        print(f"ERROR: {folder_path} not found"); sys.exit(1)

    keys    = load_keys()
    rotator = KeyRotator(keys, f"models/{cfg.model}")

    txt_files = sorted(folder_path.rglob("*.txt"))
    # Exclude .bak files that ended up with .txt extension (shouldn't happen, safety)
    txt_files = [f for f in txt_files if ".bak" not in f.name]

    prefix = "[DRY RUN] " if cfg.dry_run else ""
    print(f"\n{prefix}Targeted OCR correction — {cfg.folder}/  ({len(txt_files)} files)")
    print(f"  Model: {cfg.model}  |  Keys: {len(keys)} sequential  |  "
          f"Delay: {cfg.delay}s  |  Temp: 0\n")

    total = dict(files_ok=0, files_skipped=0, files_failed=0,
                 clean=0, skipped_garbage=0, sent=0,
                 accepted=0, rejected=0, api_calls=0)

    for path in txt_files:
        rel = path.relative_to(folder_path)
        bak = path.with_suffix(".txt.bak")

        if cfg.resume and bak.exists():
            print(f"  ↷  {rel}  (already done)")
            total["files_skipped"] += 1
            continue

        print(f"  ▶  {rel} … ", end="", flush=True)
        output, stats, exhausted = correct_file(
            path, rotator, cfg.delay, cfg.dry_run)

        if not cfg.dry_run:
            if stats["sent"] == 0:
                print(f"  all clean ({stats['clean']} paragraphs)")
                total["files_ok"] += 1
            elif stats["accepted"] == 0 and not exhausted:
                # Sent paragraphs but nothing improved — skip saving
                print(f"  no improvements (rejected={stats['rejected']})")
                total["files_ok"] += 1
            else:
                try:
                    # Only write .bak when we actually made corrections
                    if stats["accepted"] > 0 and (cfg.backup or cfg.resume):
                        bak.write_text(
                            path.read_text(encoding="utf-8"), encoding="utf-8")
                    if stats["accepted"] > 0:
                        path.write_text(output, encoding="utf-8")
                        print(f"  ✓  sent={stats['sent']}  "
                              f"accepted={stats['accepted']}  "
                              f"rejected={stats['rejected']}  "
                              f"clean={stats['clean']}")
                    total["files_ok"] += 1
                except Exception as e:
                    print(f"  SAVE ERROR: {e}")
                    total["files_failed"] += 1
        else:
            print(f"  would send {stats['sent']} / "
                  f"{stats['clean'] + stats['sent'] + stats['skipped_garbage']} "
                  f"paragraphs to LLM")
            total["files_skipped"] += 1

        for k in ("clean", "skipped_garbage", "sent", "accepted",
                  "rejected", "api_calls"):
            total[k] += stats[k]

        # Stop processing further files if all keys exhausted
        if rotator.all_exhausted:
            print(f"\n  Stopping — resume tomorrow with --resume flag.")
            break

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'─' * 60}")
    print(f"{prefix}Files:       {total['files_ok']} corrected  |  "
          f"{total['files_skipped']} skipped  |  {total['files_failed']} failed")
    print(f"Paragraphs:  "
          f"{total['clean']} already clean  |  "
          f"{total['sent']} sent to LLM  |  "
          f"{total['skipped_garbage']} too garbled (skipped)")
    print(f"LLM results: {total['accepted']} accepted  |  "
          f"{total['rejected']} rejected (original kept)")
    print(f"API calls:   {total['api_calls']}")
    if total["sent"]:
        saved_pct = 100 * (1 - total["api_calls"] / max(total["sent"], 1))
        print(f"Quota saved: ~{total['clean']} paragraphs never sent "
              f"({saved_pct:.0f}% fewer API calls than sending whole files)")


if __name__ == "__main__":
    main()
