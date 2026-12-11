"""
`pipeline_extract_correct`: Streaming extract → correct pipeline.

Runs Script 17 (PDF extraction) and immediately sends each finished .txt
file to Gemini OCR correction — without waiting for the whole folder to
finish.  All API keys work in parallel within each file.

Flow per folder:
  PDF 1 → extracted → queued → corrected   ┐
  PDF 2 → extracted → queued → corrected   ├─ all happening simultaneously
  PDF 3 → extracted → queued → corrected   ┘
  ...

Usage:
  python scripts/pipeline_extract_correct.py --folders Tigrinya_GoodAmharicBooks
  python scripts/pipeline_extract_correct.py --folders Tigrinya_GoodAmharicBooks geezorg_ebooks Family_and_Marriage
  python scripts/pipeline_extract_correct.py --folders Biography Telegram_Betemetsahfti
  python scripts/pipeline_extract_correct.py --folders Biography --no-reextract
"""

import argparse
import os
import queue
import re
import subprocess
import sys
import threading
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
PYTHON    = ROOT / ".venv" / "Scripts" / "python.exe"
SCRIPT17  = Path(__file__).parent / "extract_text.py"

# ── Tunables ──────────────────────────────────────────────────────────────────
BASE_DELAY          = 6.0   # seconds between calls per API key (~10 RPM each)
MAX_RETRIES         = 3
MAX_JUNK_TO_ATTEMPT = 0.70
POLL_INTERVAL       = 3.0   # seconds between directory scans for new files
CPU_WORKERS         = 12    # Script 17 parallel workers (use all cores)

# ── Quality helpers ───────────────────────────────────────────────────────────
ETH_RE      = re.compile(r"[ሀ-፿]")
ETH_WORD_RE = re.compile(r"[ሀ-፿]{3,}")
JUNK_RE     = re.compile(r"[=<>%$#&|{}\[\]@~^*+/\\0-9]")


def is_clean_line(line: str):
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
    results = [is_clean_line(ln) for ln in text.split("\n")]
    total   = sum(1 for r in results if r is not None)
    clean   = sum(1 for r in results if r is True)
    return clean / total if total else 0.0


def needs_llm(para: str) -> bool:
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
    if not corrected.strip():
        return False
    return para_quality(corrected) >= para_quality(original) - 0.05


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


# ── API key worker ────────────────────────────────────────────────────────────
class KeyWorker:
    """One Gemini client per key with per-key rate limiting."""

    def __init__(self, key: str, model_name: str, delay: float, idx: int):
        self.client     = genai.Client(api_key=key)
        self.model_name = model_name
        self.delay      = delay
        self.idx        = idx
        self.exhausted  = False
        self._lock      = threading.Lock()
        self._last_call = 0.0

    def _wait(self):
        with self._lock:
            gap = self.delay - (time.time() - self._last_call)
            if gap > 0:
                time.sleep(gap)
            self._last_call = time.time()

    def generate(self, prompt: str) -> str | None:
        if self.exhausted:
            return None
        for attempt in range(1, MAX_RETRIES + 1):
            self._wait()
            try:
                cfg  = genai_types.GenerateContentConfig(temperature=0.0)
                resp = self.client.models.generate_content(
                    model=self.model_name, contents=prompt, config=cfg)
                return resp.text.strip()
            except genai_errors.ClientError as e:
                msg = str(e).lower()
                if "quota" in msg or "429" in msg or "resource_exhausted" in msg:
                    self.exhausted = True
                    return None
                elif "503" in msg or "unavailable" in msg or "overloaded" in msg:
                    time.sleep(30 * attempt)
                else:
                    raise
        raise RuntimeError(f"Key {self.idx + 1} failed after {MAX_RETRIES} retries")


def load_keys(model_name: str, delay: float) -> list[KeyWorker]:
    keys = _collect_keys()
    return [KeyWorker(k, model_name, delay, i) for i, k in enumerate(keys)]


# ── File correction (parallel keys within one file) ───────────────────────────
def correct_one_file(path: Path, workers: list[KeyWorker],
                     print_lock: threading.Lock) -> dict:
    """Correct a single .txt file using all key workers in parallel."""
    text       = path.read_text(encoding="utf-8")
    paragraphs = text.split("\n\n")

    stats = dict(clean=0, garbage=0, sent=0, accepted=0, rejected=0)
    to_correct = []

    for i, para in enumerate(paragraphs):
        if needs_llm(para):
            to_correct.append((i, para))
        else:
            s = para.strip()
            if s and len(ETH_RE.findall(s)) >= 5:
                stats["clean"] += 1
            elif s:
                stats["garbage"] += 1

    stats["sent"] = len(to_correct)
    if not to_correct:
        return stats

    corrected_map: dict[int, str] = {}
    lock = threading.Lock()

    def process(task):
        orig_idx, para = task
        prompt = PROMPT + para.strip()
        start  = orig_idx % len(workers)
        for offset in range(len(workers)):
            w = workers[(start + offset) % len(workers)]
            if w.exhausted:
                continue
            try:
                result = w.generate(prompt)
                return orig_idx, para, result
            except Exception as e:
                with print_lock:
                    print(f"\n    [key {w.idx+1}] error: {e}", flush=True)
        return orig_idx, para, None

    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        futures = {pool.submit(process, t): t[0] for t in to_correct}
        for future in as_completed(futures):
            orig_idx, original, result = future.result()
            if result and correction_ok(original, result):
                corrected_map[orig_idx] = result
                stats["accepted"] += 1
                with print_lock:
                    print("+", end="", flush=True)
            else:
                corrected_map[orig_idx] = original
                stats["rejected"] += 1
                with print_lock:
                    print("✗", end="", flush=True)

    output = [
        corrected_map[i] if i in corrected_map else paragraphs[i]
        for i in range(len(paragraphs))
    ]
    # Save backup then overwrite
    bak = path.with_suffix(".txt.bak")
    bak.write_text(text, encoding="utf-8")
    path.write_text("\n\n".join(output), encoding="utf-8")

    return stats


# ── File watcher ──────────────────────────────────────────────────────────────
class FileWatcher(threading.Thread):
    """
    Polls the watch directory every POLL_INTERVAL seconds.
    Adds newly written .txt files (modified after start_time) to the queue.
    Ignores .bak files.
    """

    def __init__(self, watch_dir: Path, file_queue: queue.Queue,
                 start_time: float):
        super().__init__(daemon=True)
        self.watch_dir  = watch_dir
        self.queue      = file_queue
        self.start_time = start_time
        self.seen       = set()
        self._stop      = threading.Event()

    def run(self):
        while not self._stop.is_set():
            if self.watch_dir.exists():
                for path in sorted(self.watch_dir.rglob("*.txt")):
                    if path in self.seen:
                        continue
                    if ".bak" in path.name:
                        continue
                    try:
                        mtime = path.stat().st_mtime
                        size  = path.stat().st_size
                    except FileNotFoundError:
                        continue
                    # Only pick up files written after this pipeline started
                    # and that have content
                    if mtime >= self.start_time and size > 0:
                        self.seen.add(path)
                        self.queue.put(path)
            time.sleep(POLL_INTERVAL)

    def stop(self):
        self._stop.set()
        self.join(timeout=POLL_INTERVAL + 1)


# ── Correction consumer thread ────────────────────────────────────────────────
def correction_consumer(file_queue: queue.Queue, workers: list[KeyWorker],
                        extraction_done: threading.Event,
                        print_lock: threading.Lock,
                        totals: dict, totals_lock: threading.Lock):
    """
    Single consumer thread: pulls files from queue and corrects them.
    Stops when extraction is done AND the queue is empty.
    """
    while True:
        try:
            path = file_queue.get(timeout=POLL_INTERVAL)
        except queue.Empty:
            if extraction_done.is_set():
                break
            continue

        try:
            with print_lock:
                print(f"\n  [CORRECT ▶] {path.name} ", end="", flush=True)
            stats = correct_one_file(path, workers, print_lock)
            with print_lock:
                print(f"\n  [CORRECT ✓] {path.name}  "
                      f"sent={stats['sent']}  accepted={stats['accepted']}  "
                      f"rejected={stats['rejected']}  clean={stats['clean']}",
                      flush=True)
            with totals_lock:
                for k in ("clean", "garbage", "sent", "accepted", "rejected"):
                    totals[k] = totals.get(k, 0) + stats[k]
        except Exception as e:
            with print_lock:
                print(f"\n  [CORRECT ✗] {path.name}  ERROR: {e}", flush=True)
        finally:
            file_queue.task_done()


# ── Per-folder pipeline ───────────────────────────────────────────────────────
def run_folder(folder: str, workers: list[KeyWorker],
               print_lock: threading.Lock, reextract: bool):
    """
    Extract one folder with Script 17 (streaming output) while simultaneously
    correcting each finished .txt with Gemini.
    """
    watch_dir      = OUT_DIR / folder
    file_queue     = queue.Queue()
    extract_done   = threading.Event()
    totals         = {}
    totals_lock    = threading.Lock()
    start_time     = time.time()

    # ── Start file watcher ────────────────────────────────────────────────────
    watcher = FileWatcher(watch_dir, file_queue, start_time)
    watcher.start()

    # ── Start correction consumer (single thread — parallelism is per-file) ──
    consumer = threading.Thread(
        target=correction_consumer,
        args=(file_queue, workers, extract_done, print_lock, totals, totals_lock),
        daemon=True,
    )
    consumer.start()

    # ── Run Script 17 extraction (stream its output live) ────────────────────
    cmd = [
        str(PYTHON), str(SCRIPT17),
        "--folder", folder,
        "--workers", str(CPU_WORKERS),
    ]
    if reextract:
        cmd.append("--force")

    with print_lock:
        print(f"\n{'═'*60}")
        print(f"  FOLDER: {folder}")
        print(f"  Extraction {'(re-extract --force)' if reextract else '(new files only)'}")
        print(f"  Correction: {len(workers)} parallel keys → "
              f"~{len(workers) * 60 / BASE_DELAY:.0f} RPM")
        print(f"{'═'*60}", flush=True)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    for line in proc.stdout:
        with print_lock:
            print(f"  [EXTRACT] {line}", end="", flush=True)
    proc.wait()

    with print_lock:
        print(f"\n  [EXTRACT] Done — waiting for correction queue to drain…",
              flush=True)

    # Signal extraction finished; wait for all queued files to be corrected
    extract_done.set()
    file_queue.join()
    consumer.join()
    watcher.stop()

    with print_lock:
        print(f"\n  ── {folder} complete ──")
        print(f"     Paragraphs corrected : "
              f"{totals.get('accepted', 0)} accepted  |  "
              f"{totals.get('rejected', 0)} rejected  |  "
              f"{totals.get('clean', 0)} already clean",
              flush=True)

    return totals


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Streaming extract → Gemini correction pipeline"
    )
    parser.add_argument("--folders", nargs="+", required=True,
                        help="Folder names under data/raw/books/ to process (in order)")
    parser.add_argument("--model",  default="gemini-2.5-flash")
    parser.add_argument("--delay",  type=float, default=BASE_DELAY,
                        help=f"Seconds between API calls per key (default: {BASE_DELAY})")
    parser.add_argument("--no-reextract", action="store_true",
                        help="Skip --force on Script 17 (only extract new files)")
    cfg = parser.parse_args()

    workers    = load_keys(f"models/{cfg.model}", cfg.delay)
    print_lock = threading.Lock()
    reextract  = not cfg.no_reextract

    print(f"\nStreaming Extract → Correct Pipeline")
    print(f"  Folders   : {', '.join(cfg.folders)}")
    print(f"  Model     : {cfg.model}")
    print(f"  API keys  : {len(workers)} (parallel, ~{len(workers)*60/cfg.delay:.0f} RPM total)")
    print(f"  CPU cores : {CPU_WORKERS} for extraction")
    print(f"  Re-extract: {reextract}")

    grand_total = {}
    for folder in cfg.folders:
        totals = run_folder(folder, workers, print_lock, reextract)
        for k, v in totals.items():
            grand_total[k] = grand_total.get(k, 0) + v

    print(f"\n{'═'*60}")
    print(f"  ALL FOLDERS COMPLETE")
    print(f"  Accepted : {grand_total.get('accepted', 0)}")
    print(f"  Rejected : {grand_total.get('rejected', 0)}")
    print(f"  Clean    : {grand_total.get('clean', 0)}")
    print(f"  Garbage  : {grand_total.get('garbage', 0)}")
    print(f"{'═'*60}")


if __name__ == "__main__":
    main()
