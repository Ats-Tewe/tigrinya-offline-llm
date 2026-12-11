"""
`generate_grounded_sft_gemini`: Generate Corpus-Grounded SFT Data via Gemini (Tigrinya)
========================================================================
Generates Tigrigna question-answer pairs GROUNDED IN your own cleaned
corpus content (Tigray history archive, translated documents, OCR'd
history books) rather than generic topics. This directly strengthens
the thesis's novel-contribution claim: no public dataset can substitute
for QA generated from your uniquely collected material.

Reuses the multi-key, rate-limited, verified infrastructure already
proven in the Gemini cleaning pipeline (v9): RPM/TPM/RPD-aware rate
limiting, circular key rotation, 503 backoff, verified-span discipline
adapted here to verify GENERATED content is genuinely grounded in its
source paragraph (not hallucinated).

Source corpus sampled from (in priority order):
  data/cleaned/final/tigrinya/          (once available -- final cleaned corpus)
  data/cleaned/ocr/tigrinya/History*    (history-specific subfolders)
  Gemini Files cleaning/cleaned_data_folder/  (v9-cleaned Tigrigna_Translated docs)

Output:
  data/cleaned/final/tigrinya/SFT_synthetic/gemini_grounded_qa.jsonl

API keys (checks in order):
  1. GEMINI_API_KEY_1, _2, _3... env vars
  2. scripts/gemini_keys.txt (one key per line, local fallback, never committed)
  3. GEMINI_API_KEY env var

Usage:
    python scripts\\generate_grounded_sft_gemini.py --limit 10 --dry-run
    python scripts\\generate_grounded_sft_gemini.py
"""

import argparse
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from google import genai
from google.genai import types

ROOT = Path(__file__).parent.parent
OUTPUT_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "SFT_synthetic"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "gemini_grounded_qa.jsonl"
PROGRESS_FILE = OUTPUT_DIR / ".ckpt_grounded_qa.json"

SOURCE_DIRS = [
    ROOT / "data" / "cleaned" / "final" / "tigrinya",
    ROOT / "data" / "cleaned" / "ocr" / "tigrinya" / "GoodTigrignaBooks_s2",
    ROOT / "data" / "cleaned" / "ocr" / "tigrinya" / "InternetArchive_s2",
    ROOT / "Gemini Files cleaning" / "cleaned_data_folder",
]

MODEL_NAME = "gemini-3.5-flash"
RPM_LIMIT_PER_KEY = 12
TPM_LIMIT_PER_KEY = 200_000
RPD_LIMIT_PER_KEY = 1400
COOLDOWN_SECONDS = 65
ATTEMPTS_PER_KEY_CYCLE = 3

PARAGRAPH_MIN_CHARS = 300
PARAGRAPH_MAX_CHARS = 1500
QA_PER_PARAGRAPH = 3

GENERATION_PROMPT = """Based on the following Tigrigna text passage, generate exactly {n} question-answer pairs IN TIGRIGNA that a person could naturally ask and answer using ONLY the information in this passage.

RULES:
- Both questions AND answers must be entirely in Tigrigna using Ge'ez script.
- Answers must be factually grounded in the passage -- do not add any
  information not present in the text.
- Questions should be natural and varied (who/what/when/where/why/how).
- Answers should be 1-4 complete sentences.
- Do NOT translate, summarize the whole passage, or add commentary.

Respond with ONLY a JSON array, no other text:
[{{"question": "...", "answer": "..."}}, ...]

PASSAGE:
{passage}
"""

VERIFY_PROMPT = """A question-answer pair was generated from a source passage.
Verify: is the answer ACTUALLY supported by information present in the
passage (not invented, not from outside knowledge)?

Respond with ONLY: {{"grounded": true}} or {{"grounded": false}}

SOURCE PASSAGE:
{passage}

QUESTION: {question}
ANSWER: {answer}
"""


class TokenAwareRateLimiter:
    def __init__(self, rpm_limit, tpm_limit, rpd_limit):
        self.rpm_limit = rpm_limit
        self.tpm_limit = tpm_limit
        self.rpd_limit = rpd_limit
        self.lock = threading.Lock()
        self.request_times = deque()
        self.token_events = deque()
        self.daily_count = 0
        self.daily_window_start = time.time()

    def _purge_old(self, now):
        while self.request_times and self.request_times[0] < now - 60:
            self.request_times.popleft()
        while self.token_events and self.token_events[0][0] < now - 60:
            self.token_events.popleft()
        if now - self.daily_window_start > 86400:
            self.daily_count = 0
            self.daily_window_start = now

    def daily_quota_exhausted(self):
        with self.lock:
            self._purge_old(time.time())
            return self.daily_count >= self.rpd_limit

    def wait_and_reserve(self, estimated_tokens):
        with self.lock:
            now = time.time()
            self._purge_old(now)
            if self.daily_count >= self.rpd_limit:
                return False
            wait_time = 0.0
            if len(self.request_times) >= self.rpm_limit:
                wait_time = max(wait_time, 60 - (now - self.request_times[0]) + 0.3)
            current_tpm = sum(t for _, t in self.token_events)
            if current_tpm + estimated_tokens > self.tpm_limit and self.token_events:
                wait_time = max(wait_time, 60 - (now - self.token_events[0][0]) + 0.3)
            if wait_time > 0:
                time.sleep(wait_time)
                now = time.time()
                self._purge_old(now)
            self.request_times.append(now)
            self.token_events.append((now, estimated_tokens))
            self.daily_count += 1
            return True


class GeminiKeyPool:
    def __init__(self, api_keys):
        if not api_keys:
            raise ValueError("No API keys provided")
        self.keys = api_keys
        self.clients = [genai.Client(api_key=k) for k in api_keys]
        self.limiters = [TokenAwareRateLimiter(RPM_LIMIT_PER_KEY, TPM_LIMIT_PER_KEY, RPD_LIMIT_PER_KEY)
                         for _ in api_keys]
        self.short_cooldown_until = [0.0] * len(api_keys)
        self.lock = threading.Lock()
        self.next_index = 0
        print(f"Loaded {len(api_keys)} API key(s). "
              f"Combined: {len(api_keys)*RPM_LIMIT_PER_KEY} RPM, {len(api_keys)*RPD_LIMIT_PER_KEY} RPD")

    def get_next_available(self):
        with self.lock:
            now = time.time()
            for _ in range(len(self.keys)):
                idx = self.next_index
                self.next_index = (self.next_index + 1) % len(self.keys)
                if self.short_cooldown_until[idx] <= now and not self.limiters[idx].daily_quota_exhausted():
                    return idx, self.clients[idx], self.limiters[idx]
            return None

    def mark_short_cooldown(self, idx):
        with self.lock:
            self.short_cooldown_until[idx] = time.time() + COOLDOWN_SECONDS

    def all_daily_exhausted(self):
        return all(l.daily_quota_exhausted() for l in self.limiters)


def load_api_keys():
    keys = []
    i = 1
    while True:
        key = os.getenv(f"GEMINI_API_KEY_{i}")
        if not key:
            break
        keys.append(key)
        i += 1

    if not keys:
        # Local fallback only. The file is in .gitignore and must never be
        # committed; the environment is the intended source.
        keys_file = ROOT / "scripts" / "gemini_keys.txt"
        if keys_file.exists():
            with open(keys_file, "r", encoding="utf-8") as f:
                keys = [line.strip() for line in f if line.strip()]

    if not keys:
        single = os.getenv("GEMINI_API_KEY")
        if single:
            keys.append(single)

    return keys


def estimate_tokens(text):
    ethiopic = len(re.findall(r'[\u1200-\u137F]', text))
    other = len(text) - ethiopic
    return int(ethiopic / 2.2 + other / 4.0)


def strip_json_fence(text):
    text = (text or "").strip()
    fence = chr(96) * 3
    text = re.sub(r'^' + fence + r'json?\n?', '', text)
    text = re.sub(r'\n?' + fence + r'$', '', text)
    return text


def collect_paragraphs():
    """Sample eligible paragraphs from all configured source directories.
    Scans BOTH .txt files (the original OCR'd-book source format) AND
    .jsonl files (the format every news/scraping source in this project
    now uses -- BBC, TV TBS, VOA, ERIPM, TGHAT, etc.). CONFIRMED
    NECESSARY via direct code inspection: this function originally only
    scanned .txt files, meaning it would have silently missed the
    entire news corpus built later in the project, undercutting this
    script's own stated purpose of generating SFT data grounded in the
    project's own uniquely-collected content."""
    paragraphs = []
    for source_dir in SOURCE_DIRS:
        if not source_dir.exists():
            continue

        for txt_file in source_dir.rglob("*.txt"):
            try:
                with open(txt_file, "r", encoding="utf-8") as f:
                    text = f.read()
            except Exception:
                continue
            for block in text.split("\n\n"):
                block = block.strip()
                if PARAGRAPH_MIN_CHARS <= len(block) <= PARAGRAPH_MAX_CHARS:
                    eth_ratio = len(re.findall(r'[\u1200-\u137F]', block)) / max(len(block), 1)
                    if eth_ratio > 0.6:
                        paragraphs.append((str(txt_file), block))

        for jsonl_file in source_dir.rglob("*.jsonl"):
            try:
                with open(jsonl_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            record = json.loads(line)
                        except Exception:
                            continue
                        text = record.get("text", "")
                        if PARAGRAPH_MIN_CHARS <= len(text) <= PARAGRAPH_MAX_CHARS:
                            eth_ratio = len(re.findall(r'[\u1200-\u137F]', text)) / max(len(text), 1)
                            if eth_ratio > 0.6:
                                paragraphs.append((str(jsonl_file), text))
            except Exception:
                continue

    return paragraphs


def call_gemini(pool, prompt, label):
    attempts = 0
    max_attempts = len(pool.keys) * ATTEMPTS_PER_KEY_CYCLE
    estimated_tokens = estimate_tokens(prompt) + 500

    while attempts < max_attempts:
        attempts += 1
        selection = pool.get_next_available()
        if selection is None:
            if pool.all_daily_exhausted():
                return None, "daily_exhausted"
            time.sleep(10)
            continue

        idx, client, limiter = selection
        if not limiter.wait_and_reserve(estimated_tokens):
            continue

        try:
            response = client.models.generate_content(
                model=MODEL_NAME, contents=prompt,
                config=types.GenerateContentConfig(temperature=0.7, top_p=0.9),
            )
            return strip_json_fence(response.text or ""), "ok"
        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                pool.mark_short_cooldown(idx)
                continue
            elif "503" in error_str or "UNAVAILABLE" in error_str:
                time.sleep(min(2 ** min(attempts, 5), 30) + random.uniform(0, 2))
                continue
            else:
                if attempts >= max_attempts:
                    return None, f"error:{e}"
                time.sleep(3)

    return None, "exhausted"


def generate_and_verify(pool, source_file, passage):
    gen_prompt = GENERATION_PROMPT.format(n=QA_PER_PARAGRAPH, passage=passage)
    raw, status = call_gemini(pool, gen_prompt, "generate")
    if status != "ok" or not raw:
        return [], status

    try:
        qa_pairs = json.loads(raw)
    except json.JSONDecodeError:
        return [], "parse_failed"

    verified_pairs = []
    for pair in qa_pairs:
        question = pair.get("question", "")
        answer = pair.get("answer", "")
        if not question or not answer:
            continue

        verify_prompt = VERIFY_PROMPT.format(passage=passage, question=question, answer=answer)
        verify_raw, verify_status = call_gemini(pool, verify_prompt, "verify")
        if verify_status != "ok" or not verify_raw:
            continue
        try:
            verify_result = json.loads(verify_raw)
        except json.JSONDecodeError:
            continue

        if verify_result.get("grounded"):
            verified_pairs.append({
                "messages": [
                    {"role": "system", "content": "<lang:tigrigna>\nYou are a helpful assistant. Respond in Tigrigna."},
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ],
                "source": f"synthetic:gemini_grounded:{Path(source_file).name}",
            })

    return verified_pairs, "ok"


def main():
    parser = argparse.ArgumentParser(description="Generate corpus-grounded Tigrigna SFT data via Gemini")
    parser.add_argument("--limit", type=int, default=None, help="Process only N paragraphs (testing)")
    parser.add_argument("--dry-run", action="store_true", help="Print samples, write nothing")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    api_keys = load_api_keys()
    if not api_keys:
        print("ERROR: No API keys found (env vars, scripts/gemini_keys.txt, or GEMINI_API_KEY)", file=sys.stderr)
        sys.exit(1)

    pool = GeminiKeyPool(api_keys)
    max_workers = args.workers or min(len(api_keys) * 2, 10)

    print("Collecting eligible paragraphs from source corpus...")
    paragraphs = collect_paragraphs()
    print(f"Found {len(paragraphs):,} eligible paragraphs across all source directories")

    random.seed(42)
    random.shuffle(paragraphs)

    if args.limit:
        paragraphs = paragraphs[:args.limit]
        print(f"Limited to {len(paragraphs)} paragraphs for this run")

    if args.dry_run:
        print("\nDRY RUN -- generating from 3 sample paragraphs, writing nothing\n")
        for source_file, passage in paragraphs[:3]:
            print(f"Source: {source_file}")
            print(f"Passage: {passage[:150]}...")
            pairs, status = generate_and_verify(pool, source_file, passage)
            print(f"Generated + verified: {len(pairs)} pairs (status: {status})")
            for p in pairs:
                print(f"  Q: {p['messages'][1]['content']}")
                print(f"  A: {p['messages'][2]['content']}")
            print()
        return

    start_index = 0
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            start_index = json.load(f).get("completed_index", -1) + 1
        print(f"Resuming from paragraph {start_index:,}")

    pending = paragraphs[start_index:]
    out_mode = "a" if start_index > 0 else "w"
    outfile = open(OUTPUT_FILE, out_mode, encoding="utf-8")

    total_generated = 0
    total_rejected_ungrounded = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(generate_and_verify, pool, src, para): (start_index + i, src, para)
            for i, (src, para) in enumerate(pending)
        }
        completed = 0
        for future in as_completed(futures):
            idx, src, para = futures[future]
            pairs, status = future.result()

            for p in pairs:
                outfile.write(json.dumps(p, ensure_ascii=False) + "\n")
            total_generated += len(pairs)
            outfile.flush()

            completed += 1
            with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
                json.dump({"completed_index": idx}, f)

            if completed % 20 == 0 or completed == len(pending):
                print(f"  {completed:,}/{len(pending):,} paragraphs processed | "
                      f"{total_generated:,} verified QA pairs generated so far")

            if pool.all_daily_exhausted():
                print("\nAll API keys exhausted daily quota. Stopping.")
                print("Re-run this exact command tomorrow to continue.")
                break

    outfile.close()
    print(f"\nDONE: {total_generated:,} grounded QA pairs saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
