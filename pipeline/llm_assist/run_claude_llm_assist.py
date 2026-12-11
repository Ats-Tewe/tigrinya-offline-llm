"""
Script 48: Claude-API LLM Assist Pass for telegram_s2
======================================================
Replaces the Gemini-based run_llm_assist_pass.py (which hit 20-req/day
free-tier quota). Uses the Anthropic Claude API directly -- no daily
quota, fully resumable.

Changes vs. the Gemini version:
  - Guessing IS allowed: when no candidates fit (or none are provided),
    Claude makes a best-guess correction, marked guessed=true.
  - 'guessed' field added to every decision.
  - adjacent_merge_candidates supported as a third task type.
  - For guessed splits, spelling may also be corrected (reconstruction
    check is relaxed for guessed=true decisions).
  - Processes BATCH_SIZE chunks per API call (default 8) for efficiency.

Fully resumable: chunk_ids already in the resolutions file are skipped.

Usage:
    python scripts/run_claude_llm_assist.py
    python scripts/run_claude_llm_assist.py --limit 50   # test first
    python scripts/run_claude_llm_assist.py --workers 3 --batch-size 5

Requires:  pip install anthropic
           ANTHROPIC_API_KEY environment variable set.
"""

import json
import sys
import time
import threading
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import anthropic
except ImportError:
    print("[ERROR] anthropic package not installed. Run:  pip install anthropic")
    sys.exit(1)

ROOT = Path(__file__).parent.parent
SRC_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "telegram_s2"
BATCH_FILE = SRC_DIR / "telegram_s2_llm_assist_batches.jsonl"
RESOLUTIONS_FILE = SRC_DIR / "telegram_s2_llm_assist_resolutions.jsonl"

DEFAULT_MODEL      = "claude-haiku-4-5-20251001"
MAX_TOKENS         = 8192
DEFAULT_BATCH_SIZE = 8     # chunks per API call
DEFAULT_WORKERS    = 5
CALL_DELAY         = 0.2   # seconds between API calls within each worker

write_lock = threading.Lock()

# ---------------------------------------------------------------------------
# System prompt sent to Claude for every API call
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You correct OCR-corrupted Tigrinya text in a language model training dataset.
Each request is a JSON array of chunk records. Return a JSON array of resolutions,
one per input chunk, in the same order. Output ONLY valid JSON. No markdown,
no code fences, no commentary.

THREE TASK TYPES:

1. flagged_words — confusable-character / OCR corruption:
   • If "candidates" are provided and one fits the context: use it.
     Set guessed: false (the decision is corpus-verified).
   • If no candidates, or none fit: make your best-guess Tigrinya correction
     based on the surrounding text. Set guessed: true.
   • If the word is already correctly spelled (just flagged for a rare
     but legitimate letter): decision = "CONFIRMED_CORRECT", guessed: false.
   • Only if context is too corrupted to form any confident guess:
     decision = "UNCHANGED". This should be genuinely rare.

2. merge_candidates — long token that is really multiple words joined:
   • Insert spaces at word boundaries.
   • If guessed: false — the pieces joined with NO spaces must exactly
     reconstruct the original word (same characters, same count). You are
     inserting spaces only, NOT changing any character.
   • If you also correct spelling while splitting: set guessed: true.
     The reconstruction check does NOT apply to guessed splits.
   • If it is one real word: decision = "NOT_A_MERGE", guessed: false.
   • If genuinely unclear: decision = "UNCHANGED". Rare.

3. adjacent_merge_candidates — two adjacent tokens that belong as one word:
   • "would_merge_to" is their simple concatenation, already confirmed as a
     real corpus word. Use it if it fits context: decision = would_merge_to,
     guessed: false.
   • If they should merge into something else: your corrected form,
     guessed: true.
   • If they are genuinely two separate words: decision = "NOT_A_MERGE",
     guessed: false.
   • If genuinely unclear: decision = "UNCHANGED". Rare.

OUTPUT FORMAT — exactly this shape:
[
  {
    "chunk_id": "telegram_s2_excl_NNN",
    "resolutions": [
      {"position": N, "decision": "...", "guessed": false}
    ],
    "split_resolutions": [
      {"position": N, "decision": "...", "guessed": false}
    ],
    "adjacent_merge_resolutions": [
      {"positions": [N, M], "decision": "...", "guessed": false}
    ]
  }
]

Rules:
• Every list must have exactly one entry per input item, same order.
• guessed: false when the decision is a provided candidate, would_merge_to,
  CONFIRMED_CORRECT, or NOT_A_MERGE.
• guessed: true when the decision is your own context-based correction.
• Empty input lists → empty output lists.
• Output ONLY the JSON array. Nothing else.\
"""

# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_jsonl(path):
    records = []
    if not path.exists():
        return records
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass
    return records


def load_already_done(path):
    done = set()
    if not path.exists():
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                done.add(d.get("chunk_id"))
            except Exception:
                pass
    return done


def build_user_message(batch):
    slim = []
    for chunk in batch:
        slim.append({
            "chunk_id":                  chunk.get("chunk_id"),
            "text":                      chunk.get("text", ""),
            "flagged_words":             chunk.get("flagged_words", []),
            "merge_candidates":          chunk.get("merge_candidates", []),
            "adjacent_merge_candidates": chunk.get("adjacent_merge_candidates", []),
        })
    return json.dumps(slim, ensure_ascii=False)

# ---------------------------------------------------------------------------
# Fallback: UNCHANGED for every item in a chunk
# ---------------------------------------------------------------------------

def _all_unchanged(chunk):
    return {
        "chunk_id": chunk["chunk_id"],
        "resolutions": [
            {"position": fw["position"], "decision": "UNCHANGED", "guessed": False}
            for fw in chunk.get("flagged_words", [])
        ],
        "split_resolutions": [
            {"position": mc["position"], "decision": "UNCHANGED", "guessed": False}
            for mc in chunk.get("merge_candidates", [])
        ],
        "adjacent_merge_resolutions": [
            {"positions": amc["positions"], "decision": "UNCHANGED", "guessed": False}
            for amc in chunk.get("adjacent_merge_candidates", [])
        ],
    }

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate_one(item, chunk):
    warnings = []
    cid = chunk["chunk_id"]

    expected_fw  = {fw["position"]: set(fw.get("candidates", []))
                    for fw in chunk.get("flagged_words", [])}
    expected_mc  = {mc["position"]: mc["word"]
                    for mc in chunk.get("merge_candidates", [])}
    expected_amc = {tuple(amc["positions"]): amc.get("would_merge_to", "")
                    for amc in chunk.get("adjacent_merge_candidates", [])}

    # -- resolutions --
    res_out = []
    seen_r = set()
    for r in item.get("resolutions", []):
        pos      = r.get("position")
        decision = r.get("decision", "UNCHANGED")
        guessed  = bool(r.get("guessed", False))
        if pos not in expected_fw:
            warnings.append(f"{cid}: resolution pos {pos} not in flagged_words -- ignored")
            continue
        seen_r.add(pos)
        if decision in ("UNCHANGED", "CONFIRMED_CORRECT"):
            res_out.append({"position": pos, "decision": decision, "guessed": False})
        elif guessed:
            # Own correction -- accept any non-empty string
            if isinstance(decision, str) and decision:
                res_out.append({"position": pos, "decision": decision, "guessed": True})
            else:
                warnings.append(f"{cid}: pos {pos}: empty guessed decision -- UNCHANGED")
                res_out.append({"position": pos, "decision": "UNCHANGED", "guessed": False})
        elif decision in expected_fw[pos]:
            res_out.append({"position": pos, "decision": decision, "guessed": False})
        else:
            warnings.append(
                f"{cid}: pos {pos}: {decision!r} not in candidates "
                f"and guessed=False -- forcing UNCHANGED"
            )
            res_out.append({"position": pos, "decision": "UNCHANGED", "guessed": False})
    for pos in expected_fw:
        if pos not in seen_r:
            warnings.append(f"{cid}: resolution pos {pos} missing from response -- UNCHANGED")
            res_out.append({"position": pos, "decision": "UNCHANGED", "guessed": False})

    # -- split_resolutions --
    split_out = []
    seen_s = set()
    for r in item.get("split_resolutions", []):
        pos      = r.get("position")
        decision = r.get("decision", "UNCHANGED")
        guessed  = bool(r.get("guessed", False))
        if pos not in expected_mc:
            warnings.append(f"{cid}: split pos {pos} not in merge_candidates -- ignored")
            continue
        seen_s.add(pos)
        original_word = expected_mc[pos]
        if decision in ("UNCHANGED", "NOT_A_MERGE"):
            split_out.append({"position": pos, "decision": decision, "guessed": False})
        elif guessed:
            if isinstance(decision, str) and " " in decision:
                split_out.append({"position": pos, "decision": decision, "guessed": True})
            else:
                warnings.append(f"{cid}: split pos {pos}: guessed split has no spaces -- UNCHANGED")
                split_out.append({"position": pos, "decision": "UNCHANGED", "guessed": False})
        else:
            # Non-guessed: pieces must exactly reconstruct original
            if isinstance(decision, str) and decision.replace(" ", "") == original_word and " " in decision:
                split_out.append({"position": pos, "decision": decision, "guessed": False})
            else:
                warnings.append(
                    f"{cid}: split pos {pos}: {decision!r} does not reconstruct "
                    f"{original_word!r} -- UNCHANGED"
                )
                split_out.append({"position": pos, "decision": "UNCHANGED", "guessed": False})
    for pos in expected_mc:
        if pos not in seen_s:
            warnings.append(f"{cid}: split pos {pos} missing -- UNCHANGED")
            split_out.append({"position": pos, "decision": "UNCHANGED", "guessed": False})

    # -- adjacent_merge_resolutions --
    adj_out = []
    seen_a = set()
    for r in item.get("adjacent_merge_resolutions", []):
        positions = r.get("positions", [])
        key       = tuple(positions)
        decision  = r.get("decision", "UNCHANGED")
        guessed   = bool(r.get("guessed", False))
        if key not in expected_amc:
            warnings.append(f"{cid}: adj merge {positions} not in input -- ignored")
            continue
        seen_a.add(key)
        would_merge_to = expected_amc[key]
        if decision in ("UNCHANGED", "NOT_A_MERGE"):
            adj_out.append({"positions": list(key), "decision": decision, "guessed": False})
        elif decision == would_merge_to:
            adj_out.append({"positions": list(key), "decision": decision, "guessed": False})
        elif guessed:
            if isinstance(decision, str) and decision:
                adj_out.append({"positions": list(key), "decision": decision, "guessed": True})
            else:
                warnings.append(f"{cid}: adj merge {key}: empty guessed decision -- UNCHANGED")
                adj_out.append({"positions": list(key), "decision": "UNCHANGED", "guessed": False})
        else:
            # Model gave a non-would_merge_to answer but said guessed=False.
            # Trust the decision anyway (mark it guessed=True) rather than discarding.
            warnings.append(
                f"{cid}: adj merge {key}: {decision!r} != would_merge_to {would_merge_to!r} "
                f"with guessed=False -- accepting as guessed=True"
            )
            adj_out.append({"positions": list(key), "decision": decision, "guessed": True})
    for key in expected_amc:
        if key not in seen_a:
            warnings.append(f"{cid}: adj merge {key} missing -- UNCHANGED")
            adj_out.append({"positions": list(key), "decision": "UNCHANGED", "guessed": False})

    return {
        "chunk_id":                   cid,
        "resolutions":                res_out,
        "split_resolutions":          split_out,
        "adjacent_merge_resolutions": adj_out,
    }, warnings


def validate_batch_response(raw_text, batch):
    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict):
            # Single chunk response wrapped as object instead of array
            parsed = [parsed]
        if not isinstance(parsed, list):
            raise ValueError(f"Expected JSON array, got {type(parsed).__name__}")
    except Exception as e:
        print(f"  [PARSE FAIL] {e}")
        return [_all_unchanged(c) for c in batch], [f"JSON parse failed: {e}"]

    chunk_by_id = {c["chunk_id"]: c for c in batch}
    results = []
    all_warnings = []

    for item in parsed:
        cid = item.get("chunk_id")
        chunk = chunk_by_id.get(cid)
        if chunk is None:
            all_warnings.append(f"Unknown chunk_id in response: {cid!r} -- ignored")
            continue
        validated, warns = _validate_one(item, chunk)
        all_warnings.extend(warns)
        results.append(validated)

    seen_ids = {r["chunk_id"] for r in results}
    for chunk in batch:
        if chunk["chunk_id"] not in seen_ids:
            all_warnings.append(f"chunk {chunk['chunk_id']} missing from response -- UNCHANGED")
            results.append(_all_unchanged(chunk))

    return results, all_warnings

# ---------------------------------------------------------------------------
# API call + write
# ---------------------------------------------------------------------------

def process_batch(client, batch, out_f, model):
    time.sleep(CALL_DELAY)
    user_msg = build_user_message(batch)
    max_retries = 3

    for attempt in range(1, max_retries + 1):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_msg}],
            )
            raw = response.content[0].text.strip()

            # Strip markdown code fences if model wraps output
            if raw.startswith("```"):
                parts = raw.split("```")
                raw = parts[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()

            results, warns = validate_batch_response(raw, batch)
            if warns:
                for w in warns[:5]:   # cap verbose warn output
                    print(f"  [WARN] {w}")
                if len(warns) > 5:
                    print(f"  [WARN] ... {len(warns) - 5} more warnings for this batch")

            with write_lock:
                for res in results:
                    out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                out_f.flush()
            return len(results), 0

        except anthropic.RateLimitError:
            wait = 60 * attempt
            print(f"  [RATE LIMIT] attempt {attempt}/{max_retries} -- sleeping {wait}s")
            time.sleep(wait)
        except anthropic.APIStatusError as e:
            print(f"  [API ERROR {e.status_code}] attempt {attempt}: {e.message[:120]}")
            if attempt < max_retries:
                time.sleep(10 * attempt)
        except Exception as e:
            print(f"  [ERROR] attempt {attempt}: {e}")
            if attempt < max_retries:
                time.sleep(5 * attempt)

    # All retries failed
    with write_lock:
        for chunk in batch:
            out_f.write(json.dumps(_all_unchanged(chunk), ensure_ascii=False) + "\n")
        out_f.flush()
    return 0, len(batch)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Claude LLM-assist pass for telegram_s2")
    parser.add_argument("--workers",    type=int, default=DEFAULT_WORKERS,    help="Concurrent API workers")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Chunks per API call")
    parser.add_argument("--limit",      type=int, default=None,               help="Process at most N chunks (for testing)")
    parser.add_argument("--model",      default=DEFAULT_MODEL,                help="Claude model ID")
    args = parser.parse_args()

    try:
        client = anthropic.Anthropic()
    except Exception as e:
        print(f"[ERROR] Could not create Anthropic client: {e}")
        print("Ensure ANTHROPIC_API_KEY is set in your environment.")
        sys.exit(1)

    if not BATCH_FILE.exists():
        print(f"[ERROR] Batch file not found: {BATCH_FILE}")
        sys.exit(1)

    chunks = load_jsonl(BATCH_FILE)
    print(f"Loaded {len(chunks):,} chunks from batch file")

    already_done = load_already_done(RESOLUTIONS_FILE)
    print(f"{len(already_done):,} already resolved -- skipping")

    todo = [c for c in chunks if c.get("chunk_id") not in already_done]
    if args.limit:
        todo = todo[:args.limit]

    if not todo:
        print("Nothing to do -- all chunks already resolved.")
        return

    batches = [todo[i:i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    print(f"{len(todo):,} chunks remaining  →  {len(batches):,} API calls  "
          f"(workers={args.workers}, batch_size={args.batch_size}, model={args.model})\n")

    completed_chunks = 0
    failed_chunks    = 0
    completed_calls  = 0

    with open(RESOLUTIONS_FILE, "a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(process_batch, client, batch, out_f, args.model): batch
                for batch in batches
            }
            for future in as_completed(futures):
                try:
                    ok, fail = future.result()
                    completed_chunks += ok
                    failed_chunks    += fail
                    completed_calls  += 1
                    if completed_calls % 25 == 0 or completed_calls == len(batches):
                        pct = completed_calls / len(batches) * 100
                        print(
                            f"  Progress: {completed_calls:,}/{len(batches):,} calls  "
                            f"({pct:.0f}%)  chunks ok={completed_chunks:,} fail/unchanged={failed_chunks:,}"
                        )
                except Exception as e:
                    print(f"  [FATAL] unhandled future exception: {e}")
                    failed_chunks += len(futures[future])

    print(f"\n=== Done ===")
    print(f"  Chunks written OK : {completed_chunks:,}")
    print(f"  Chunks UNCHANGED  : {failed_chunks:,}")
    print(f"  Output            : {RESOLUTIONS_FILE}")
    print()
    print("Next steps:")
    print("  1. python scripts/spot_check_llm_assist.py --n 30 --only-with-changes")
    print("  2. python scripts/apply_llm_assist_resolutions.py")


if __name__ == "__main__":
    main()
