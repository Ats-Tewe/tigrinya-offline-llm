"""
Run the LLM-assist pass over telegram_s2_llm_assist_batches.jsonl.
=====================================================================
Stage 4 of the telegram_s2 cleaning pipeline. Reads the batches
prepared by prepare_llm_assist_batch.py, sends each chunk to Gemini
via LLMAssistService (constrained candidate-selection, not open
rewriting -- see AI_Corpus_Editor/prompts/llm_assist_confusable_resolution.md),
and writes validated resolutions to
telegram_s2_llm_assist_resolutions.jsonl.

This does NOT modify the training corpus directly -- it only produces
a resolutions file. Run apply_llm_assist_resolutions.py afterward to
merge accepted resolutions into a final cleaned file, after spot-
checking a sample (same discipline as every other stage).

RESUMABLE: chunk_ids already present in the output file are skipped,
so this can be safely stopped and re-run (e.g. if a day's API quota
runs out -- see AI_Corpus_Editor's key rotation/quota handling, which
this script inherits).

Usage:
    python scripts/run_llm_assist_pass.py [--workers 10] [--limit 500]
"""

import sys
import json
import argparse
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(__file__).parent.parent
AI_CORPUS_EDITOR_DIR = ROOT / "AI_Corpus_Editor"
sys.path.insert(0, str(AI_CORPUS_EDITOR_DIR))

SRC_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "telegram_s2"
BATCH_FILE = SRC_DIR / "telegram_s2_llm_assist_batches.jsonl"
OUT_RESOLUTIONS = SRC_DIR / "telegram_s2_llm_assist_resolutions.jsonl"

write_lock = threading.Lock()
stop_event = threading.Event()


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


def process_one(service, chunk, out_f):
    if stop_event.is_set():
        return False
    result = service.resolve_chunk(chunk)
    if result is None:
        return False
    with write_lock:
        out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
        out_f.flush()
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None, help="Process at most N chunks (for testing before a full run)")
    args = parser.parse_args()

    from llm_assist_service import LLMAssistService
    from key_manager import APIKeyManager, DailyQuotaExhausted

    if not BATCH_FILE.exists():
        print(f"[ERROR] not found: {BATCH_FILE}")
        print("Run scripts/prepare_llm_assist_batch.py first.")
        sys.exit(1)

    chunks = load_jsonl(BATCH_FILE)
    print(f"Loaded {len(chunks):,} chunks from batch file")

    already_done = load_already_done(OUT_RESOLUTIONS)
    print(f"{len(already_done):,} chunks already resolved in a previous run -- skipping those\n")

    todo = [c for c in chunks if c.get("chunk_id") not in already_done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(todo):,} chunks to process this run (workers={args.workers})\n")

    if not todo:
        print("Nothing to do.")
        return

    key_manager = APIKeyManager()
    print(f"Loaded {len(key_manager.keys)} API key(s)\n")

    service = LLMAssistService(key_manager=key_manager)

    completed = 0
    failed = 0
    quota_exhausted = False

    with open(OUT_RESOLUTIONS, "a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(process_one, service, chunk, out_f): chunk for chunk in todo}
            for future in as_completed(futures):
                chunk = futures[future]
                try:
                    ok = future.result()
                    if ok:
                        completed += 1
                    else:
                        failed += 1
                except DailyQuotaExhausted:
                    # All keys have hit their 24-hour limit -- this will
                    # keep happening for every remaining chunk today, so
                    # stop cleanly here instead of letting every other
                    # in-flight/queued worker crash with the same error
                    # one at a time. stop_event tells not-yet-started
                    # workers to skip immediately rather than make a
                    # doomed API call.
                    if not quota_exhausted:
                        print("\n[STOPPING] All API keys have hit their 24-hour quota limit.")
                        print("This is expected for a long run -- re-run this exact command")
                        print("tomorrow (or whenever quotas reset) and it will resume exactly")
                        print("where it left off, thanks to the resumable chunk_id check.\n")
                    quota_exhausted = True
                    stop_event.set()
                    failed += 1
                except Exception as e:
                    print(f"  [ERROR] chunk {chunk.get('chunk_id')}: {e}")
                    failed += 1

                total_done = completed + failed
                if total_done % 50 == 0:
                    print(f"  Progress: {total_done:,}/{len(todo):,}  (completed={completed:,}, failed/skipped={failed:,})")

    print(f"\nDone this run. completed={completed:,}  failed/skipped={failed:,}")
    print(f"Output: {OUT_RESOLUTIONS}")
    if quota_exhausted:
        print("Stopped early: all keys hit their daily quota. Re-run this same command")
        print("later (after quotas reset) to continue automatically.")
    else:
        print("Failed/skipped chunks were NOT written -- re-running this script will retry them")
        print("(they stay in the 'still excluded' state until resolved).")


if __name__ == "__main__":
    main()
