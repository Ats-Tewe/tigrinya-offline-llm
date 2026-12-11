"""
Apply validated LLM-assist resolutions to produce final cleaned text.
=====================================================================
Stage 5 (final) of the LLM-assist pipeline. Merges
{source}_llm_assist_resolutions.jsonl back into the original chunk
text from {source}_llm_assist_batches.jsonl.

Handles THREE independent task types per chunk:
  - resolutions: confusable-word fixes
  - split_resolutions: merge-word splits -- a position that gets split
    turns into MULTIPLE output tokens instead of one
  - adjacent_merge_resolutions: over-split fixes (new) -- TWO adjacent
    positions get collapsed into ONE output token instead of two

All three are applied together in a single position-by-position pass
so splits and merges interacting near each other are handled correctly
(e.g. a split three tokens away from a merge doesn't confuse the
other's position bookkeeping, since both are resolved against the
ORIGINAL token index before any expansion/collapse happens).

A chunk is only accepted into the final output if EVERY flagged word,
merge candidate, AND adjacent-merge candidate in it was resolved (no
"UNCHANGED" remaining anywhere) -- a chunk with even one still-
unresolved item still contains known corruption, so it's kept in a
separate "still excluded" file rather than entering the training
corpus half-fixed.

Usage:
    python scripts/apply_llm_assist_resolutions.py --source telegram_s2
    python scripts/apply_llm_assist_resolutions.py --source various_s2
    python scripts/apply_llm_assist_resolutions.py --source various_left_s2
    python scripts/apply_llm_assist_resolutions.py --source chilot_laws
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent


def resolve_paths(source: str, file_prefix: str | None = None):
    prefix = file_prefix or source
    src_dir = ROOT / "data" / "cleaned" / "final" / "tigrinya" / source
    return (
        src_dir,
        src_dir / f"{prefix}_llm_assist_batches.jsonl",
        src_dir / f"{prefix}_llm_assist_resolutions.jsonl",
        src_dir / f"{prefix}_LLM_ASSISTED_CLEANED.jsonl",
        src_dir / f"{prefix}_still_excluded_after_llm_assist.jsonl",
        prefix,
    )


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


def apply_resolutions(text, flagged_words, resolutions_by_position,
                       merge_candidates, splits_by_position,
                       adjacent_merge_candidates, adjacent_by_first_position):
    tokens = text.split()
    n = len(tokens)

    # Per-position output: None (leave as-is), a single replacement
    # string, a list of strings (a split into multiple tokens), or the
    # special marker "__SKIP__" (this position was absorbed into an
    # adjacent-merge at the position before it, so it produces no
    # output token of its own).
    output_for_position = {}

    for fw in flagged_words:
        pos = fw["position"]
        if pos >= n:
            continue
        decision = resolutions_by_position.get(pos)
        if decision and decision not in ("UNCHANGED", "CONFIRMED_CORRECT"):
            output_for_position[pos] = decision

    for mc in merge_candidates:
        pos = mc["position"]
        if pos >= n:
            continue
        decision = splits_by_position.get(pos)
        if decision and decision not in ("UNCHANGED", "NOT_A_MERGE"):
            output_for_position[pos] = decision.split()

    for amc in adjacent_merge_candidates:
        pos_a, pos_b = amc["positions"]
        if pos_a >= n or pos_b >= n:
            continue
        decision = adjacent_by_first_position.get(pos_a)
        if decision and decision not in ("UNCHANGED", "NOT_A_MERGE"):
            output_for_position[pos_a] = decision  # merged word replaces the first token
            output_for_position[pos_b] = "__SKIP__"  # second token contributes nothing

    new_tokens = []
    for i, tok in enumerate(tokens):
        replacement = output_for_position.get(i)
        if replacement is None:
            new_tokens.append(tok)
        elif replacement == "__SKIP__":
            continue
        elif isinstance(replacement, list):
            new_tokens.extend(replacement)
        else:
            new_tokens.append(replacement)

    return " ".join(new_tokens)


def main():
    parser = argparse.ArgumentParser(description="Apply LLM-assist resolutions to a source")
    parser.add_argument("--source", required=True,
                        help="folder name under data/cleaned/final/tigrinya/, "
                             "e.g. telegram_s2, various_s2, Chilot_Laws")
    parser.add_argument("--file-prefix",
                        help="file basename prefix when it differs from --source folder name, "
                             "e.g. --source Chilot_Laws --file-prefix chilot_laws")
    args = parser.parse_args()

    src_dir, batch_file, resolutions_file, out_cleaned, out_excluded, prefix = \
        resolve_paths(args.source, args.file_prefix)

    if not batch_file.exists() or not resolutions_file.exists():
        print(f"[ERROR] missing batch file or resolutions file in {src_dir}")
        print("Expected:")
        print(f"  {batch_file}")
        print(f"  {resolutions_file}")
        return

    batches = {b["chunk_id"]: b for b in load_jsonl(batch_file)}
    resolutions = load_jsonl(resolutions_file)
    print(f"{len(batches):,} chunks in batch file, {len(resolutions):,} resolution records\n")

    fully_resolved = 0
    partially_resolved = 0
    words_fixed = 0
    words_confirmed_correct = 0
    words_split = 0
    words_adjacent_merged = 0

    with open(out_cleaned, "w", encoding="utf-8") as clean_f, \
         open(out_excluded, "w", encoding="utf-8") as excl_f:

        for res in resolutions:
            chunk_id = res.get("chunk_id")
            batch = batches.get(chunk_id)
            if batch is None:
                continue

            resolutions_by_position = {r["position"]: r["decision"] for r in res.get("resolutions", [])}
            splits_by_position = {r["position"]: r["decision"] for r in res.get("split_resolutions", [])}
            adjacent_by_first_position = {
                r["positions"][0]: r["decision"] for r in res.get("adjacent_merge_resolutions", [])
            }

            flagged_words = batch.get("flagged_words", [])
            merge_candidates = batch.get("merge_candidates", [])
            adjacent_merge_candidates = batch.get("adjacent_merge_candidates", [])

            all_words_resolved = all(
                resolutions_by_position.get(fw["position"], "UNCHANGED") != "UNCHANGED"
                for fw in flagged_words
            )
            all_merges_resolved = all(
                splits_by_position.get(mc["position"], "UNCHANGED") != "UNCHANGED"
                for mc in merge_candidates
            )
            all_adjacent_resolved = all(
                adjacent_by_first_position.get(amc["positions"][0], "UNCHANGED") != "UNCHANGED"
                for amc in adjacent_merge_candidates
            )
            all_resolved = all_words_resolved and all_merges_resolved and all_adjacent_resolved

            new_text = apply_resolutions(
                batch["text"], flagged_words, resolutions_by_position,
                merge_candidates, splits_by_position,
                adjacent_merge_candidates, adjacent_by_first_position
            )

            for d in resolutions_by_position.values():
                if d == "CONFIRMED_CORRECT":
                    words_confirmed_correct += 1
                elif d != "UNCHANGED":
                    words_fixed += 1
            for d in splits_by_position.values():
                if d not in ("UNCHANGED", "NOT_A_MERGE"):
                    words_split += 1
            for d in adjacent_by_first_position.values():
                if d not in ("UNCHANGED", "NOT_A_MERGE"):
                    words_adjacent_merged += 1

            original_record = batch.get("original_record", {})
            rec_out = dict(original_record)
            rec_out["text"] = new_text

            has_any_task = bool(flagged_words) or bool(merge_candidates) or bool(adjacent_merge_candidates)
            if all_resolved and has_any_task:
                clean_f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                fully_resolved += 1
            else:
                excl_f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                partially_resolved += 1

    print(f"Fully resolved (all tasks accepted): {fully_resolved:,} chunks -> {out_cleaned}")
    print(f"Still has genuinely unresolved items: {partially_resolved:,} chunks -> {out_excluded}")
    print(f"Words actually corrected (candidate substituted): {words_fixed:,}")
    print(f"Words confirmed already-correct (false-positive flags, no text change): {words_confirmed_correct:,}")
    print(f"Merged words successfully split: {words_split:,}")
    print(f"Over-split words successfully re-merged: {words_adjacent_merged:,}")
    print(f"\nNext: spot-check a random sample of {out_cleaned.name} before combining")
    print(f"it with {prefix}_CLEANED_v2.jsonl into the final training corpus.")


if __name__ == "__main__":
    main()
