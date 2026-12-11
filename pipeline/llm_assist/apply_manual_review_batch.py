"""
Apply my (Claude's) manual constrained-selection review for chunks
92-149 of the telegram_s2 LLM-assist batch, appending to the existing
resolutions file (which already has chunks 0-91 from the background
Gemini run before it was stopped).

SAFETY NOTE: every decision below is either the ASCII literal
"CONFIRMED_CORRECT", "UNCHANGED", or "SELECT". Where "SELECT" is used,
this script resolves it by reading the REAL candidate text directly
from telegram_s2_llm_assist_batches.jsonl on disk -- no Ethiopic text
is hand-typed anywhere in this script. This deliberately avoids the
transcription-error risk that repeatedly showed up this session when
Ethiopic escapes/characters were typed by hand into scripts or tool
calls -- here there simply isn't any to get wrong.

Usage:
    python scripts/apply_manual_review_batch.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
SRC_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "telegram_s2"
BATCH_FILE = SRC_DIR / "telegram_s2_llm_assist_batches.jsonl"
OUT_RESOLUTIONS = SRC_DIR / "telegram_s2_llm_assist_resolutions.jsonl"

# My manual review decisions, chunks 92-149. SELECT = pick the single
# offered candidate that fit confidently; all other cases were either
# genuinely correct-as-written (CONFIRMED_CORRECT) or too uncertain to
# touch (UNCHANGED).
DECISIONS = {
"telegram_s2_excl_92": {0:"CONFIRMED_CORRECT",22:"CONFIRMED_CORRECT",36:"CONFIRMED_CORRECT",41:"CONFIRMED_CORRECT",50:"CONFIRMED_CORRECT",52:"CONFIRMED_CORRECT"},
"telegram_s2_excl_93": {0:"CONFIRMED_CORRECT",24:"UNCHANGED"},
"telegram_s2_excl_94": {0:"UNCHANGED",50:"CONFIRMED_CORRECT",73:"UNCHANGED",88:"CONFIRMED_CORRECT",103:"CONFIRMED_CORRECT"},
"telegram_s2_excl_95": {0:"CONFIRMED_CORRECT",11:"CONFIRMED_CORRECT",25:"CONFIRMED_CORRECT",37:"CONFIRMED_CORRECT",77:"CONFIRMED_CORRECT",88:"CONFIRMED_CORRECT",95:"CONFIRMED_CORRECT"},
"telegram_s2_excl_96": {0:"CONFIRMED_CORRECT",3:"UNCHANGED",15:"CONFIRMED_CORRECT",26:"CONFIRMED_CORRECT",27:"CONFIRMED_CORRECT",38:"CONFIRMED_CORRECT",44:"CONFIRMED_CORRECT",52:"CONFIRMED_CORRECT",56:"CONFIRMED_CORRECT",64:"CONFIRMED_CORRECT"},
"telegram_s2_excl_97": {0:"CONFIRMED_CORRECT",4:"CONFIRMED_CORRECT",28:"CONFIRMED_CORRECT",35:"CONFIRMED_CORRECT",36:"UNCHANGED",41:"CONFIRMED_CORRECT",43:"CONFIRMED_CORRECT",50:"CONFIRMED_CORRECT",68:"CONFIRMED_CORRECT",74:"CONFIRMED_CORRECT",78:"CONFIRMED_CORRECT",80:"CONFIRMED_CORRECT",86:"CONFIRMED_CORRECT"},
"telegram_s2_excl_98": {0:"CONFIRMED_CORRECT",6:"CONFIRMED_CORRECT",25:"CONFIRMED_CORRECT",43:"CONFIRMED_CORRECT",53:"CONFIRMED_CORRECT",61:"CONFIRMED_CORRECT",63:"CONFIRMED_CORRECT",65:"CONFIRMED_CORRECT",81:"CONFIRMED_CORRECT",83:"CONFIRMED_CORRECT",90:"CONFIRMED_CORRECT"},
"telegram_s2_excl_99": {0:"CONFIRMED_CORRECT",41:"CONFIRMED_CORRECT",54:"CONFIRMED_CORRECT"},
"telegram_s2_excl_100": {0:"CONFIRMED_CORRECT",23:"CONFIRMED_CORRECT",41:"UNCHANGED",71:"CONFIRMED_CORRECT",80:"CONFIRMED_CORRECT"},
"telegram_s2_excl_101": {0:"CONFIRMED_CORRECT",39:"CONFIRMED_CORRECT",51:"CONFIRMED_CORRECT"},
"telegram_s2_excl_102": {0:"CONFIRMED_CORRECT",15:"CONFIRMED_CORRECT",29:"CONFIRMED_CORRECT",43:"CONFIRMED_CORRECT",58:"CONFIRMED_CORRECT",68:"CONFIRMED_CORRECT",73:"CONFIRMED_CORRECT",83:"CONFIRMED_CORRECT",90:"CONFIRMED_CORRECT",96:"CONFIRMED_CORRECT"},
"telegram_s2_excl_103": {28:"UNCHANGED"},
"telegram_s2_excl_104": {40:"UNCHANGED",79:"SELECT"},
"telegram_s2_excl_105": {125:"CONFIRMED_CORRECT",143:"UNCHANGED"},
"telegram_s2_excl_106": {54:"UNCHANGED"},
"telegram_s2_excl_107": {1:"UNCHANGED",39:"CONFIRMED_CORRECT",41:"CONFIRMED_CORRECT",43:"CONFIRMED_CORRECT",90:"SELECT",119:"UNCHANGED"},
"telegram_s2_excl_108": {2:"UNCHANGED",5:"UNCHANGED"},
"telegram_s2_excl_109": {6:"UNCHANGED"},
"telegram_s2_excl_110": {40:"SELECT"},
"telegram_s2_excl_111": {1:"CONFIRMED_CORRECT",107:"SELECT",164:"SELECT",165:"CONFIRMED_CORRECT"},
"telegram_s2_excl_112": {5:"UNCHANGED",35:"SELECT",53:"UNCHANGED"},
"telegram_s2_excl_113": {12:"UNCHANGED",29:"UNCHANGED",30:"UNCHANGED",43:"UNCHANGED"},
"telegram_s2_excl_114": {35:"CONFIRMED_CORRECT"},
"telegram_s2_excl_115": {65:"UNCHANGED",83:"SELECT",136:"CONFIRMED_CORRECT",148:"UNCHANGED",257:"UNCHANGED"},
"telegram_s2_excl_116": {2:"UNCHANGED"},
"telegram_s2_excl_117": {29:"SELECT",38:"UNCHANGED"},
"telegram_s2_excl_118": {14:"CONFIRMED_CORRECT",27:"UNCHANGED",90:"CONFIRMED_CORRECT",113:"CONFIRMED_CORRECT",129:"CONFIRMED_CORRECT"},
"telegram_s2_excl_119": {15:"UNCHANGED"},
"telegram_s2_excl_120": {13:"UNCHANGED",44:"CONFIRMED_CORRECT",75:"CONFIRMED_CORRECT",76:"CONFIRMED_CORRECT"},
"telegram_s2_excl_121": {28:"CONFIRMED_CORRECT",29:"CONFIRMED_CORRECT",38:"CONFIRMED_CORRECT",48:"CONFIRMED_CORRECT",63:"CONFIRMED_CORRECT",68:"CONFIRMED_CORRECT",75:"CONFIRMED_CORRECT",79:"UNCHANGED",81:"UNCHANGED",85:"CONFIRMED_CORRECT"},
"telegram_s2_excl_122": {0:"CONFIRMED_CORRECT",22:"CONFIRMED_CORRECT",30:"CONFIRMED_CORRECT",40:"CONFIRMED_CORRECT",50:"CONFIRMED_CORRECT",74:"CONFIRMED_CORRECT"},
"telegram_s2_excl_123": {12:"CONFIRMED_CORRECT"},
"telegram_s2_excl_124": {26:"CONFIRMED_CORRECT",98:"SELECT"},
"telegram_s2_excl_125": {59:"CONFIRMED_CORRECT"},
"telegram_s2_excl_126": {6:"CONFIRMED_CORRECT",14:"SELECT",19:"UNCHANGED"},
"telegram_s2_excl_127": {49:"UNCHANGED"},
"telegram_s2_excl_128": {26:"UNCHANGED",122:"UNCHANGED"},
"telegram_s2_excl_129": {61:"CONFIRMED_CORRECT",63:"UNCHANGED"},
"telegram_s2_excl_130": {42:"CONFIRMED_CORRECT",68:"CONFIRMED_CORRECT"},
"telegram_s2_excl_131": {27:"CONFIRMED_CORRECT",62:"CONFIRMED_CORRECT"},
"telegram_s2_excl_132": {20:"CONFIRMED_CORRECT",51:"UNCHANGED",73:"CONFIRMED_CORRECT",100:"CONFIRMED_CORRECT",111:"CONFIRMED_CORRECT"},
"telegram_s2_excl_133": {43:"SELECT"},
"telegram_s2_excl_134": {65:"SELECT"},
"telegram_s2_excl_135": {64:"UNCHANGED"},
"telegram_s2_excl_136": {47:"SELECT"},
"telegram_s2_excl_137": {6:"SELECT",41:"SELECT"},
"telegram_s2_excl_138": {44:"SELECT",63:"CONFIRMED_CORRECT"},
"telegram_s2_excl_139": {54:"UNCHANGED",64:"UNCHANGED"},
"telegram_s2_excl_140": {36:"CONFIRMED_CORRECT"},
"telegram_s2_excl_141": {3:"CONFIRMED_CORRECT",4:"CONFIRMED_CORRECT",9:"SELECT",17:"CONFIRMED_CORRECT"},
"telegram_s2_excl_142": {4:"CONFIRMED_CORRECT",34:"CONFIRMED_CORRECT",42:"UNCHANGED",47:"UNCHANGED"},
"telegram_s2_excl_143": {108:"SELECT",111:"CONFIRMED_CORRECT",117:"CONFIRMED_CORRECT",148:"CONFIRMED_CORRECT"},
"telegram_s2_excl_144": {55:"UNCHANGED"},
"telegram_s2_excl_145": {11:"CONFIRMED_CORRECT",47:"UNCHANGED",61:"CONFIRMED_CORRECT"},
"telegram_s2_excl_146": {47:"UNCHANGED"},
"telegram_s2_excl_147": {20:"UNCHANGED"},
"telegram_s2_excl_148": {15:"CONFIRMED_CORRECT"},
"telegram_s2_excl_149": {17:"CONFIRMED_CORRECT"},
}


def load_jsonl(path):
    records = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                records[d["chunk_id"]] = d
    return records


def main():
    print("Loading batch file (source of truth for candidate text)...")
    batches = load_jsonl(BATCH_FILE)

    already_present = set()
    if OUT_RESOLUTIONS.exists():
        with open(OUT_RESOLUTIONS, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    already_present.add(json.loads(line)["chunk_id"])
    print(f"{len(already_present)} chunks already in resolutions file (won't duplicate)\n")

    written = 0
    skipped_dupe = 0
    warnings = []

    with open(OUT_RESOLUTIONS, "a", encoding="utf-8") as out_f:
        for chunk_id, pos_decisions in DECISIONS.items():
            if chunk_id in already_present:
                skipped_dupe += 1
                continue

            rec = batches.get(chunk_id)
            if rec is None:
                warnings.append(f"{chunk_id}: not found in batch file, skipping")
                continue

            candidates_by_pos = {fw["position"]: fw["candidates"] for fw in rec["flagged_words"]}
            resolutions = []
            for pos, decision in pos_decisions.items():
                if decision == "SELECT":
                    cands = candidates_by_pos.get(pos, [])
                    if not cands:
                        warnings.append(f"{chunk_id} pos={pos}: SELECT but no candidates -- forcing UNCHANGED")
                        decision = "UNCHANGED"
                    else:
                        decision = cands[0]
                resolutions.append({"position": pos, "decision": decision})

            expected = set(candidates_by_pos.keys())
            covered = set(pos_decisions.keys())
            if expected != covered:
                warnings.append(f"{chunk_id}: position mismatch, expected {expected}, got {covered}")

            out_f.write(json.dumps({"chunk_id": chunk_id, "resolutions": resolutions}, ensure_ascii=False) + "\n")
            written += 1

    print(f"Written: {written}  Skipped (already present): {skipped_dupe}")
    print(f"Warnings: {len(warnings)}")
    for w in warnings:
        print(" ", w)
    print(f"\nOutput: {OUT_RESOLUTIONS}")


if __name__ == "__main__":
    main()
