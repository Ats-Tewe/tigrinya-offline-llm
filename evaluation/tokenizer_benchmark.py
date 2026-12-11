"""
tokenizer_benchmark.py — Tokenizer fertility benchmark for four candidate models
=====================================================================================
Measures how efficiently each tokenizer encodes real Tigrinya text (two registers)
versus an English baseline.  Outputs a JSON file and a markdown table.

Usage:
    python scripts/tokenizer_benchmark.py
    python scripts/tokenizer_benchmark.py --diagnostic   # no downloads, dry run
    python scripts/tokenizer_benchmark.py --root "F:\\Amharic - Tigrigna Project"

Output:
    data/model_selection/tokenizer_benchmark.json
    data/model_selection/tokenizer_benchmark.md

Six candidates:
    Qwen/Qwen3-4B
    Qwen/Qwen3-14B
    google/gemma-3-4b-it
    google/gemma-3-12b-it
    google/gemma-4-E4B-it   (8B total / ~4B effective MoE, Apache 2.0, not gated)
    google/gemma-4-12B-it   (12B, Apache 2.0, not gated)

Interpretation:
    tokens/word > 2.5  → tokenizer falls back to byte-level for Ethiopic;
                         each word costs ~3 tokens instead of ~1-2.
    A model with 2× better fertility is 2× faster at inference AND fits 2×
    more Tigrinya text in the same context window — this can outrank raw
    parameter count for low-resource deployment.

Standing rules honoured:
    - No Ethiopic text is hand-typed anywhere in this file.  Ethiopic script
      detection uses Unicode block ranges looked up by name at import time.
    - Original data files are never modified.
    - --diagnostic prints every action without downloading or writing anything.

NOTE — Gemma 3 models are gated on HuggingFace.
    If you get an authentication error run:  hf auth login
    Then accept the Gemma 3 licence at huggingface.co/google/gemma-3-4b-it
    One login covers both Gemma 3 sizes.

NOTE — Gemma 4 models (gemma-4-E4B-it, gemma-4-12B-it) are Apache 2.0.
    No gating, no licence acceptance required.
    Tokenizer-only download requires transformers >= 4.52 (gemma4 architecture).
    If you see "unknown model type", upgrade: pip install -U transformers
"""

import os
import re
import sys
import json
import argparse
import unicodedata
from pathlib import Path

# ── constants ──────────────────────────────────────────────────────────────────

CANDIDATES = [
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-14B",
    "google/gemma-3-4b-it",
    "google/gemma-3-12b-it",
    "google/gemma-4-E4B-it",
    "google/gemma-4-12B-it",
]

SAMPLE_BYTES   = 200_000   # ~200 kB per Tigrinya source
EN_SAMPLE_BYTES = 200_000  # same for English baseline
ANSWER_WORDS   = 150       # reference answer length for projection
CHUNK_CHARS    = 50_000    # tokenise in chunks to avoid model max-length limits
MIN_ETH_RATIO  = 0.5       # skip records that are mostly non-Tigrinya
MIN_RECORD_LEN = 30        # skip very short records

# ── Ethiopic script detection ──────────────────────────────────────────────────
# Ranges from Unicode standard — never hand-typed.
_ETHIOPIC_RANGES = [
    (0x1200, 0x137F),   # Ethiopic
    (0x1380, 0x139F),   # Ethiopic Supplement
    (0x2D80, 0x2DDF),   # Ethiopic Extended
    (0xAB01, 0xAB2F),   # Ethiopic Extended-A
]

def _is_ethiopic(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _ETHIOPIC_RANGES)

def ethiopic_ratio(text: str) -> float:
    non_space = [c for c in text if not c.isspace()]
    if not non_space:
        return 0.0
    return sum(_is_ethiopic(c) for c in non_space) / len(non_space)

# Ethiopic punctuation resolved by Unicode character name.
def _build_eth_punct() -> str:
    names = [
        "ETHIOPIC FULL STOP",
        "ETHIOPIC COMMA",
        "ETHIOPIC SEMICOLON",
        "ETHIOPIC COLON",
        "ETHIOPIC PREFACE COLON",
        "ETHIOPIC QUESTION MARK",
    ]
    result = ""
    for name in names:
        try:
            result += unicodedata.lookup(name)
        except KeyError:
            pass  # not all Unicode versions have every name
    return result

_ETH_PUNCT = _build_eth_punct()
_STRIP_CHARS = _ETH_PUNCT + '.,!?:;()[]{}"\'\u2019\u2018\u201c\u201d\xab\xbb'


# ── text utilities ─────────────────────────────────────────────────────────────

def word_count(text: str) -> int:
    """Whitespace-split word count after stripping punctuation."""
    return sum(1 for tok in text.split() if tok.strip(_STRIP_CHARS))

def char_count(text: str) -> int:
    """Non-whitespace character count."""
    return sum(1 for c in text if not c.isspace())


# ── data loading ───────────────────────────────────────────────────────────────

def load_tigrinya_jsonl(path: Path, max_bytes: int) -> str:
    """Sample ~max_bytes of clean Tigrinya text from a training-ready JSONL."""
    parts = []
    total = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if total >= max_bytes:
                break
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = rec.get("text") or rec.get("content") or ""
            if not isinstance(text, str):
                continue
            text = text.strip()
            if len(text) < MIN_RECORD_LEN:
                continue
            if ethiopic_ratio(text) < MIN_ETH_RATIO:
                continue   # skip OCR garbage / mostly-non-Tigrinya records
            parts.append(text)
            total += len(text.encode("utf-8"))
    return "\n".join(parts)


def load_english_from_group_d(path: Path, max_bytes: int) -> str:
    """Extract English source sentences from group_d translation pairs.

    The user turn contains an instruction line (Tigrinya or English) followed
    by the English text to translate.  Lines that are predominantly Ethiopic
    script are the instruction; lines that are predominantly Latin are the
    English payload.  We keep only the latter.
    """
    parts = []
    total = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if total >= max_bytes:
                break
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            messages = rec.get("messages", [])
            user_content = next(
                (m.get("content", "") for m in messages if m.get("role") == "user"),
                "",
            )
            # Keep only lines with <10% Ethiopic characters (i.e. English lines)
            en_lines = [
                ln for ln in user_content.splitlines()
                if ln.strip() and ethiopic_ratio(ln) < 0.1 and len(ln.strip()) > 15
            ]
            if not en_lines:
                continue
            en_text = " ".join(en_lines)
            parts.append(en_text)
            total += len(en_text.encode("utf-8"))
    return "\n".join(parts)


# ── tokenizer utilities ────────────────────────────────────────────────────────

def tokenize_in_chunks(tokenizer, text: str, chunk_chars: int = CHUNK_CHARS) -> int:
    """Tokenise text in chunks to avoid hitting model max_length limits.
    Returns total token count (no special tokens added).
    """
    total = 0
    for start in range(0, len(text), chunk_chars):
        chunk = text[start : start + chunk_chars]
        ids = tokenizer(chunk, add_special_tokens=False)["input_ids"]
        total += len(ids)
    return total


def get_tokenizer_fingerprint(tokenizer) -> str:
    """A short string identifying the tokenizer's type and vocab size.
    Used to detect when two model IDs share the same tokenizer.
    """
    tok_type = type(tokenizer).__name__
    vocab = getattr(tokenizer, "vocab_size", 0) or len(tokenizer)
    return f"{tok_type}:{vocab}"


# ── main benchmark logic ───────────────────────────────────────────────────────

def run_benchmark(args):
    root = Path(args.root)

    # Source paths
    bbc_path = (
        root
        / "data/consolidated/ALL_TRAINING_READY/tigrinya/BBC_Tigrinya"
        / "bbc_tigrinya_training_ready.jsonl"
    )
    chilot_path = (
        root
        / "data/consolidated/ALL_TRAINING_READY/tigrinya/Chilot_Laws"
        / "chilot_laws_training_ready.jsonl"
    )
    group_d_path = root / "data/sft_output/group_d_translation_pairs.jsonl"
    out_dir = root / "data/model_selection"

    # Verify sources exist
    missing = [p for p in [bbc_path, chilot_path, group_d_path] if not p.exists()]
    if missing:
        print("ERROR — missing source files:")
        for p in missing:
            print(f"  {p}")
        sys.exit(1)

    print("=" * 70)
    print("tokenizer_benchmark.py — Tigrinya tokenizer fertility")
    print("=" * 70)

    if args.diagnostic:
        print("\n[DIAGNOSTIC MODE — no downloads, no writes]\n")

    # ── load text ──────────────────────────────────────────────────────────────
    print("Loading text samples...")

    bbc_text = load_tigrinya_jsonl(bbc_path, SAMPLE_BYTES)
    print(f"  BBC_Tigrinya  : {len(bbc_text):,} chars | "
          f"{word_count(bbc_text):,} words | "
          f"Ethiopic ratio {ethiopic_ratio(bbc_text):.1%}")

    chilot_text = load_tigrinya_jsonl(chilot_path, SAMPLE_BYTES)
    print(f"  Chilot_Laws   : {len(chilot_text):,} chars | "
          f"{word_count(chilot_text):,} words | "
          f"Ethiopic ratio {ethiopic_ratio(chilot_text):.1%}")

    en_text = load_english_from_group_d(group_d_path, EN_SAMPLE_BYTES)
    print(f"  English (group_d): {len(en_text):,} chars | "
          f"{word_count(en_text):,} words")

    if not bbc_text or not chilot_text or not en_text:
        print("ERROR — one or more samples is empty.  Check file paths above.")
        sys.exit(1)

    if args.diagnostic:
        print("\nWould benchmark these tokenizers:")
        for c in CANDIDATES:
            print(f"  {c}")
        print("\nNo downloads performed in --diagnostic mode.  Exiting.")
        return

    # ── benchmark each tokenizer ───────────────────────────────────────────────
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("\nERROR: transformers not installed.")
        print("  Run:  pip install transformers")
        sys.exit(1)

    results = []
    seen_fingerprints = {}   # fingerprint → first model_id that had it

    for model_id in CANDIDATES:
        print(f"\n{'─'*60}")
        print(f"  Model: {model_id}")

        try:
            tok = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True,
            token=args.token if hasattr(args, "token") else None,
        )
        except Exception as e:
            err = str(e)
            print(f"  FAILED to load tokenizer: {err}")
            if "gated" in err.lower() or "401" in err or "403" in err:
                print("  → Accept the model licence at huggingface.co and run: hf auth login")
            results.append({
                "model_id": model_id,
                "error": err,
            })
            continue

        fp = get_tokenizer_fingerprint(tok)
        if fp in seen_fingerprints:
            print(f"  NOTE: identical tokenizer to {seen_fingerprints[fp]} "
                  f"({fp}) — copying results.")
            twin = next(r for r in results if r.get("model_id") == seen_fingerprints[fp])
            entry = dict(twin)
            entry["model_id"] = model_id
            entry["identical_tokenizer_to"] = seen_fingerprints[fp]
            results.append(entry)
            continue

        seen_fingerprints[fp] = model_id
        vocab = tok.vocab_size or len(tok)
        print(f"  Vocab size: {vocab:,} | type: {type(tok).__name__}")

        # BBC Tigrinya (news register)
        bbc_words = word_count(bbc_text)
        bbc_chars = char_count(bbc_text)
        bbc_tokens = tokenize_in_chunks(tok, bbc_text)
        bbc_tpw = bbc_tokens / bbc_words if bbc_words else 0
        bbc_tpc = bbc_tokens / bbc_chars if bbc_chars else 0
        print(f"  BBC (news)   : {bbc_tokens:,} tokens / {bbc_words:,} words "
              f"= {bbc_tpw:.3f} tok/word")

        # Chilot_Laws (legal register)
        ch_words = word_count(chilot_text)
        ch_chars = char_count(chilot_text)
        ch_tokens = tokenize_in_chunks(tok, chilot_text)
        ch_tpw = ch_tokens / ch_words if ch_words else 0
        ch_tpc = ch_tokens / ch_chars if ch_chars else 0
        print(f"  Chilot (legal): {ch_tokens:,} tokens / {ch_words:,} words "
              f"= {ch_tpw:.3f} tok/word")

        # English baseline
        en_words = word_count(en_text)
        en_chars = char_count(en_text)
        en_tokens = tokenize_in_chunks(tok, en_text)
        en_tpw = en_tokens / en_words if en_words else 0
        print(f"  English      : {en_tokens:,} tokens / {en_words:,} words "
              f"= {en_tpw:.3f} tok/word")

        fertility_ratio = bbc_tpw / en_tpw if en_tpw else 0
        tokens_per_answer = round(ANSWER_WORDS * bbc_tpw)

        print(f"  Fertility ratio (TI/EN): {fertility_ratio:.2f}×")
        print(f"  Tokens in a {ANSWER_WORDS}-word Tigrinya answer: {tokens_per_answer}")

        results.append({
            "model_id":    model_id,
            "vocab_size":  vocab,
            "tokenizer":   type(tok).__name__,
            "fingerprint": fp,
            "bbc": {
                "words":        bbc_words,
                "chars":        bbc_chars,
                "tokens":       bbc_tokens,
                "tok_per_word": round(bbc_tpw, 4),
                "tok_per_char": round(bbc_tpc, 4),
            },
            "chilot": {
                "words":        ch_words,
                "chars":        ch_chars,
                "tokens":       ch_tokens,
                "tok_per_word": round(ch_tpw, 4),
                "tok_per_char": round(ch_tpc, 4),
            },
            "english": {
                "words":        en_words,
                "chars":        en_chars,
                "tokens":       en_tokens,
                "tok_per_word": round(en_tpw, 4),
            },
            "fertility_ratio_ti_en":    round(fertility_ratio, 3),
            "tokens_per_150w_answer":   tokens_per_answer,
        })

    # ── write outputs ──────────────────────────────────────────────────────────
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "tokenizer_benchmark.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nJSON written → {json_path}")

    md_path = out_dir / "tokenizer_benchmark.md"
    _write_markdown(md_path, results)
    print(f"Markdown written → {md_path}")

    _print_summary(results)


def _write_markdown(path: Path, results: list):
    lines = [
        "# Tokenizer Fertility Benchmark — Tigrinya LLM",
        "",
        "Measured on ~200 kB of real Tigrinya per source (BBC_Tigrinya news register "
        "and Chilot_Laws legal register) plus an English baseline from group_d "
        "translation pairs.",
        "",
        "**Threshold:** tok/word > 2.5 → byte-level fallback; 2× the tokens = 2× slower "
        "inference and half the usable context window.",
        "",
        "## Results",
        "",
        "| Model | Vocab | BBC tok/word | Chilot tok/word | EN tok/word | "
        "Fertility ratio (TI/EN) | Tokens per 150-word answer |",
        "|-------|-------|--------------|-----------------|-------------|"
        "------------------------|---------------------------|",
    ]

    for r in results:
        if "error" in r and "bbc" not in r:
            lines.append(f"| {r['model_id']} | — | ERROR | ERROR | ERROR | — | — |")
            continue
        twin = r.get("identical_tokenizer_to", "")
        note = f" *(= {twin})*" if twin else ""
        lines.append(
            f"| {r['model_id']}{note} "
            f"| {r.get('vocab_size', '—'):,} "
            f"| {r['bbc']['tok_per_word']:.3f} "
            f"| {r['chilot']['tok_per_word']:.3f} "
            f"| {r['english']['tok_per_word']:.3f} "
            f"| {r['fertility_ratio_ti_en']:.2f}× "
            f"| {r['tokens_per_150w_answer']} |"
        )

    lines += [
        "",
        "## Seconds-per-answer projection",
        "",
        "Fill in the tok/s column from Phase 1b (CPU latency benchmark).",
        "",
        "| Model | Tokens/150-word answer | CPU tok/s | Seconds per answer |",
        "|-------|------------------------|-----------|-------------------|",
    ]
    for r in results:
        if "tokens_per_150w_answer" not in r:
            continue
        lines.append(
            f"| {r['model_id']} | {r['tokens_per_150w_answer']} | *(measure)* | *(calculate)* |"
        )

    lines += [
        "",
        "## Decision guide",
        "",
        "- **< 2.0 tok/word** — excellent Ethiopic coverage; pick this model if "
        "fertility is the deciding factor.",
        "- **2.0 – 2.5 tok/word** — acceptable; comparable to multilingual models "
        "on other scripts.",
        "- **> 2.5 tok/word** — byte-level fallback; expect ~3× context cost and "
        "slower inference for Tigrinya text.",
        "",
        "A model with 2× better fertility fits 2× more Tigrinya text in the same "
        "context window, which matters for summarisation and long-document tasks.",
    ]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _print_summary(results: list):
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    valid = [r for r in results if "bbc" in r]
    if not valid:
        print("No successful results.")
        return

    best = min(valid, key=lambda r: r["bbc"]["tok_per_word"])
    worst = max(valid, key=lambda r: r["bbc"]["tok_per_word"])

    print(f"\n{'Model':<40} {'BBC tok/word':>12} {'Ratio TI/EN':>12} "
          f"{'Tok/150w ans':>13}")
    print("-" * 80)
    for r in valid:
        twin = " (= " + r["identical_tokenizer_to"] + ")" if "identical_tokenizer_to" in r else ""
        name = r["model_id"].split("/")[-1] + twin
        print(f"  {name:<38} {r['bbc']['tok_per_word']:>12.3f} "
              f"{r['fertility_ratio_ti_en']:>12.2f}× "
              f"{r['tokens_per_150w_answer']:>13}")

    print()
    print(f"Best fertility  : {best['model_id']} "
          f"({best['bbc']['tok_per_word']:.3f} tok/word)")
    print(f"Worst fertility : {worst['model_id']} "
          f"({worst['bbc']['tok_per_word']:.3f} tok/word)")

    ratio = worst["bbc"]["tok_per_word"] / best["bbc"]["tok_per_word"]
    if ratio > 1.1:
        print(f"\nFertility gap: {ratio:.1f}×  — the worse tokenizer costs "
              f"{ratio:.1f}× more tokens per Tigrinya word, meaning "
              f"{ratio:.1f}× slower inference and {ratio:.1f}× smaller "
              f"effective context window for the same model size.")
    else:
        print(f"\nFertility gap is small ({ratio:.2f}×) — tokenizer alone is not "
              f"a deciding factor; fall back to Phase 1b latency numbers.")

    print()
    flag = [r for r in valid if r["bbc"]["tok_per_word"] > 2.5]
    if flag:
        print("WARNING — the following models exceed the 2.5 tok/word threshold:")
        for r in flag:
            print(f"  {r['model_id']} ({r['bbc']['tok_per_word']:.3f})")
    else:
        print("All models are within the 2.5 tok/word threshold.")


# ── entry point ────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Tokenizer fertility benchmark for Tigrinya LLM candidate models"
    )
    p.add_argument(
        "--root",
        default=str(Path(__file__).resolve().parent.parent),
        help="Project root directory (default: parent of scripts/)",
    )
    p.add_argument(
        "--diagnostic",
        action="store_true",
        help="Dry run — print what would be done without downloading or writing anything",
    )
    p.add_argument(
        "--token",
        default=None,
        help="HuggingFace token (alternative to hf auth login)",
    )
    args = p.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
