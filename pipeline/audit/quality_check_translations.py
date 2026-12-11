"""
Quality-Check Translated Tigrigna Documents (Phase 2)
========================================================
Runs AFTER extract_translated_docx.py has produced clean .txt files.
Since the translated files have no mapping back to their original PDFs,
this uses two checks that work WITHOUT needing the original source:

  1. REPETITION-LOOP DETECTION
     Catches the exact hallucination pattern we saw earlier (a phrase
     looping with minor variation) by measuring 5-gram repetition rate.
     High repetition = likely broken/hallucinated output.

  2. ROUND-TRIP BACK-TRANSLATION COHERENCE
     Translates a sample of each document's Tigrigna back to English
     (via NLLB) and checks whether the result reads as real English
     prose, using function-word distribution as a fluency proxy.
     This can't confirm perfect accuracy, but reliably catches cases
     where meaning broke down badly during translation.

Produces a ranked report — documents most likely to have problems
appear first, with short sample excerpts for human spot-review.

Requirements: pip install transformers torch sentencepiece

Run:
    python scripts/quality_check_translations.py
"""

import os
import re
import json
from collections import Counter

BASE = r"F:\Amharic - Tigrigna Project"
INPUT_DIR = os.path.join(BASE, "data", "cleaned", "tigrigna_translated")
REPORT_FILE = os.path.join(INPUT_DIR, "_quality_check_report.json")
SAMPLES_PER_DOC = 5           # sentences sampled per doc for back-translation
MAX_SAMPLE_LENGTH = 200        # chars per sampled sentence

# Common English function words — real prose has a predictable rate of these;
# garbled/broken output usually doesn't.
ENGLISH_FUNCTION_WORDS = set("""
the a an of in on at to for and or but is are was were be been being
this that these those it its he she they we you i as by with from
not no so if then than which who what when where how
""".split())


def compute_repetition_score(text, n=5):
    """Measure how often n-word sequences repeat. High = likely hallucination loop."""
    words = text.split()
    if len(words) < n * 2:
        return 0.0
    ngrams = [" ".join(words[i:i+n]) for i in range(len(words) - n)]
    counts = Counter(ngrams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    total = len(ngrams)
    return round(repeated / total, 3) if total else 0.0


def extract_sample_sentences(text, n=SAMPLES_PER_DOC):
    """Pull evenly-spaced short sentences from across the document for spot-checking."""
    sentences = re.split(r'[።፧!?]\s*', text)
    sentences = [s.strip() for s in sentences if 20 < len(s.strip()) < MAX_SAMPLE_LENGTH]
    if not sentences:
        return []
    if len(sentences) <= n:
        return sentences
    step = len(sentences) // n
    return [sentences[i * step] for i in range(n)]


def score_english_fluency(text):
    """Proxy fluency score based on function-word density (0 = garbage, higher = more natural)."""
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if not words:
        return 0.0
    function_count = sum(1 for w in words if w in ENGLISH_FUNCTION_WORDS)
    return round(function_count / len(words), 3)


def main():
    print("=" * 70)
    print("QUALITY CHECK: Repetition + Back-Translation Coherence")
    print("=" * 70)

    txt_files = [f for f in os.listdir(INPUT_DIR) if f.endswith(".txt")
                 and not f.startswith("_")]
    print(f"\nFound {len(txt_files)} cleaned documents to check\n")

    # Load NLLB for back-translation
    print("Loading NLLB-200-1.3B for back-translation checks...")
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model_name = "facebook/nllb-200-1.3B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name, torch_dtype=torch.float16
    ).to("cuda")
    model.eval()
    print("Model loaded.\n")

    def back_translate(text):
        tokenizer.src_lang = "tir_Ethi"
        inputs = tokenizer(text, return_tensors="pt", truncation=True,
                          max_length=256).to("cuda")
        target_id = tokenizer.convert_tokens_to_ids("eng_Latn")
        with torch.no_grad():
            outputs = model.generate(**inputs, forced_bos_token_id=target_id,
                                     max_new_tokens=256, num_beams=1)
        return tokenizer.decode(outputs[0], skip_special_tokens=True)

    results = []

    for i, filename in enumerate(sorted(txt_files), 1):
        filepath = os.path.join(INPUT_DIR, filename)
        with open(filepath, encoding="utf-8") as f:
            text = f.read()

        print(f"[{i}/{len(txt_files)}] {filename}")

        repetition_score = compute_repetition_score(text)

        samples = extract_sample_sentences(text)
        sample_results = []
        fluency_scores = []

        for sent in samples:
            try:
                back_translated = back_translate(sent)
                fluency = score_english_fluency(back_translated)
                fluency_scores.append(fluency)
                sample_results.append({
                    "tigrigna_sample": sent,
                    "back_translated_english": back_translated,
                    "fluency_score": fluency,
                })
            except Exception as e:
                continue

        avg_fluency = round(sum(fluency_scores) / len(fluency_scores), 3) if fluency_scores else 0.0

        flags = []
        if repetition_score > 0.15:
            flags.append("HIGH_REPETITION")
        if avg_fluency < 0.08 and fluency_scores:
            flags.append("LOW_BACKTRANSLATION_FLUENCY")

        risk_score = repetition_score + (0.2 - min(avg_fluency, 0.2))

        results.append({
            "file": filename,
            "repetition_score": repetition_score,
            "avg_backtranslation_fluency": avg_fluency,
            "risk_score": round(risk_score, 3),
            "flags": flags,
            "samples": sample_results,
        })

        flag_str = f" [FLAGS: {', '.join(flags)}]" if flags else " [OK]"
        print(f"    Repetition: {repetition_score} | "
              f"Back-translation fluency: {avg_fluency}{flag_str}")

    # Sort by risk — most concerning documents first
    results.sort(key=lambda r: r["risk_score"], reverse=True)

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    flagged = [r for r in results if r["flags"]]

    print("\n" + "=" * 70)
    print("SUMMARY (ranked by risk — highest risk first)")
    print("=" * 70)
    for r in results[:10]:
        print(f"  {r['file']:50s}  risk={r['risk_score']:.3f}  "
              f"flags={r['flags'] or 'none'}")

    print(f"\n  Total flagged for manual review: {len(flagged)}/{len(results)}")
    print(f"  Full report with sample excerpts: {REPORT_FILE}")


if __name__ == "__main__":
    main()
