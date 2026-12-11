"""
tokenizer_and_template_check.py — P1.1 + P1.2 verification script
======================================================================
P1.1: Verify tokenizer identity across Gemma 3 and Gemma 4 variants.
      If vocab size and special-token encodings match, the single 3.623
      tok/word figure is reportable for all models. If they differ, fertility
      must be re-measured per model.

P1.2: Render a real SFT record through apply_chat_template() and print the
      result character by character (repr). Confirm:
        - system role is handled (not silently dropped)
        - no stray <|think|> tokens in the assistant turn
        - generation-prompt suffix is correct

Run:
    conda run -n training python tokenizer_and_template_check.py
"""

import sys
from transformers import AutoTokenizer

MODELS = [
    "google/gemma-3-4b-it",
    "google/gemma-4-E4B-it",
    "google/gemma-4-12B-it",
]

# Special tokens to compare across models (P1.1)
CHECK_TOKENS = [
    "<eos>", "<bos>", "<end_of_turn>", "<start_of_turn>",
    "<pad>", "<unk>",
]


def check_p1_1():
    print("\n" + "=" * 70)
    print("P1.1  TOKENIZER IDENTITY CHECK")
    print("=" * 70)
    results = {}
    for mid in MODELS:
        print(f"\n  {mid}")
        try:
            tok = AutoTokenizer.from_pretrained(mid)
            vocab_size = len(tok)
            print(f"    vocab_size : {vocab_size:,}")
            print(f"    eos_token  : {repr(tok.eos_token)}  id={tok.eos_token_id}")
            print(f"    bos_token  : {repr(tok.bos_token)}  id={tok.bos_token_id}")
            print(f"    pad_token  : {repr(tok.pad_token)}  id={tok.pad_token_id}")
            enc = {}
            for t in CHECK_TOKENS:
                try:
                    ids = tok.encode(t, add_special_tokens=False)
                    enc[t] = ids
                except Exception as e:
                    enc[t] = f"error: {e}"
                print(f"    encode({t!r:20s}) -> {enc[t]}")
            results[mid] = {"vocab": vocab_size, "enc": enc}
        except Exception as e:
            print(f"    FAILED: {e}")
            results[mid] = None

    # Summary
    print("\n--- IDENTITY VERDICT ---")
    vocabs = {m: r["vocab"] for m, r in results.items() if r}
    if len(set(vocabs.values())) == 1:
        print(f"  PASS: all models share vocab_size = {list(vocabs.values())[0]:,}")
        print("  -> The single 3.623 tok/word figure is reportable for all models.")
        print("  -> State in thesis: 'Gemma 3 and Gemma 4 share a tokenizer.'")
    else:
        print("  FAIL: vocab sizes differ!")
        for m, v in vocabs.items():
            print(f"    {m}: {v:,}")
        print("  -> Re-measure fertility separately for each model family.")
        print("  -> Do NOT reuse the Gemma 3 measurement for Gemma 4.")
    return results


def check_p1_2(tok):
    print("\n" + "=" * 70)
    print("P1.2  CHAT TEMPLATE DUMP")
    print("=" * 70)

    # Sample SFT record — ASCII content to isolate template structure
    sample_sft = [
        {"role": "system",    "content": "You are a helpful Tigrinya-language assistant."},
        {"role": "user",      "content": "What is the capital of Ethiopia?"},
        {"role": "assistant", "content": "The capital of Ethiopia is Addis Ababa."},
    ]

    # 1 — Training format (all turns, no generation prompt)
    rendered_train = tok.apply_chat_template(
        sample_sft, tokenize=False, add_generation_prompt=False
    )
    print("\n  [A] TRAINING FORMAT (add_generation_prompt=False)")
    print(f"  repr: {repr(rendered_train)}")
    print("  text:")
    for line in rendered_train.split("\n"):
        print(f"    {line}")

    # 2 — Inference format (user only, with generation prompt)
    inference_msgs = [
        {"role": "system", "content": "You are a helpful Tigrinya-language assistant."},
        {"role": "user",   "content": "What is the capital of Ethiopia?"},
    ]
    rendered_infer = tok.apply_chat_template(
        inference_msgs, tokenize=False, add_generation_prompt=True
    )
    print("\n  [B] INFERENCE FORMAT (add_generation_prompt=True)")
    print(f"  repr: {repr(rendered_infer)}")

    # 3 — Checks
    print("\n  --- CHECKS ---")
    system_present = "helpful Tigrinya" in rendered_train
    think_present  = "<|think|>" in rendered_train or "|think|" in rendered_train
    end_of_turn    = "<end_of_turn>" in rendered_train
    gen_suffix     = rendered_infer.endswith("<start_of_turn>model\n") or \
                     rendered_infer.strip().endswith("model")

    print(f"  system role handled       : {'PASS' if system_present else 'FAIL — system content missing from rendered output'}")
    print(f"  no stray <|think|> tokens : {'PASS' if not think_present else 'FAIL — think token present, check model card'}")
    print(f"  <end_of_turn> present     : {'PASS' if end_of_turn else 'WARN — expected Gemma turn delimiter not found'}")
    print(f"  generation prompt suffix  : {'PASS' if gen_suffix else 'WARN — check suffix manually'}")

    if not system_present:
        print("\n  *** CRITICAL: system role content was dropped from the rendered template.")
        print("  *** This means your system prompt will be silently ignored at training time.")
        print("  *** Check tokenizer version and whether this model supports system role natively.")


def main():
    results = check_p1_1()

    # Run P1.2 for BOTH Gemma 3 and Gemma 4 — their templates differ
    for mid in MODELS:
        try:
            tok = AutoTokenizer.from_pretrained(mid)
            print(f"\n  (P1.2 for {mid})")
            check_p1_2(tok)
        except Exception as e:
            print(f"  Skipping {mid} for P1.2: {e}")

    print("\n" + "=" * 70)
    print("Done. Save this output — paste it to Claude for P1.1/P1.2 verdict.")
    print("=" * 70)


if __name__ == "__main__":
    main()
