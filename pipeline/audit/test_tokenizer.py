from transformers import AutoTokenizer

models_to_test = [
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "google/gemma-2-2b-it",
]

test_sentences = [
    ("Tigrigna", "ከመይ ኣለኻ? ጽቡቕ ኣለኹ ኣመስግነ።"),
    ("Amharic", "እንዴት ነህ? ደህና ነኝ እግዚአብሔር ይመስገን።"),
    ("Tigrigna", "እቲ መጽሓፍ ኣብ ጠረጴዛ ኣሎ። ክትወስዶ ትኽእል ኢኻ።"),
    ("Amharic", "መጽሐፉ ጠረጴዛ ላይ ነው። ልትወስደው ትችላለህ።"),
]

for model_name in models_to_test:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    for lang, text in test_sentences:
        tokens = tokenizer.tokenize(text)
        ratio = len(tokens) / len(text.split())
        print(f"  [{lang}] Words: {len(text.split())}, Tokens: {len(tokens)}, Ratio: {ratio:.1f}")