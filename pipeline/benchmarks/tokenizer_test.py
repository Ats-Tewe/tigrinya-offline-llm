from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")

test_texts = [
    "ከመይ ኣለኻ?",           # Tigrigna: How are you?
    "እንዴት ነህ?",            # Amharic: How are you?
    "መጽሓፍ ኣበይ ኣሎ?",       # Tigrigna: Where is the book?
    "መጽሐፉ የት ነው?",        # Amharic: Where is the book?
]

for text in test_texts:
    tokens = tokenizer.tokenize(text)
    print(f"{text}")
    print(f"  Tokens ({len(tokens)}): {tokens}")
    print()