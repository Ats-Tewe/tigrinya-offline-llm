import re
import os

def smooth_for_pretraining(input_file, output_file, lang="amharic"):
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return

    print(f"Processing {input_file} for {lang.upper()} pre-training...")

    with open(input_file, 'r', encoding='utf-8') as f:
        text = f.read()

    # 1. Strip Table of Contents lines (dots replaced, then bare page-number-only lines removed)
    text = re.sub(r'\.{3,}', ' ', text)
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)

    # 2. Repair PDF Line Breaks
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
    text = re.sub(r'(?<![።！？?\n])\n(?![።！？?\n])', ' ', text)

    # 3. Clean Language Script Noise - retain only Ge'ez range
    if lang == "amharic":
        allowed_chars = r'[^ሀ-፿\d\s።፤፣፥፦፧፨]'
    else:  # tigrigna
        allowed_chars = r'[^ሀ-፿\d\s።፤፣፥፦፧፨!?！？]'

    text = re.sub(allowed_chars, '', text)

    # 4. Canonical Orthographic Normalization
    text = re.sub(r'፡', ' ', text)
    text = re.sub(r'ሠ', 'ሰ', text)
    text = re.sub(r'ፀ', 'ጸ', text)
    text = re.sub(r'ዓ', 'አ', text)

    if lang == "amharic":
        text = re.sub(r'[ሐኀኃኻ]', 'ሀ', text)
        text = re.sub(r'ቱዋል', 'ቷል', text)

    # 5. Clean Whitespace and Format Document Flow
    text = re.sub(r'[ \t]+', ' ', text)

    if lang == "amharic":
        text = re.sub(r'።\s*', '።\n', text)
    else:
        text = re.sub(r'([።!?！？])\s*', r'\1\n', text)

    # 6. Quality Filtering and Deduplication
    final_lines = []
    seen_lines = set()

    for line in text.splitlines():
        line = line.strip()
        if len(line.split()) > 4:
            if line not in seen_lines:
                seen_lines.add(line)
                final_lines.append(line)

    cleaned_corpus = "\n".join(final_lines)

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(cleaned_corpus)

    print(f"Success! Saved {len(final_lines)} high-density training sequences to {output_file}")


input_path  = r"f:\Amharic - Tigrigna Project\GoogleOCR\Translated copy of 01J2EBSAPNQJDX5VF0Z2T0RGH8.txt"
output_path = r"f:\Amharic - Tigrigna Project\GoogleOCR\Cleaned_01J2EBSAPNQJDX5VF0Z2T0RGH8.txt"

smooth_for_pretraining(input_path, output_path, lang="amharic")
