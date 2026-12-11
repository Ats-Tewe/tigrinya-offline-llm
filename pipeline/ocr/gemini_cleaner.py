import google.generativeai as genai
import os
import time

# ── CONFIG ──────────────────────────────────────────────────────────────────
API_KEY    = os.environ["GEMINI_API_KEY"]   # set GEMINI_API_KEY in your environment
INPUT      = r"f:\Amharic - Tigrigna Project\GoogleOCR\Translated copy of 01J2EBSAPNQJDX5VF0Z2T0RGH8.txt"
OUTPUT     = r"f:\Amharic - Tigrigna Project\GoogleOCR\LLM_Cleaned_01J2EBSAPNQJDX5VF0Z2T0RGH8.txt"
CHUNK_SIZE = 50   # lines per API call
SLEEP_SEC  = 4    # 4 sec between calls = safe under 15 RPM free limit
# ────────────────────────────────────────────────────────────────────────────

PROMPT = """\
You are a text formatting cleaner. Your ONLY job is to clean the formatting of the Amharic text below.

Strict rules:
- Do NOT translate anything
- Do NOT summarize, paraphrase, or change any words
- KEEP all Amharic words, names, places, dates, and numbers exactly as written
- REMOVE standalone page numbers (a bare number alone on a line)
- REMOVE table of contents lines (lines made of dots followed by a number)
- REMOVE repeated headers or footers
- FIX broken sentences split across lines — join them into naturally flowing paragraphs
- REMOVE duplicate lines
- Output ONLY the cleaned Amharic text, no explanations or comments

Text to clean:
"""

def make_chunks(text, size):
    lines = [ln for ln in text.splitlines()]
    return ["\n".join(lines[i:i+size]) for i in range(0, len(lines), size)]

def clean_chunk(model, chunk):
    response = model.generate_content(PROMPT + chunk)
    return response.text.strip()

def main():
    if not API_KEY or not API_KEY.startswith("AIza"):
        print("ERROR: Invalid Gemini API key. It should start with 'AIza'.")
        print("Get your key from: aistudio.google.com")
        return

    if not os.path.exists(INPUT):
        print(f"ERROR: Input file not found:\n  {INPUT}")
        return

    genai.configure(api_key=API_KEY)
    model = genai.GenerativeModel("gemini-2.0-flash")

    with open(INPUT, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = make_chunks(text, CHUNK_SIZE)
    total  = len(chunks)
    print(f"File loaded. Processing {total} chunks...\n")

    with open(OUTPUT, "w", encoding="utf-8") as out:
        for i, chunk in enumerate(chunks, 1):
            print(f"  Chunk {i}/{total} ...", end=" ")
            try:
                cleaned = clean_chunk(model, chunk)
                out.write(cleaned + "\n\n")
                out.flush()
                print("done")
            except Exception as e:
                print(f"ERROR: {e}  (writing original chunk as fallback)")
                out.write(chunk + "\n\n")
                time.sleep(10)  # back off longer on error
                continue

            if i < total:
                time.sleep(SLEEP_SEC)

    print(f"\nFinished! Cleaned file saved to:\n  {OUTPUT}")

if __name__ == "__main__":
    main()
