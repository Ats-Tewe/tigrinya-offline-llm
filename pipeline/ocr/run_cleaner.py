from pathlib import Path

from corpus_cleaner.cleaner import clean
from corpus_cleaner.config import INPUT_DIR, OUTPUT_DIR


def main():

    files = sorted(INPUT_DIR.glob("*.txt"))

    if not files:
        print("No OCR text files found.")
        return

    for txt in files:

        print(f"Cleaning: {txt.name}")

        text = txt.read_text(
            encoding="utf-8",
            errors="ignore"
        )

        cleaned = clean(text)

        output_file = OUTPUT_DIR / txt.name

        output_file.write_text(
            cleaned,
            encoding="utf-8"
        )

        print(f"Saved: {output_file.name}")

    print("\nDone.")


if __name__ == "__main__":
    main()