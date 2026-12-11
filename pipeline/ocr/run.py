"""
============================================================
run.py
Main Pipeline
============================================================
"""

from pathlib import Path

from drive_service import DriveService
from corpus_cleaner.cleaner import clean
from database import CorpusDatabase
from config import OUTPUT_DIR, CLEANED_DIR


def process_local_files():

    db = CorpusDatabase()

    files = sorted(OUTPUT_DIR.glob("*.txt"))

    if not files:
        print("\nNo downloaded OCR files found.\n")
        return

    cleaned_count = 0

    for file in files:

        print(f"Cleaning: {file.name}")

        try:

            text = file.read_text(
                encoding="utf-8",
                errors="ignore"
            )

            cleaned = clean(text)

            output_file = CLEANED_DIR / file.name

            output_file.write_text(
                cleaned,
                encoding="utf-8"
            )

            words = len(cleaned.split())
            chars = len(cleaned)

            # Find database record
            cursor = db.conn.cursor()

            cursor.execute(
                "SELECT file_id FROM documents WHERE filename=?",
                (file.name,)
            )

            row = cursor.fetchone()

            if row:

                db.mark_cleaned(

                    file_id=row[0],

                    words=words,

                    characters=chars,

                    language="unknown",

                    quality=0

                )

            cleaned_count += 1

            print(f"✓ Saved: {output_file.name}")

        except Exception as e:

            print(f"FAILED: {file.name}")

            print(e)

    print("\nCleaning completed.")
    print(f"Files cleaned: {cleaned_count}")

    db.close()


def main():

    print("=" * 60)
    print("Google OCR Corpus Pipeline")
    print("=" * 60)

    drive = DriveService()

    drive.download_new_files()

    drive.close()

    process_local_files()

    print("\nPipeline completed successfully.")


if __name__ == "__main__":

    main()