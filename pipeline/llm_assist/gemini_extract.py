"""Gemini PDF extraction for Amharic/Tigrinya scanned books.

Usage:
  python gemini_extract.py book.pdf output.txt
  python gemini_extract.py --batch pdf_dir output_dir
  python gemini_extract.py --large book.pdf output_dir

Set GEMINI_API_KEY as an environment variable, or pass --api-key directly.
"""

import argparse
import os
import sys
import time
import tempfile
from pathlib import Path

from google import genai
from google.genai import types


def _parse_response_text(response):
    if hasattr(response, "text") and response.text:
        return response.text

    if hasattr(response, "outputs") and response.outputs:
        output_texts = []
        for output in response.outputs:
            for content_part in getattr(output, "content", []):
                if hasattr(content_part, "text") and content_part.text:
                    output_texts.append(content_part.text)
        if output_texts:
            return "\n".join(output_texts)

    raise ValueError("Unable to parse text from Gemini response")


def extract_book_gemini(pdf_path: str, output_path: str, language: str = "Tigrinya", api_key: str = None, model_name: str = "gemini-2.5-flash"):
    """Extract Ethiopic text from a scanned PDF using Gemini."""
    api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Missing Gemini API key. Set GEMINI_API_KEY or pass --api-key.")

    client = genai.Client(api_key=api_key)
    pdf_data = Path(pdf_path).read_bytes()

    prompt = f"""You are an expert {language} (ትግርኛ/አማርኛ) text extractor.
Extract ALL text from this scanned PDF document.

RULES:
1. Output ONLY the extracted text - no explanations, no translations
2. Reproduce Ethiopic script (ፊደል) characters exactly as they appear
3. Maintain paragraph structure with blank lines between paragraphs
4. Preserve Bible verse references (e.g., ኤፌ 2:6, ሮሜ 6:11)
5. Preserve Ethiopic punctuation: ። ፣ ፤ ፥ ፦ and « »
6. If a page has two columns, extract left column first, then right
7. Skip page numbers, headers, and footers
8. For unclear characters, use your best judgment based on context
9. Process ALL pages in order
10. Between pages, add a blank line

Begin extraction:"""

    response = client.models.generate_content(
        model=model_name,
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part.from_bytes(data=pdf_data, mime_type="application/pdf"),
                    types.Part.from_text(text=prompt),
                ],
            ),
        ],
        config=types.GenerateContentConfig(
            max_output_tokens=65536,
            temperature=0.1,
        ),
    )

    extracted_text = _parse_response_text(response)

    output_path_obj = Path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)
    output_path_obj.write_text(extracted_text, encoding="utf-8")

    print(f"Extracted {len(extracted_text):,} characters → {output_path}")
    return extracted_text


def batch_extract_gemini(pdf_dir: str, output_dir: str, language: str = "Tigrinya", api_key: str = None, model_name: str = "gemini-2.5-flash"):
    """Process all PDFs in a directory."""
    pdf_dir_path = Path(pdf_dir)
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(pdf_dir_path.glob("*.pdf"))
    print(f"Found {len(pdf_files)} PDFs to process")

    for i, pdf_path in enumerate(pdf_files, start=1):
        stem = pdf_path.stem
        output_path = output_dir_path / f"{stem}.txt"

        if output_path.exists():
            print(f"[{i}/{len(pdf_files)}] Skipping {stem} (exists)")
            continue

        print(f"[{i}/{len(pdf_files)}] Processing {stem}...")
        try:
            extract_book_gemini(str(pdf_path), str(output_path), language=language, api_key=api_key, model_name=model_name)
        except Exception as e:
            print(f"  ERROR: {e}")
            if "429" in str(e) or "quota" in str(e).lower():
                print("  Rate limited. Waiting 60 seconds...")
                time.sleep(60)
                try:
                    extract_book_gemini(str(pdf_path), str(output_path), language=language, api_key=api_key, model_name=model_name)
                except Exception as e2:
                    print(f"  FAILED on retry: {e2}")


def extract_large_book_gemini(pdf_path: str, output_dir: str, pages_per_chunk: int = 15, language: str = "Tigrinya", api_key: str = None, model_name: str = "gemini-2.5-flash"):
    """Process a large PDF by splitting it into smaller page chunks."""
    from pypdf import PdfReader, PdfWriter

    pdf_path_obj = Path(pdf_path)
    reader = PdfReader(str(pdf_path_obj))
    total_pages = len(reader.pages)
    stem = pdf_path_obj.stem
    book_dir = Path(output_dir) / stem
    book_dir.mkdir(parents=True, exist_ok=True)

    print(f"Book: {stem} ({total_pages} pages)")
    print(f"Processing in chunks of {pages_per_chunk} pages")

    all_text = []
    for start in range(0, total_pages, pages_per_chunk):
        end = min(start + pages_per_chunk, total_pages)
        chunk_num = start // pages_per_chunk + 1
        print(f"  Chunk {chunk_num}: pages {start+1}-{end}...")

        writer = PdfWriter()
        for page_idx in range(start, end):
            writer.add_page(reader.pages[page_idx])

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            writer.write(tmp)
            tmp_path = tmp.name

        try:
            chunk_output = book_dir / f"chunk_{chunk_num:03d}.txt"
            text = extract_book_gemini(tmp_path, str(chunk_output), language=language, api_key=api_key, model_name=model_name)
            all_text.append(text)
        finally:
            os.unlink(tmp_path)

        time.sleep(2)

    combined_path = book_dir / f"{stem}_complete.txt"
    combined_text = "\n\n".join(all_text)
    combined_path.write_text(combined_text, encoding="utf-8")

    print(f"Complete book saved: {combined_path}")
    print(f"Total characters: {len(combined_text):,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gemini PDF extraction for Ethiopic books")
    parser.add_argument("source", help="PDF file path or source directory")
    parser.add_argument("target", help="Output file path or output directory")
    parser.add_argument("--batch", action="store_true", help="Process all PDFs in a folder")
    parser.add_argument("--large", action="store_true", help="Split a large book into chunks and process each chunk")
    parser.add_argument("--language", default="Tigrinya", help="Language label for extraction prompt")
    parser.add_argument("--api-key", help="Gemini API key (overrides GEMINI_API_KEY environment variable)")
    parser.add_argument("--model", default="gemini-2.5-flash", help="Gemini model name to use")
    parser.add_argument("--pages-per-chunk", type=int, default=15, help="Number of pages per chunk for large books")

    args = parser.parse_args()

    if args.batch and args.large:
        print("ERROR: --batch and --large cannot be used together")
        sys.exit(1)

    api_key = args.api_key or os.environ.get("GEMINI_API_KEY")

    if args.batch:
        batch_extract_gemini(args.source, args.target, language=args.language, api_key=api_key, model_name=args.model)
    elif args.large:
        extract_large_book_gemini(args.source, args.target, pages_per_chunk=args.pages_per_chunk, language=args.language, api_key=api_key, model_name=args.model)
    else:
        extract_book_gemini(args.source, args.target, language=args.language, api_key=api_key, model_name=args.model)
