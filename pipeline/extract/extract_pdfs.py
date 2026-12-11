import os
from pathlib import Path
import pdfplumber

ROOT = Path(__file__).resolve().parent
RAW_ROOT = ROOT.parent / 'data' / 'raw'
EXTRACTED_ROOT = ROOT.parent / 'data' / 'extracted'

PDF_PATTERNS = [
    RAW_ROOT,
]


def extract_pdf(pdf_path: Path, output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    all_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text and len(text.strip()) > 20:
                all_text.append(text.strip())
    if not all_text:
        return 0
    output_path.write_text('\n\n'.join(all_text), encoding='utf-8')
    return sum(len(page) for page in all_text)


def main():
    pdf_paths = list(RAW_ROOT.rglob('*.pdf'))

    if not pdf_paths:
        print('No PDF files found in data/raw/. Place your PDFs under data/raw/books/ or data/raw/pdfs/')
        return

    print(f'Found {len(pdf_paths)} PDF(s) to extract.')

    total_chars = 0
    processed = 0
    for pdf_path in sorted(pdf_paths):
        relative = pdf_path.relative_to(RAW_ROOT)
        out_path = EXTRACTED_ROOT / relative.with_suffix('.txt')
        chars = extract_pdf(pdf_path, out_path)
        if chars:
            print(f'✓ {pdf_path} -> {out_path} ({chars} chars)')
            total_chars += chars
            processed += 1
        else:
            print(f'✗ {pdf_path} produced no extractable text')

    print('\nExtraction complete.')
    print(f'  Processed: {processed}/{len(pdf_paths)} PDFs')
    print(f'  Total extracted chars: {total_chars}')


if __name__ == '__main__':
    main()
