import os
import sys
from pathlib import Path
from pdf2image import convert_from_path
import pytesseract

# Set Tesseract path for Windows
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

RAW_ROOT = Path('data/raw')
EXTRACTED_ROOT = Path('data/extracted')

def ocr_pdf(pdf_path: Path, output_path: Path) -> int:
    """OCR a scanned PDF using Tesseract"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        print(f"  Converting {pdf_path.name} to images...", end=' ', flush=True)
        images = convert_from_path(pdf_path, dpi=200)
        print(f"({len(images)} pages)")
        
        all_text = []
        for i, image in enumerate(images):
            # Try Amharic first
            text = pytesseract.image_to_string(image, lang='amh')
            
            # If Amharic yields little text, try Tigrigna
            if len(text.strip()) < 50:
                text = pytesseract.image_to_string(image, lang='tir')
            
            if text.strip():
                all_text.append(text.strip())
        
        if not all_text:
            print(f"✗ No text extracted from {pdf_path.name}")
            return 0
        
        total_chars = sum(len(page) for page in all_text)
        output_path.write_text('\n\n'.join(all_text), encoding='utf-8')
        print(f"✓ {pdf_path.name} -> {total_chars} chars")
        return total_chars
    
    except Exception as e:
        print(f"✗ OCR failed for {pdf_path.name}: {e}")
        return 0

def main():
    # Find all PDFs
    pdf_paths = sorted(RAW_ROOT.rglob('*.pdf'))
    print(f"Total PDFs found: {len(pdf_paths)}\n")
    
    # Find which PDFs still need extraction
    missing = []
    for pdf_path in pdf_paths:
        relative = pdf_path.relative_to(RAW_ROOT)
        txt_path = EXTRACTED_ROOT / relative.with_suffix('.txt')
        if not txt_path.exists():
            missing.append(pdf_path)
    
    print(f"PDFs needing OCR: {len(missing)}\n")
    
    if not missing:
        print("✓ All PDFs have been extracted!")
        return
    
    total_chars = 0
    processed = 0
    
    for i, pdf_path in enumerate(missing, 1):
        print(f"[{i}/{len(missing)}] ", end='')
        relative = pdf_path.relative_to(RAW_ROOT)
        out_path = EXTRACTED_ROOT / relative.with_suffix('.txt')
        
        chars = ocr_pdf(pdf_path, out_path)
        if chars > 0:
            total_chars += chars
            processed += 1
    
    print("\n" + "="*60)
    print(f"OCR complete!")
    print(f"  Processed: {processed}/{len(missing)} PDFs")
    print(f"  Total extracted chars: {total_chars}")
    print("="*60)

if __name__ == '__main__':
    main()