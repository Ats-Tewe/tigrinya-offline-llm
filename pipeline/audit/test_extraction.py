import fitz
import subprocess
import time
import sys
import os
import re

sys.stdout.reconfigure(encoding='utf-8')
os.environ["TESSDATA_PREFIX"] = r"f:\Amharic - Tigrigna Project\tessdata"

ethiopic_re = re.compile(r'[ሀ-፿]')
logs_dir = r"f:\Amharic - Tigrigna Project\logs"

# ============================================================
# OUTPUT 1: TEXT-BASED PDF
# ============================================================
text_pdf_path = r"f:\Amharic - Tigrigna Project\data\raw\books\Tigrinya_GoodAmharicBooks\doksa-13.pdf"
out1_path = os.path.join(logs_dir, "output_01_TEXT_BASED__doksa-13.txt")

doc = fitz.open(text_pdf_path)
total_pages = len(doc)
all_text = []

header = f"""{'='*60}
TEXT-BASED PDF EXTRACTION — PyMuPDF (direct, no OCR)
{'='*60}
File   : Tigrinya_GoodAmharicBooks/doksa-13.pdf
Size   : 575 KB
Pages  : {total_pages}
Method : PyMuPDF — reads embedded text directly
{'='*60}

"""
all_text.append(header)

for i in range(total_pages):
    page_text = doc[i].get_text().strip()
    eth = len(ethiopic_re.findall(page_text))
    all_text.append(f"\n{'—'*40}\n")
    all_text.append(f"PAGE {i+1} of {total_pages}  |  {eth} Ethiopic characters\n")
    all_text.append(f"{'—'*40}\n\n")
    all_text.append(page_text)
    all_text.append("\n")

doc.close()

with open(out1_path, 'w', encoding='utf-8') as f:
    f.write(''.join(all_text))

total_eth = len(ethiopic_re.findall(''.join(all_text)))
print(f"[1] Saved: output_01_TEXT_BASED__doksa-13.txt")
print(f"    Pages: {total_pages} | Total Ethiopic chars: {total_eth:,}")

# ============================================================
# OUTPUT 2: SCANNED PDF (Tesseract OCR)
# ============================================================
scanned_pdf_path = r"f:\Amharic - Tigrigna Project\data\raw\books\Telegram_Betemetsahfti\#ረመፅ 1ይ ሕታም.pdf"
out2_path = os.path.join(logs_dir, "output_02_SCANNED_OCR__remetse-1.txt")

doc = fitz.open(scanned_pdf_path)
total_pages = len(doc)
all_text = []

header = f"""{'='*60}
SCANNED PDF EXTRACTION — Tesseract OCR (tir+amh)
{'='*60}
File   : Telegram_Betemetsahfti/#ረመፅ 1ይ ሕታም.pdf
Size   : 546 KB
Pages  : {total_pages}
Method : PyMuPDF renders each page → 300 DPI image → Tesseract
Languages : tir (Tigrinya) + amh (Amharic)
{'='*60}

"""
all_text.append(header)

img_path = os.path.join(logs_dir, "test_page.png")
total_time = 0.0

for i in range(total_pages):
    page = doc[i]
    mat = fitz.Matrix(300/72, 300/72)
    pix = page.get_pixmap(matrix=mat)
    pix.save(img_path)

    start = time.time()
    result = subprocess.run(
        ["tesseract", img_path, "stdout", "-l", "tir+amh", "--psm", "6",
         "--tessdata-dir", r"f:\Amharic - Tigrigna Project\tessdata"],
        capture_output=True, text=True, encoding='utf-8', errors='replace'
    )
    elapsed = time.time() - start
    total_time += elapsed

    page_text = result.stdout.strip()
    eth = len(ethiopic_re.findall(page_text))

    all_text.append(f"\n{'—'*40}\n")
    all_text.append(f"PAGE {i+1} of {total_pages}  |  {eth} Ethiopic chars  |  {elapsed:.1f}s\n")
    all_text.append(f"{'—'*40}\n\n")
    all_text.append(page_text if page_text else "(no text detected on this page)")
    all_text.append("\n")

    print(f"  Page {i+1}/{total_pages} done — {eth} chars, {elapsed:.1f}s")

doc.close()

footer = f"\n\n{'='*60}\nTOTAL OCR TIME: {total_time:.1f} seconds for {total_pages} pages\n{'='*60}\n"
all_text.append(footer)

with open(out2_path, 'w', encoding='utf-8') as f:
    f.write(''.join(all_text))

total_eth = len(ethiopic_re.findall(''.join(all_text)))
print(f"\n[2] Saved: output_02_SCANNED_OCR__remetse-1.txt")
print(f"    Pages: {total_pages} | Total Ethiopic chars: {total_eth:,} | Time: {total_time:.1f}s")
