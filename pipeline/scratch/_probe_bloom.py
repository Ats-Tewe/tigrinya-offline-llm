"""Understand the Bloom Library API response structure for Tigrinya books."""
import sys
import io
import requests
import json
from urllib.parse import unquote

# Force UTF-8 output on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

# Get first page
r = requests.get(
    "https://api.bloomlibrary.org/v1/books",
    params={"lang": "ti", "limit": 5},
    headers=HEADERS,
    timeout=30,
)
data = r.json()
print(f"HTTP {r.status_code}")
print(f"Top-level keys: {list(data.keys())}")

results = data.get("results", [])
print(f"Books returned: {len(results)}")

# Check if there's a count/total
for k in ["count", "total", "numFound", "pageSize", "next"]:
    if k in data:
        print(f"  {k}: {data[k]}")

print()

for book in results[:3]:
    print("--- BOOK ---")
    base = unquote(book.get("baseUrl", ""))
    print(f"  baseUrl (decoded): {base[:120]}")
    print(f"  id: {book.get('id')}")
    print(f"  inCirculation: {book.get('inCirculation')}")
    print(f"  harvestState: {book.get('harvestState')}")
    print(f"  tags: {book.get('tags', [])}")
    print(f"  features: {book.get('features', [])}")
    print(f"  titles: {book.get('titles', [])}")
    print(f"  artifactsToOfferToUsers: {book.get('artifactsToOfferToUsers')}")
    print(f"  show: {book.get('show')}")
    print(f"  langPointers: {book.get('langPointers')}")

    # Try constructing PDF URL from baseUrl
    # baseUrl ends with the book title folder
    # PDF is usually at baseUrl + title + ".pdf"
    # Or just list the S3 folder
    if base:
        # S3 folder listing (public)
        # Try to get the folder listing
        # base looks like: https://s3.amazonaws.com/BloomLibraryBooks/ID/foldername/
        parts = base.rstrip("/").split("/")
        book_folder = parts[-1] if parts else ""
        print(f"  book_folder: {book_folder[:80]}")

        # Try listing S3 folder contents
        list_url = base.rstrip("/") + "/"
        try:
            r2 = requests.get(list_url, timeout=10)
            print(f"  S3 listing HTTP: {r2.status_code}")
            if r2.status_code == 200:
                # Parse XML listing
                from bs4 import BeautifulSoup
                s3_soup = BeautifulSoup(r2.content, "xml")
                keys = [k.get_text() for k in s3_soup.find_all("Key")]
                pdfs = [k for k in keys if k.lower().endswith(".pdf")]
                print(f"  S3 files: {len(keys)} total, {len(pdfs)} PDFs")
                for p in pdfs[:5]:
                    print(f"    {p}")
        except Exception as e:
            print(f"  S3 listing error: {e}")
    print()
