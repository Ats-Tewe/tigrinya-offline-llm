"""Test Bloom Library PDF URL patterns and get total count."""
import sys, io, requests
from urllib.parse import unquote

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

# How many total Tigrinya books?
skip = 0
total_found = 0
while True:
    r = requests.get(
        "https://api.bloomlibrary.org/v1/books",
        params={"lang": "ti", "limit": 100, "skip": skip},
        headers=HEADERS, timeout=30,
    )
    batch = r.json().get("results", [])
    if not batch:
        break
    total_found += len(batch)
    skip += len(batch)
    if len(batch) < 100:
        break

print(f"Total Tigrinya books in Bloom Library: {total_found}")

# Test PDF URL pattern on first 5 books
r = requests.get(
    "https://api.bloomlibrary.org/v1/books",
    params={"lang": "ti", "limit": 5},
    headers=HEADERS, timeout=30,
)
books = r.json().get("results", [])
print("\nTesting PDF URL patterns:")

for book in books:
    raw_base = book["baseUrl"]               # still URL-encoded
    decoded_base = unquote(raw_base)         # human-readable
    # folder name is last path segment (before trailing /)
    folder = decoded_base.rstrip("/").split("/")[-1]
    title_en = next((t["title"] for t in book.get("titles", []) if t["lang"] == "en"), "")
    title_ti = next((t["title"] for t in book.get("titles", []) if t["lang"] == "ti"), "")

    # Pattern 1: baseUrl + folder + ".pdf"  (using raw/encoded URL)
    raw_folder = raw_base.rstrip("/").split("/")[-1]
    pdf_url = raw_base + raw_folder + ".pdf"

    try:
        rp = requests.head(pdf_url, timeout=10, allow_redirects=True)
        status = rp.status_code
        size = rp.headers.get("content-length", "?")
    except Exception as e:
        status = f"ERR: {e}"
        size = "?"

    print(f"  [{status}] {size:>10} bytes | {title_en[:45]:45s} | {pdf_url[:80]}")
