"""Deeper probe of Archive.org and Bloom Library for Tigrinya content."""
import requests
import json
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

# ── 1. Archive.org — try scraping the collection page directly ─────────────────
print("\n" + "="*60)
print("  Archive.org collection page (HTML scrape)")
print("="*60)
try:
    r = requests.get(
        "https://archive.org/details/booksbylanguage_tigrinya",
        headers=HEADERS, timeout=30
    )
    soup = BeautifulSoup(r.content, "html.parser")
    # Find item identifiers from result tiles
    identifiers = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.startswith("/details/") and len(href) > 9:
            ident = href[9:].split("?")[0].split("/")[0]
            if ident and ident != "booksbylanguage_tigrinya":
                identifiers.append(ident)
    unique = list(dict.fromkeys(identifiers))
    print(f"  Identifiers from HTML: {len(unique)}")
    for i in unique[:20]:
        print(f"    {i}")
except Exception as e:
    print(f"  ERROR: {e}")

# ── 2. Archive.org — scrape API with correct params ───────────────────────────
print("\n" + "="*60)
print("  Archive.org search API (subject:tigrinya)")
print("="*60)
for query in [
    "subject:tigrinya AND mediatype:texts",
    "language:tigrinya AND mediatype:texts",
    "tigrinya tigrigna language:tigrinya",
]:
    try:
        r = requests.get(
            "https://archive.org/advancedsearch.php",
            params={
                "q": query,
                "fl[]": ["identifier", "title"],
                "rows": 100,
                "output": "json",
            },
            timeout=30,
        )
        docs = r.json()["response"]["docs"]
        print(f"  Query '{query}': {len(docs)} results")
        for d in docs[:8]:
            print(f"    {d['identifier'][:50]:50s}  {d.get('title','')[:40]}")
    except Exception as e:
        print(f"  ERROR: {e}")

# ── 3. Bloom Library API ───────────────────────────────────────────────────────
print("\n" + "="*60)
print("  Bloom Library API")
print("="*60)
for api_url in [
    "https://api.bloomlibrary.org/v1/books?lang=ti&limit=10",
    "https://bloomlibrary.org/browse/language:ti",
]:
    try:
        r = requests.get(api_url, headers=HEADERS, timeout=20)
        print(f"  {api_url}")
        print(f"    HTTP {r.status_code}, content-type: {r.headers.get('content-type','?')[:50]}")
        if r.status_code == 200 and "json" in r.headers.get("content-type", ""):
            data = r.json()
            print(f"    JSON keys: {list(data.keys())[:5]}")
        else:
            print(f"    Body preview: {r.text[:200]}")
    except Exception as e:
        print(f"  ERROR: {e}")

# ── 4. Storybooks Canada — check one story page for PDF link ──────────────────
print("\n" + "="*60)
print("  Storybooks Canada — inspect one story page")
print("="*60)
try:
    r = requests.get(
        "https://storybookscanada.ca/stories/ti/0087/",
        headers=HEADERS, timeout=20
    )
    soup = BeautifulSoup(r.content, "html.parser")
    pdf_links = [a["href"] for a in soup.find_all("a", href=True) if ".pdf" in a["href"].lower()]
    epub_links = [a["href"] for a in soup.find_all("a", href=True) if ".epub" in a["href"].lower()]
    all_links = [a["href"] for a in soup.find_all("a", href=True) if a["href"] and not a["href"].startswith("#")]
    print(f"  PDF links: {pdf_links}")
    print(f"  EPUB links: {epub_links}")
    print(f"  All links (first 20):")
    for l in all_links[:20]:
        print(f"    {l}")
except Exception as e:
    print(f"  ERROR: {e}")

# ── 5. African Storybook ──────────────────────────────────────────────────────
print("\n" + "="*60)
print("  African Storybook — Tigrinya")
print("="*60)
try:
    r = requests.get(
        "https://www.africanstorybook.org/reader.php?id=1",
        headers=HEADERS, timeout=15
    )
    print(f"  HTTP {r.status_code}")
    # Try API
    r2 = requests.get(
        "https://www.africanstorybook.org/api/list.php?language=Tigrinya",
        headers=HEADERS, timeout=15
    )
    print(f"  API HTTP {r2.status_code}, content: {r2.text[:300]}")
except Exception as e:
    print(f"  ERROR: {e}")
