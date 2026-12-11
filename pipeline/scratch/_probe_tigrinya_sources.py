"""Probe all Tigrinya sources to see what's available before downloading."""
import requests
import json
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

# ── 1. Internet Archive ────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  SOURCE 1: Internet Archive — booksbylanguage_tigrinya")
print("="*60)
try:
    r = requests.get(
        "https://archive.org/advancedsearch.php",
        params={
            "q": "collection:booksbylanguage_tigrinya",
            "fl[]": ["identifier", "title", "mediatype"],
            "rows": 500,
            "output": "json",
        },
        timeout=30,
    )
    docs = r.json()["response"]["docs"]
    print(f"  Total items: {len(docs)}")
    for d in docs[:15]:
        print(f"    {d['identifier'][:45]:45s}  {d.get('title','')[:50]}")
except Exception as e:
    print(f"  ERROR: {e}")

# ── 2. Internet Archive — broader Tigrinya search ──────────────────────────────
print("\n" + "="*60)
print("  SOURCE 2: Internet Archive — broader search (language:tigrinya)")
print("="*60)
try:
    r = requests.get(
        "https://archive.org/advancedsearch.php",
        params={
            "q": "language:(tigrinya OR tigrigna) AND mediatype:texts",
            "fl[]": ["identifier", "title"],
            "rows": 200,
            "output": "json",
        },
        timeout=30,
    )
    docs2 = r.json()["response"]["docs"]
    print(f"  Total items: {len(docs2)}")
    for d in docs2[:15]:
        print(f"    {d['identifier'][:45]:45s}  {d.get('title','')[:50]}")
except Exception as e:
    print(f"  ERROR: {e}")

# ── 3. myorthodoxbooks.org ─────────────────────────────────────────────────────
print("\n" + "="*60)
print("  SOURCE 3: myorthodoxbooks.org/tigrinya")
print("="*60)
try:
    r = requests.get("https://myorthodoxbooks.org/tigrinya/", headers=HEADERS, timeout=30)
    soup = BeautifulSoup(r.content, "html.parser")
    pdf_links = [
        a["href"] for a in soup.find_all("a", href=True)
        if ".pdf" in a["href"].lower()
    ]
    print(f"  PDF links found: {len(pdf_links)}")
    for link in pdf_links[:15]:
        print(f"    {link[:100]}")
except Exception as e:
    print(f"  ERROR: {e}")

# ── 4. myorthodoxbooks.org/all-books ──────────────────────────────────────────
print("\n" + "="*60)
print("  SOURCE 4: myorthodoxbooks.org/all-books")
print("="*60)
try:
    r = requests.get("https://myorthodoxbooks.org/all-books/", headers=HEADERS, timeout=30)
    soup = BeautifulSoup(r.content, "html.parser")
    pdf_links = [
        a["href"] for a in soup.find_all("a", href=True)
        if ".pdf" in a["href"].lower()
    ]
    print(f"  PDF links found on all-books page: {len(pdf_links)}")
    # Check for Tigrinya-specific links
    ti_links = [l for l in pdf_links if "tigrinya" in l.lower() or "tigrigna" in l.lower() or "ti_" in l.lower()]
    print(f"  Tigrinya-specific: {len(ti_links)}")
    for link in ti_links[:15]:
        print(f"    {link[:100]}")
except Exception as e:
    print(f"  ERROR: {e}")

# ── 5. Storybooks Canada ───────────────────────────────────────────────────────
print("\n" + "="*60)
print("  SOURCE 5: storybookscanada.ca/stories/ti/")
print("="*60)
try:
    r = requests.get("https://storybookscanada.ca/stories/ti/", headers=HEADERS, timeout=30)
    soup = BeautifulSoup(r.content, "html.parser")
    story_links = [
        a["href"] for a in soup.find_all("a", href=True)
        if "/stories/ti/" in a["href"] and a["href"].count("/") >= 4
    ]
    pdf_links = [
        a["href"] for a in soup.find_all("a", href=True)
        if ".pdf" in a["href"].lower()
    ]
    print(f"  Story page links: {len(story_links)}")
    print(f"  Direct PDF links: {len(pdf_links)}")
    for link in story_links[:10]:
        print(f"    {link}")
except Exception as e:
    print(f"  ERROR: {e}")
