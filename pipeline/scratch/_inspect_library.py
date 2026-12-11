"""Inspect a few library pages to see what file types they contain."""
import requests
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

SAMPLES = [
    ("Audio_Books", "https://allaboutethio.com/libraryf566.html"),
    ("Articles",    "https://allaboutethio.com/library3129.html"),
    ("Tigrinya",    "https://allaboutethio.com/libraryd0e0.html"),
]

for label, url in SAMPLES:
    r = requests.get(url, headers=HEADERS, timeout=30)
    soup = BeautifulSoup(r.content, "html.parser")
    file_links = [
        (a.get_text(strip=True)[:60], a["href"])
        for a in soup.find_all("a", href=True)
        if any(ext in a["href"].lower() for ext in [".pdf", ".mp3", ".zip", ".doc", ".epub", ".wav"])
    ]
    all_links = [
        (a.get_text(strip=True)[:40], a["href"][:100])
        for a in soup.find_all("a", href=True)
        if a["href"] and not a["href"].startswith("#")
    ]
    title = soup.find("title")
    print(f"--- {label}: {url.split('/')[-1]} ---")
    print(f"  Page title: {title.get_text() if title else 'N/A'}")
    print(f"  File links: {file_links[:5]}")
    print(f"  All links (first 10):")
    for text, href in all_links[:10]:
        print(f"    [{text}] {href}")
    print()
