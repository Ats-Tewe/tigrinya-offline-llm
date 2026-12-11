"""Use Playwright to inspect JS-rendered content of sample library pages."""
import time
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

HEADERS_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"

SAMPLES = [
    ("Audio_Books", "https://allaboutethio.com/libraryf566.html"),
    ("Articles",    "https://allaboutethio.com/library3129.html"),
    ("Tigrinya",    "https://allaboutethio.com/libraryd0e0.html"),
]

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    for label, url in SAMPLES:
        page = browser.new_page(user_agent=HEADERS_UA)
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=30000)
            time.sleep(4)
            html = page.content()
        except Exception as e:
            print(f"--- {label}: ERROR {e}")
            page.close()
            continue
        page.close()

        soup = BeautifulSoup(html, "html.parser")
        file_links = [
            (a.get_text(strip=True)[:60], a["href"])
            for a in soup.find_all("a", href=True)
            if any(ext in a["href"].lower() for ext in [".pdf", ".mp3", ".zip", ".doc", ".epub"])
        ]
        all_links = [
            (a.get_text(strip=True)[:40], a["href"][:100])
            for a in soup.find_all("a", href=True)
            if a["href"] and not a["href"].startswith("#")
        ]
        title = soup.find("title")
        print(f"--- {label}: {url.split('/')[-1]} ---")
        print(f"  Page title: {title.get_text() if title else 'N/A'}")
        print(f"  File links: {file_links[:10]}")
        print(f"  Non-nav links (first 15):")
        nav_domains = {"facebook.com", "youtube.com", "twitter.com"}
        for text, href in all_links[:20]:
            if not any(d in href for d in nav_domains):
                print(f"    [{text}] {href}")
        print()

    browser.close()
