"""Find the correct PDF download URL pattern for storybookscanada.ca."""
import requests
from bs4 import BeautifulSoup

BASE = "https://storybookscanada.ca"

# Try story 0087 with different approaches
story_page = f"{BASE}/stories/ti/0087/"

# Approach 1: Direct PDF with Referer header
for url in [
    f"{BASE}/pdf/ti/ti-0087_read.pdf",
    f"{BASE}/pdf/ti/0087_read.pdf",
    f"{BASE}/editions/imageless/ti/ti-0087_read-imageless.pdf",
]:
    try:
        r = requests.head(
            url, timeout=10,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Referer": story_page,
            },
        )
        print(f"HEAD {r.status_code} | {url}")
    except Exception as e:
        print(f"ERR {e} | {url}")

# Approach 2: Look at actual page source for real PDF href
print("\n--- Links from story page ---")
r = requests.get(story_page, headers={"User-Agent": "Mozilla/5.0", "Referer": BASE}, timeout=15)
soup = BeautifulSoup(r.content, "html.parser")
for a in soup.find_all("a", href=True):
    if ".pdf" in a["href"].lower() or "download" in a.get_text(strip=True).lower():
        print(f"  text={a.get_text(strip=True)[:40]:40s}  href={a['href']}")
