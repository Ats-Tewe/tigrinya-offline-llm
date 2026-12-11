import requests
from bs4 import BeautifulSoup

url = "https://allaboutethio.com/amharic-books-biography.html"
response = requests.get(url)
print(response.status_code)
soup = BeautifulSoup(response.content, 'html.parser')
links = []
for a in soup.find_all('a', href=True):
    href = a['href']
    if 'library' in href and href.endswith('.html'):
        links.append(href)
print(links)