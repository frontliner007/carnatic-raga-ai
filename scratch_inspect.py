import urllib.request
import re
from urllib.parse import urljoin

url = 'https://www.shivkumar.org/music/'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
try:
    with urllib.request.urlopen(req, timeout=15) as response:
        html = response.read().decode('utf-8', errors='ignore')
        title_m = re.search(r'<title>(.*?)</title>', html, re.I)
        print('Title:', title_m.group(1).strip() if title_m else 'No title')
        hrefs = re.findall(r'href=[\'"](.*?)[\'"]', html, re.I)
        print('Total hrefs:', len(hrefs))
        
        mp3s = [h for h in hrefs if h.lower().endswith('.mp3')]
        print('Direct mp3s:', len(mp3s))
        
        categories = []
        for h in hrefs:
            if h.endswith('/') or h.endswith('.htm') or h.endswith('.html'):
                if not h.startswith('http') or 'shivkumar.org' in h:
                    categories.append(h)
        print('Category pages:', len(categories))
        print('Sample category pages:', categories[:25])
except Exception as e:
    print('Error:', e)
