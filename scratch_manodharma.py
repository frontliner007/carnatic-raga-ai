import urllib.request
import re
from urllib.parse import urljoin

base_url = 'https://www.shivkumar.org/music/manodharma/index.html'
req = urllib.request.Request(base_url, headers={'User-Agent': 'Mozilla/5.0'})
try:
    with urllib.request.urlopen(req, timeout=15) as response:
        html = response.read().decode('utf-8', errors='ignore')
        hrefs = re.findall(r'href=[\'"](.*?)[\'"]', html, re.I)
        mp3s = [urljoin(base_url, h) for h in hrefs if h.lower().endswith('.mp3')]
        print('Total hrefs in manodharma:', len(hrefs))
        print('Direct mp3s in manodharma:', len(mp3s))
        print('Sample mp3s:')
        for m in mp3s[:15]:
            print(' ', m)
            
        links_with_text = re.findall(r'<a\s+(?:[^>]*?\s+)?href=[\'"](.*?)[\'"][^>]*>(.*?)</a>', html, re.I | re.S)
        print('\nSample links with text:')
        for h, t in links_with_text[:30]:
            clean_t = re.sub(r'<.*?>', '', t).strip()
            if clean_t and ('alapana' in clean_t.lower() or 'kalpana' in clean_t.lower() or 'swara' in clean_t.lower() or 'raga' in clean_t.lower()):
                print(f'  {clean_t:<35} -> {urljoin(base_url, h)}')
except Exception as e:
    print('Error:', e)
