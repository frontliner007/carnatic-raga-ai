import urllib.request
import re
from urllib.parse import urljoin

base_url = 'https://www.shivkumar.org/music/manodharma/index.html'
req = urllib.request.Request(base_url, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req, timeout=15) as response:
    html = response.read().decode('utf-8', errors='ignore')
    hrefs = re.findall(r'href=[\'"](.*?)[\'"]', html, re.I)
    
    # Check sample mp3s across different ragas
    mp3_hrefs = [h for h in hrefs if h.lower().endswith('.mp3')]
    print('Sample raw mp3 hrefs in html:')
    for h in mp3_hrefs[:10]:
        print('  raw:', h)
        print('  resolved:', urljoin(base_url, h))
        
    # Check if a resolved URL exists with HTTP HEAD / GET
    test_url = urljoin(base_url, mp3_hrefs[0])
    print('\nTesting fetch for:', test_url)
    try:
        t_req = urllib.request.Request(test_url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(t_req, timeout=10) as t_resp:
            print('  Status:', t_resp.status)
            print('  Content-Length:', t_resp.headers.get('Content-Length'))
            print('  Content-Type:', t_resp.headers.get('Content-Type'))
    except Exception as e:
        print('  Fetch error:', e)
