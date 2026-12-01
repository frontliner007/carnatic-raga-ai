import urllib.request
import re
from urllib.parse import urljoin
from collections import defaultdict

base_url = 'https://www.shivkumar.org/music/manodharma/index.html'
req = urllib.request.Request(base_url, headers={'User-Agent': 'Mozilla/5.0'})
try:
    with urllib.request.urlopen(req, timeout=15) as response:
        html = response.read().decode('utf-8', errors='ignore')
        hrefs = re.findall(r'href=[\'"](.*?)[\'"]', html, re.I)
        mp3s = [urljoin(base_url, h) for h in hrefs if h.lower().endswith('.mp3')]
        
        ragas_alapana = defaultdict(list)
        ragas_swarakalpana = defaultdict(list)
        ragas_other = defaultdict(list)
        
        for url in mp3s:
            # Parse raga from url: .../ragas/<raga_name>/...
            m = re.search(r'/ragas/([^/]+)/([^/]+)\.mp3', url)
            if m:
                raga = m.group(1).lower()
                fname = m.group(2).lower()
                if 'alapana' in fname:
                    ragas_alapana[raga].append(url)
                elif 'swarakalpana' in fname or 'kalpana' in fname:
                    ragas_swarakalpana[raga].append(url)
                else:
                    ragas_other[raga].append(url)
                    
        all_ragas = sorted(set(list(ragas_alapana.keys()) + list(ragas_swarakalpana.keys()) + list(ragas_other.keys())))
        print(f'Total distinct ragas in manodharma: {len(all_ragas)}')
        print(f'Total alapana files: {sum(len(v) for v in ragas_alapana.values())}')
        print(f'Total swarakalpana files: {sum(len(v) for v in ragas_swarakalpana.values())}')
        print('\nBreakdown of top ragas (Alapanas / Swarakalpanas):')
        for r in all_ragas:
            a_cnt = len(ragas_alapana[r])
            s_cnt = len(ragas_swarakalpana[r])
            o_cnt = len(ragas_other[r])
            tot = a_cnt + s_cnt + o_cnt
            print(f'  {r:<20}: {tot:2d} files (Alapanas: {a_cnt:2d}, Swarakalpanas: {s_cnt:2d}, Other: {o_cnt:2d})')
except Exception as e:
    print('Error:', e)
