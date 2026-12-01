"""
Crawler & Indexer for shivkumar.org/music archive.
Discovers all Alapanas, Swarakalpanas, Varnams, and Kritis,
extracting raga metadata, artist tags, and direct MP3 links.
"""

import os
import re
import json
import urllib.request
from urllib.parse import urljoin
from collections import defaultdict


BASE_URL = "https://www.shivkumar.org/music/"
MANODHARMA_URL = "https://www.shivkumar.org/music/manodharma/index.html"
VARNAMS_URL = "https://www.shivkumar.org/music/varnams/index.html"

# Raga name normalization dictionary
RAGA_NAME_NORM = {
    "thodi": "Todi",
    "todi": "Todi",
    "kalyani": "Kalyani",
    "shankarabharanam": "Shankarabharanam",
    "mohanam": "Mohanam",
    "madhyamavathi": "Madhyamavati",
    "madhyamavati": "Madhyamavati",
    "bhairavi": "Bhairavi",
    "kambodhi": "Kambhoji",
    "kambhoji": "Kambhoji",
    "harikambodhi": "Harikambhoji",
    "harikambhoji": "Harikambhoji",
    "kharaharapriya": "Kharaharapriya",
    "hindolam": "Hindolam",
    "hamsadhwani": "Hamsadhwani",
    "mayamalavagowla": "Mayamalavagowla",
    "bilahari": "Bilahari",
    "saveri": "Saveri",
    "panthuvarali": "Pantuvarali",
    "pantuvarali": "Pantuvarali",
    "purvikalyani": "Purvikalyani",
    "shanmukhapriya": "Shanmukhapriya",
    "anandabhairavi": "Anandabhairavi",
    "reethigowla": "Reethigowla",
    "begada": "Begada",
    "varali": "Varali",
    "sahana": "Sahana",
    "sriranjani": "Sriranjani",
    "mukhari": "Mukhari",
    "dhanyasi": "Dhanyasi",
    "charukesi": "Charukesi",
    "arabhi": "Arabhi",
    "atana": "Atana",
    "surutti": "Surutti",
    "natakuranji": "Natakuranji",
    "vasantha": "Vasantha",
    "kedaram": "Kedaram",
    "khamas": "Khamas",
}

def fetch_html(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def index_manodharma_archive() -> dict:
    print(f"Fetching Manodharma index from: {MANODHARMA_URL}...")
    html = fetch_html(MANODHARMA_URL)
    hrefs = re.findall(r'href=[\'"](.*?)[\'"]', html, re.I)
    
    mp3_links = [urljoin(MANODHARMA_URL, h) for h in hrefs if h.lower().endswith('.mp3')]
    print(f"Found {len(mp3_links)} total MP3s in Manodharma section.")

    catalog = defaultdict(lambda: {"alapanas": [], "swarakalpanas": [], "neravals": [], "other": []})

    for link in mp3_links:
        # Pattern: .../ragas/<raga_dir>/<file>.mp3
        m = re.search(r'/ragas/([^/]+)/([^/]+)\.mp3', link, re.I)
        if not m:
            continue
        raw_raga = m.group(1).lower().strip()
        fname = m.group(2).lower()
        
        canon_raga = RAGA_NAME_NORM.get(raw_raga, raw_raga.capitalize())
        
        entry = {
            "filename": m.group(2) + ".mp3",
            "url": link,
            "raw_raga": raw_raga,
        }
        
        if "alapana" in fname:
            catalog[canon_raga]["alapanas"].append(entry)
        elif "swarakalpana" in fname or "kalpana" in fname:
            catalog[canon_raga]["swarakalpanas"].append(entry)
        elif "neraval" in fname:
            catalog[canon_raga]["neravals"].append(entry)
        else:
            catalog[canon_raga]["other"].append(entry)

    out_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shivkumar_catalog.json")
    with open(out_file, "w") as f:
        json.dump(catalog, f, indent=2)

    print(f"\nCatalog indexed across {len(catalog)} ragas!")
    print(f"Saved catalog to: {out_file}")
    
    # Print summary
    total_a = sum(len(v["alapanas"]) for v in catalog.values())
    total_s = sum(len(v["swarakalpanas"]) for v in catalog.values())
    print(f"Summary: {total_a} Alapanas, {total_s} Swarakalpanas indexed.")
    return catalog


if __name__ == "__main__":
    index_manodharma_archive()
