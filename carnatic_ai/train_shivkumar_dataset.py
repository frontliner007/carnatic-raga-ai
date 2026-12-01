"""
Batch Training Engine for Alapanas & Swarakalpanas from shivkumar.org.
Processes historical master recordings across major Carnatic ragas:
1. Downloads and caches audio lessons and demonstrations.
2. Performs pitch tracking and Adhara Shadjam estimation.
3. Applies Gamaka demodulation and head/tail pruning.
4. Trains empirical 120-bin Pitch Class Distributions (PCD) for alapanas.
5. Trains Swara N-Gram transition probability matrices for swarakalpanas.
6. Saves comprehensive learned models to JSON.
"""

import os
import sys
import json
import urllib.request
import io
import numpy as np
import soundfile as sf
from typing import Dict, List, Tuple

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from carnatic_ai.theory import RAGA_DATABASE, SWARASTHANA_CENTS, SEMITONE_TO_SWARA, SWARA_TO_SEMITONE
from carnatic_ai.pitch import load_audio_and_track_pitch, fold_cents_to_octave, yin_pitch_track, hz_to_cents, detect_first_sustained_pitch, refine_tonic_around, estimate_tonic
from carnatic_ai.gamaka import process_gamaka_contour
from carnatic_ai.identifier import RagaIdentifier

CACHE_DIR = os.path.join(parent_dir, "shivkumar_audio")
os.makedirs(CACHE_DIR, exist_ok=True)


def download_cached_mp3(url: str, filename: str) -> str:
    """Downloads an MP3 from shivkumar.org or returns cached local file."""
    local_path = os.path.join(CACHE_DIR, filename)
    if os.path.isfile(local_path) and os.path.getsize(local_path) > 10000:
        return local_path
    
    print(f"Downloading: {filename}...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = resp.read()
    with open(local_path, "wb") as f:
        f.write(data)
    return local_path


def process_audio_file(mp3_path: str, max_duration_sec: float = 60.0):
    """
    Decodes MP3, downsamples to 22050 mono, runs pitch tracking,
    gamaka demodulation, and returns pitch track dict.
    """
    audio, sr = sf.read(mp3_path)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    
    # Clip to max_duration to optimize training speed
    if len(audio) > int(max_duration_sec * sr):
        audio = audio[:int(max_duration_sec * sr)]

    # Target 22050 Hz
    target_sr = 22050
    if sr != target_sr:
        from scipy import signal
        num_samples = int(len(audio) * target_sr / sr)
        audio = signal.resample(audio, num_samples)
        sr = target_sr

    times, pitches, confs = yin_pitch_track(audio, sr=sr)
    
    valid_mask = (confs >= 0.45) & (pitches >= 70.0)
    vp = pitches[valid_mask]
    if len(vp) < 20:
        return None

    # Estimate tonic
    first_note = detect_first_sustained_pitch(pitches, confs)
    if first_note is not None and first_note > 0:
        tonic_hz = refine_tonic_around(first_note, vp, cent_radius=45.0)
    else:
        base_est = estimate_tonic(pitches, confs)
        tonic_hz = refine_tonic_around(base_est, vp, cent_radius=35.0)

    cents = hz_to_cents(pitches, tonic_hz)
    clean_unfolded = process_gamaka_contour(cents, confs)
    clean_folded = fold_cents_to_octave(clean_unfolded)

    return {
        "tonic_hz": tonic_hz,
        "cents_unfolded": clean_unfolded,
        "cents_folded": clean_folded,
        "confidences": confs,
        "times": times,
    }


def extract_swara_ngrams(swara_sequence: List[str], max_n: int = 4) -> Dict[str, int]:
    """Extracts n-gram frequency counts from a transcribed swara sequence."""
    ngrams = {}
    cleaned_seq = [s for s in swara_sequence if s != "REST"]
    
    for n in range(2, max_n + 1):
        for i in range(len(cleaned_seq) - n + 1):
            gram = " - ".join(cleaned_seq[i : i + n])
            ngrams[gram] = ngrams.get(gram, 0) + 1
    return ngrams


def train_on_shivkumar_library(
    target_ragas: List[str] = None,
    max_files_per_raga: int = 4,
):
    catalog_file = os.path.join(current_dir, "shivkumar_catalog.json")
    if not os.path.isfile(catalog_file):
        from .indexer_shivkumar import index_manodharma_archive
        catalog = index_manodharma_archive()
    else:
        with open(catalog_file, "r") as f:
            catalog = json.load(f)

    if target_ragas is None:
        # Default to core ragas present in catalog
        target_ragas = [
            "Mohanam",
            "Shankarabharanam",
            "Kalyani",
            "Todi",
            "Madhyamavati",
            "Bhairavi",
            "Kharaharapriya",
            "Mayamalavagowla",
            "Hindolam",
            "Hamsadhwani",
            "Kambhoji",
            "Bilahari",
            "Anandabhairavi",
            "Reethigowla",
            "Begada",
            "Shanmukhapriya",
            "Saveri",
            "Purvikalyani",
            "Pantuvarali",
            "Sriranjani",
        ]

    identifier = RagaIdentifier()
    empirical_pcds = {}
    swarakalpana_models = {}

    print("=" * 70)
    print("TRAINING ON SHIVKUMAR.ORG ALAPANAS & SWARAKALPANAS")
    print("=" * 70)

    for raga_name in target_ragas:
        if raga_name not in catalog:
            print(f"Skipping {raga_name} (not in catalog).")
            continue

        entries = catalog[raga_name]
        alapanas = entries.get("alapanas", [])
        swarakalpanas = entries.get("swarakalpanas", [])
        all_tracks = (alapanas[:2] + swarakalpanas[:2])[:max_files_per_raga]

        if not all_tracks:
            continue

        print(f"\nProcessing Raga: {raga_name} ({len(all_tracks)} master recordings)...")
        pcd_accumulator = []
        raga_ngrams = {}

        for item in all_tracks:
            fname = item["filename"]
            url = item["url"]
            try:
                local_mp3 = download_cached_mp3(url, fname)
                track_data = process_audio_file(local_mp3, max_duration_sec=50.0)
                if track_data is None:
                    continue

                pcd = identifier.compute_observed_pcd(track_data["cents_folded"], track_data["confidences"])
                pcd_accumulator.append(pcd)

                # Transcribe swaras for swarakalpana n-gram modeling
                swaras = identifier.transcribe_swaras(track_data["cents_folded"], track_data["confidences"], min_note_duration_frames=8)
                if len(swaras) >= 4:
                    item_ngrams = extract_swara_ngrams(swaras, max_n=4)
                    for k, count in item_ngrams.items():
                        raga_ngrams[k] = raga_ngrams.get(k, 0) + count

                print(f"  Processed {fname} (Tonic: {track_data['tonic_hz']:.1f}Hz, Notes: {len(swaras)})")
            except Exception as e:
                print(f"  Error on {fname}: {e}")

        if pcd_accumulator:
            mean_pcd = np.mean(pcd_accumulator, axis=0)
            mean_pcd = mean_pcd / np.sum(mean_pcd)
            empirical_pcds[raga_name] = mean_pcd.tolist()

        if raga_ngrams:
            # Sort top n-grams
            top_ngrams = sorted(raga_ngrams.items(), key=lambda x: x[1], reverse=True)[:50]
            swarakalpana_models[raga_name] = top_ngrams

    # Save empirical PCDs
    pcd_output_file = os.path.join(current_dir, "empirical_shivkumar_pcds.json")
    with open(pcd_output_file, "w") as f:
        json.dump(empirical_pcds, f, indent=2)

    # Save swarakalpana n-grams
    ngram_output_file = os.path.join(current_dir, "empirical_swarakalpana.json")
    with open(ngram_output_file, "w") as f:
        json.dump(swarakalpana_models, f, indent=2)

    print("\n" + "=" * 70)
    print(f"TRAINING COMPLETE: {len(empirical_pcds)} Ragas Learned!")
    print(f"Saved Empirical PCDs to:        {pcd_output_file}")
    print(f"Saved Swarakalpana N-Grams to: {ngram_output_file}")
    print("=" * 70)


if __name__ == "__main__":
    train_on_shivkumar_library()
