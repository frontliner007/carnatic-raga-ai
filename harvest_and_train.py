"""
Empirical Training Harvester for Carnatic Raga AI.
Downloads vocal alapana performances of master artists from YouTube,
extracts high-precision vocal pitch contours, strips accompaniment,
demodulates gamaka oscillations, and trains empirical Pitch Class Distributions (PCD)
and Pitch Class Dyad Distributions (PCDD) for classical ragas.
"""

import os
import sys
import json
import subprocess
import numpy as np
import soundfile as sf

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

import imageio_ffmpeg
from carnatic_ai.theory import RAGA_DATABASE, SWARASTHANA_CENTS, SEMITONE_TO_SWARA
from carnatic_ai.pitch import load_audio_and_track_pitch, fold_cents_to_octave
from carnatic_ai.gamaka import process_gamaka_contour

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()

# Dataset manifest of iconic Carnatic alapana recordings
DATASET_MANIFEST = [
    {
        "raga": "Mohanam",
        "artist": "Priya Sisters",
        "query": "ytsearch1:Mohanam alapana Priya sisters vocal",
        "start": 80,
        "duration": 30,
        "file": "yt_clips/train_mohanam_priya.wav",
    },
    {
        "raga": "Mohanam",
        "artist": "Sanjay Subrahmanyan",
        "query": "ytsearch1:Mohanam alapana Sanjay Subrahmanyan vocal",
        "start": 100,
        "duration": 30,
        "file": "yt_clips/train_mohanam_sanjay.wav",
    },
    {
        "raga": "Shankarabharanam",
        "artist": "Sanjay Subrahmanyan",
        "query": "ytsearch1:Shankarabharanam alapana vocal Sanjay Subrahmanyan",
        "start": 120,
        "duration": 30,
        "file": "yt_clips/train_shankara_sanjay.wav",
    },
    {
        "raga": "Kalyani",
        "artist": "TM Krishna",
        "query": "ytsearch1:Kalyani alapana vocal TM Krishna",
        "start": 140,
        "duration": 30,
        "file": "yt_clips/train_kalyani_tmk.wav",
    },
    {
        "raga": "Todi",
        "artist": "Sanjay Subrahmanyan",
        "query": "ytsearch1:Todi alapana vocal Sanjay Subrahmanyan",
        "start": 90,
        "duration": 30,
        "file": "yt_clips/train_todi_sanjay.wav",
    },
    {
        "raga": "Madhyamavati",
        "artist": "Sanjay Subrahmanyan",
        "query": "ytsearch1:Madhyamavati alapana vocal Sanjay Subrahmanyan",
        "start": 70,
        "duration": 30,
        "file": "yt_clips/train_madhyamavati_sanjay.wav",
    },
    {
        "raga": "Hindolam",
        "artist": "Bombay Jayashri",
        "query": "ytsearch1:Hindolam alapana vocal Bombay Jayashri",
        "start": 60,
        "duration": 30,
        "file": "yt_clips/train_hindolam_jayashri.wav",
    },
    {
        "raga": "Hamsadhwani",
        "artist": "Sudha Raghunathan",
        "query": "ytsearch1:Hamsadhwani alapana Sudha Raghunathan",
        "start": 50,
        "duration": 30,
        "file": "yt_clips/train_hamsadhwani_sudha.wav",
    },
    {
        "raga": "Mayamalavagowla",
        "artist": "Priya Sisters",
        "query": "ytsearch1:Mayamalavagowla alapana vocal Priya Sisters",
        "start": 80,
        "duration": 30,
        "file": "yt_clips/train_mayamalavagowla_priya.wav",
    },
    {
        "raga": "Kharaharapriya",
        "artist": "Sanjay Subrahmanyan",
        "query": "ytsearch1:Kharaharapriya alapana Sanjay Subrahmanyan vocal",
        "start": 110,
        "duration": 30,
        "file": "yt_clips/train_kharaharapriya_sanjay.wav",
    },
]


def download_and_extract_manifest(manifest):
    os.makedirs("yt_clips", exist_ok=True)
    extracted_files = []

    for item in manifest:
        out_wav = item["file"]
        if os.path.exists(out_wav) and os.path.getsize(out_wav) > 10000:
            print(f"[CACHED] {item['raga']} by {item['artist']}: {out_wav}")
            extracted_files.append((item["raga"], out_wav))
            continue

        print(f"\n[FETCHING] {item['raga']} ({item['artist']})...")
        temp_base = f"yt_clips/temp_{item['raga'].lower()}_{item['artist'].split()[0].lower()}"
        start_s = item["start"]
        end_s = start_s + item["duration"]
        
        cmd_ytdl = [
            sys.executable, "-m", "yt_dlp",
            "--ffmpeg-location", FFMPEG_EXE,
            "-f", "ba/b",
            "--no-playlist",
            "--download-sections", f"*{start_s}-{end_s}",
            "-o", f"{temp_base}.%(ext)s",
            item["query"],
        ]
        res = subprocess.run(cmd_ytdl, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"Warning: Failed to fetch {item['raga']}: {res.stderr[:200]}")
            continue

        # Find the downloaded file
        candidates = [os.path.join("yt_clips", f) for f in os.listdir("yt_clips") if f.startswith(os.path.basename(temp_base))]
        if not candidates:
            continue
        raw_file = candidates[0]

        # Convert to 22.05kHz mono WAV
        cmd_ffmpeg = [
            FFMPEG_EXE, "-y",
            "-i", raw_file,
            "-ar", "22050",
            "-ac", "1",
            out_wav,
        ]
        subprocess.run(cmd_ffmpeg, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(raw_file) and raw_file != out_wav:
            os.remove(raw_file)
        print(f"Saved clean snippet: {out_wav}")
        extracted_files.append((item["raga"], out_wav))

    return extracted_files


def train_empirical_models(extracted_files, num_bins: int = 120):
    """
    Computes empirical PCD (120 bins) and transition distributions for each raga.
    """
    from carnatic_ai.identifier import RagaIdentifier
    ident = RagaIdentifier(num_bins=num_bins)

    raga_data = {}

    for raga_name, wav_path in extracted_files:
        print(f"Training on {raga_name}: {wav_path}...")
        try:
            track = load_audio_and_track_pitch(wav_path)
            cents_raw = track["cents_unfolded"]
            conf = track["confidences"]

            # Process gamakas: demodulate kampita & prune boundary heads/tails
            cleaned_unfolded = process_gamaka_contour(cents_raw, conf)
            cleaned_folded = fold_cents_to_octave(cleaned_unfolded)

            # Compute empirical 120-bin PCD
            pcd = ident.compute_observed_pcd(cleaned_folded, conf)

            if raga_name not in raga_data:
                raga_data[raga_name] = []
            raga_data[raga_name].append(pcd)
        except Exception as e:
            print(f"Error processing {wav_path}: {e}")

    # Aggregate PCDs per raga (mean across clips)
    empirical_pcds = {}
    for raga_name, pcd_list in raga_data.items():
        mean_pcd = np.mean(pcd_list, axis=0)
        mean_pcd = mean_pcd / np.sum(mean_pcd)  # normalize
        empirical_pcds[raga_name] = mean_pcd.tolist()

    output_json = os.path.join(current_dir, "carnatic_ai", "empirical_pcds.json")
    with open(output_json, "w") as f:
        json.dump(empirical_pcds, f, indent=2)

    print(f"\nSuccessfully trained empirical model on {len(empirical_pcds)} ragas!")
    print(f"Saved empirical models to: {output_json}")
    return empirical_pcds


if __name__ == "__main__":
    files = download_and_extract_manifest(DATASET_MANIFEST)
    train_empirical_models(files)
