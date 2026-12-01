"""
Test YouTube alapana snippets taken from the heart of the improvisation (2:30 - 3:00)
where the artist is actively singing full phrases rather than the initial drone/tuning.
"""

import os
import sys
import subprocess

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

import imageio_ffmpeg
from carnatic_ai.pitch import load_audio_and_track_pitch
from carnatic_ai.identifier import RagaIdentifier

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()


CLIPS = [
    {
        "raga": "Shankarabharanam",
        "query": "ytsearch1:Shankarabharanam alapana vocal Sanjay Subrahmanyan",
        "start": 120, # 2:00
        "duration": 30,
        "out": "yt_clips/shankara_deep.wav"
    },
    {
        "raga": "Kalyani",
        "query": "ytsearch1:Kalyani alapana vocal TM Krishna",
        "start": 150, # 2:30
        "duration": 30,
        "out": "yt_clips/kalyani_deep.wav"
    },
    {
        "raga": "Mohanam",
        "query": "ytsearch1:Mohanam alapana vocal Priya Sisters",
        "start": 90, # 1:30
        "duration": 30,
        "out": "yt_clips/mohanam_deep.wav"
    },
]


def test():
    identifier = RagaIdentifier()
    for item in CLIPS:
        print(f"\n==========================================")
        print(f"Testing {item['raga']} (at {item['start']}s)...")
        # Download with yt-dlp
        temp_audio = f"yt_clips/temp_{item['raga'].lower()}"
        cmd_ytdl = [
            sys.executable, "-m", "yt_dlp",
            "--ffmpeg-location", FFMPEG_EXE,
            "-f", "ba/b",
            "--no-playlist",
            "-o", f"{temp_audio}.%(ext)s",
            item["query"],
        ]
        subprocess.run(cmd_ytdl, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        # Find raw
        src = [os.path.join("yt_clips", f) for f in os.listdir("yt_clips") if f.startswith(f"temp_{item['raga'].lower()}")][0]
        
        # Cut 30s
        cmd_cut = [
            FFMPEG_EXE, "-y",
            "-ss", str(item["start"]),
            "-i", src,
            "-t", str(item["duration"]),
            "-ar", "22050",
            "-ac", "1",
            item["out"]
        ]
        subprocess.run(cmd_cut, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.remove(src)

        # Analyze
        data = load_audio_and_track_pitch(item["out"])
        preds = identifier.identify_raga(data["cents_folded"], data["confidences"], top_k=3)
        print(f"Est Tonic: {data['tonic_hz']:.1f} Hz")
        if preds:
            top = preds[0]
            print(f"Top Identified: {top.raga_name} ({top.confidence*100:.1f}%)")
            print(f"Detected Swaras: {', '.join(top.detected_swaras)}")
            if top.matched_prayogas:
                print(f"Matched Prayogas: {', '.join(top.matched_prayogas)}")
            print("Top Candidates:")
            for rank, p in enumerate(preds, 1):
                print(f"  {rank}. {p.raga_name:<20} {p.confidence*100:5.1f}% (PCD: {p.pcd_similarity:.2f})")
        else:
            print("No raga detected.")


if __name__ == "__main__":
    test()
