"""
YouTube Real-World Carnatic Raga Clip Testing Suite.
Downloads short audio snippets of legendary live Carnatic alapana performances,
extracts pitch tracks, and verifies raga identification on real human singing.
"""

import os
import sys
import subprocess
import json

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

import imageio_ffmpeg
from carnatic_ai.pitch import load_audio_and_track_pitch
from carnatic_ai.identifier import RagaIdentifier

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()


CLIPS_TO_TEST = [
    {
        "expected_raga": "Shankarabharanam",
        "search_query": "ytsearch1:Shankarabharanam alapana carnatic vocal",
        "start_sec": 45,
        "duration_sec": 25,
        "filename": "yt_shankarabharanam.wav",
    },
    {
        "expected_raga": "Kalyani",
        "search_query": "ytsearch1:Kalyani alapana carnatic vocal",
        "start_sec": 40,
        "duration_sec": 25,
        "filename": "yt_kalyani.wav",
    },
    {
        "expected_raga": "Mohanam",
        "search_query": "ytsearch1:Mohanam alapana carnatic vocal",
        "start_sec": 30,
        "duration_sec": 25,
        "filename": "yt_mohanam.wav",
    },
    {
        "expected_raga": "Todi",
        "search_query": "ytsearch1:Todi alapana carnatic vocal",
        "start_sec": 40,
        "duration_sec": 25,
        "filename": "yt_todi.wav",
    },
]


def download_and_extract_clip(clip_info: dict, output_dir: str = "yt_clips") -> str:
    """Uses yt-dlp and ffmpeg to fetch a clean 25-second audio snippet."""
    os.makedirs(output_dir, exist_ok=True)
    out_wav = os.path.join(output_dir, clip_info["filename"])

    if os.path.isfile(out_wav) and os.path.getsize(out_wav) > 10000:
        print(f"Using cached clip: {out_wav}")
        return out_wav

    raw_audio_temp = os.path.join(output_dir, f"temp_{clip_info['expected_raga'].lower()}")

    print(f"\nFetching YouTube audio for {clip_info['expected_raga']}...")
    # yt-dlp download raw audio stream
    cmd_ytdl = [
        sys.executable, "-m", "yt_dlp",
        "--ffmpeg-location", FFMPEG_EXE,
        "-f", "ba/b",
        "--no-playlist",
        "--default-search", "ytsearch",
        "-o", f"{raw_audio_temp}.%(ext)s",
        clip_info["search_query"],
    ]
    subprocess.run(cmd_ytdl, check=True)

    # Find downloaded file
    downloaded_files = [
        os.path.join(output_dir, f) for f in os.listdir(output_dir)
        if f.startswith(f"temp_{clip_info['expected_raga'].lower()}")
    ]
    if not downloaded_files:
        raise RuntimeError("Failed to find downloaded audio file")

    src_file = downloaded_files[0]
    print(f"Extracting {clip_info['duration_sec']}s vocal snippet starting at {clip_info['start_sec']}s...")
    
    # Extract clean mono 22050Hz WAV
    cmd_ffmpeg = [
        FFMPEG_EXE, "-y",
        "-ss", str(clip_info["start_sec"]),
        "-i", src_file,
        "-t", str(clip_info["duration_sec"]),
        "-ar", "22050",
        "-ac", "1",
        out_wav,
    ]
    subprocess.run(cmd_ffmpeg, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Clean up raw download
    for f in downloaded_files:
        try:
            os.remove(f)
        except OSError:
            pass

    return out_wav


def test_youtube_clips():
    identifier = RagaIdentifier()
    results = []

    print("=" * 70)
    print("REAL YOUTUBE CARNATIC SINGING TEST SUITE")
    print("=" * 70)

    for clip in CLIPS_TO_TEST:
        expected = clip["expected_raga"]
        try:
            wav_path = download_and_extract_clip(clip)
            track_data = load_audio_and_track_pitch(wav_path)
            preds = identifier.identify_raga(
                cents_folded=track_data["cents_folded"],
                confidences=track_data["confidences"],
                top_k=3,
            )

            top = preds[0] if preds else None
            is_correct = (top is not None and top.raga_name == expected)
            results.append((expected, top, is_correct, preds, track_data))

            status_icon = "✅ PASS" if is_correct else "❌ FAIL"
            print(f"\nTarget Raga: {expected}")
            print(f"Outcome:     {status_icon}")
            print(f"Est. Tonic:  {track_data['tonic_hz']:.1f} Hz")
            if top:
                print(f"Top Match:   {top.raga_name} ({top.confidence*100:.1f}% confidence)")
                print(f"Swaras:      {', '.join(top.detected_swaras)}")
                if top.matched_prayogas:
                    print(f"Prayogas:    {', '.join(top.matched_prayogas)}")
                print("Top Candidates:")
                for i, p in enumerate(preds[:3], 1):
                    print(f"  {i}. {p.raga_name:<20} {p.confidence*100:5.1f}%  (PCD: {p.pcd_similarity:.2f}, Consistency: {p.swara_consistency:.2f})")
            else:
                print("No raga detected (silence or low confidence).")

        except Exception as e:
            print(f"Error testing {expected}: {e}")
            results.append((expected, None, False, [], None))

    passed = sum(1 for _, _, ok, _, _ in results if ok)
    print("\n" + "=" * 70)
    print(f"SUMMARY: {passed}/{len(results)} REAL YOUTUBE CLIPS IDENTIFIED")
    print("=" * 70)


if __name__ == "__main__":
    test_youtube_clips()
