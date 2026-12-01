"""
Comprehensive Benchmark & Verification Suite for Carnatic Raga Recognition.
Generates audio samples for different ragas with continuous vocal gamakas,
runs them through the complete pitch-tracking and raga-identification pipeline,
and verifies accuracy.
"""

import os
import sys
import numpy as np

# Ensure module path is present
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from carnatic_ai.theory import RAGA_DATABASE
from carnatic_ai.pitch import load_audio_and_track_pitch
from carnatic_ai.identifier import RagaIdentifier
from carnatic_ai.synth import generate_raga_sample_audio


def run_benchmark():
    identifier = RagaIdentifier()
    test_ragas = [
        "Mohanam",
        "Kalyani",
        "Shankarabharanam",
        "Mayamalavagowla",
        "Hindolam",
        "Hamsadhwani",
        "Todi",
        "Kharaharapriya",
    ]

    os.makedirs("benchmark_audio", exist_ok=True)
    results = []

    print("=" * 70)
    print("CARNATIC RAGA IDENTIFICATION BENCHMARK")
    print("=" * 70)

    for raga_name in test_ragas:
        audio_file = os.path.join("benchmark_audio", f"{raga_name.lower()}_test.wav")
        # Synthesize vocal melody for this raga
        generate_raga_sample_audio(raga_name, audio_file, tonic_hz=146.83, note_duration=0.5)

        # Step 1: Ingest & Track Pitch
        track_data = load_audio_and_track_pitch(audio_file)
        
        # Step 2: Identify Raga
        preds = identifier.identify_raga(
            cents_folded=track_data["cents_folded"],
            confidences=track_data["confidences"],
            top_k=3,
        )

        top_pred = preds[0] if preds else None
        is_correct = (top_pred is not None and top_pred.raga_name == raga_name)
        results.append((raga_name, top_pred, is_correct, preds))

        status_str = "✅ PASS" if is_correct else "❌ FAIL"
        print(f"\nTarget Raga: {raga_name}")
        print(f"Status:      {status_str}")
        print(f"Est. Tonic:  {track_data['tonic_hz']:.1f} Hz (Ground truth: 146.8 Hz)")
        
        if top_pred:
            print(f"Top Match:   {top_pred.raga_name} ({top_pred.confidence * 100:.1f}% confidence)")
            print(f"  - Detected Swaras: {', '.join(top_pred.detected_swaras)}")
            if top_pred.matched_prayogas:
                print(f"  - Matched Prayogas: {', '.join(top_pred.matched_prayogas)}")
            print("  Top 3 Candidates:")
            for rank, p in enumerate(preds[:3], 1):
                print(f"    {rank}. {p.raga_name:<20} {p.confidence * 100:.1f}%  (PCD: {p.pcd_similarity:.2f}, Consistency: {p.swara_consistency:.2f})")

    # Summary
    passed = sum(1 for _, _, ok, _ in results if ok)
    total = len(results)
    print("\n" + "=" * 70)
    print(f"BENCHMARK RESULT: {passed}/{total} RAGAS CORRECTLY IDENTIFIED ({(passed/total)*100:.1f}%)")
    print("=" * 70)
    return passed == total


if __name__ == "__main__":
    success = run_benchmark()
    sys.exit(0 if success else 1)
