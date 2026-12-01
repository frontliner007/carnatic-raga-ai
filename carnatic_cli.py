"""
Carnatic Raga AI - Interactive CLI & Live Audio Suite.
Provides:
1. Raga identification from singing audio recordings.
2. Live microphone singing analysis and real-time raga detection.
3. Acoustic Tanpura drone player.
4. Vocal singing synthesis and demonstration.
5. Visual ASCII Swarasthana pitch distribution chart.
"""

import os
import sys
import argparse
import time
import numpy as np

# Ensure module path is present
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from carnatic_ai.theory import RAGA_DATABASE, SEMITONE_TO_SWARA, SWARASTHANA_CENTS, get_raga
from carnatic_ai.pitch import load_audio_and_track_pitch, SHRUTI_FREQUENCIES, yin_pitch_track, hz_to_cents, fold_cents_to_octave, estimate_tonic
from carnatic_ai.identifier import RagaIdentifier, RagaPrediction
from carnatic_ai.tanpura import generate_tanpura_cycle, save_tanpura_wav
from carnatic_ai.synth import generate_raga_sample_audio


def parse_tonic_arg(tonic_arg: str) -> float:
    """Parses a tonic argument either as Hz (e.g. '146.83') or Shruti note (e.g. 'D3', 'C#3')."""
    if not tonic_arg:
        return 0.0
    try:
        return float(tonic_arg)
    except ValueError:
        pass
    
    clean_note = tonic_arg.strip().upper()
    # Normalize notes
    if clean_note in SHRUTI_FREQUENCIES:
        return SHRUTI_FREQUENCIES[clean_note]
    # Check case-insensitive
    for k, v in SHRUTI_FREQUENCIES.items():
        if k.upper() == clean_note:
            return v
    print(f"Warning: Unknown shruti '{tonic_arg}'. Defaulting to auto-detection.")
    return 0.0


def print_ascii_swara_histogram(pcd: np.ndarray, num_bins: int = 120):
    """Prints a terminal visual ASCII bar chart showing vocal energy across the 12 swarasthanas."""
    print("\n" + "─" * 60)
    print("VOCAL PITCH CLASS DISTRIBUTION (SWARASTHANAS)")
    print("─" * 60)
    
    bin_width = 1200.0 / num_bins
    swara_labels = {
        0: "S  (Shadjam)",
        1: "R1 (Shuddha Ri)",
        2: "R2 (Chatushruti Ri / G1)",
        3: "G2 (Sadharana Ga / R3)",
        4: "G3 (Antara Ga)",
        5: "M1 (Shuddha Ma)",
        6: "M2 (Prati Ma)",
        7: "P  (Panchamam)",
        8: "D1 (Shuddha Dha)",
        9: "D2 (Chatushruti Dha / N1)",
        10: "N2 (Kaisiki Ni / D3)",
        11: "N3 (Kakali Ni)",
    }

    max_energy = 0.001
    energies = {}
    for st, label in swara_labels.items():
        cent_val = SWARASTHANA_CENTS[st]
        bin_idx = int(round(cent_val / bin_width)) % num_bins
        # Sum +/- 3 bins
        indices = [(bin_idx + offset) % num_bins for offset in range(-3, 4)]
        e = float(np.sum(pcd[indices]))
        energies[st] = e
        if e > max_energy:
            max_energy = e

    for st in range(12):
        e = energies[st]
        bar_len = int((e / max_energy) * 32)
        bar = "█" * bar_len
        pct = (e / (sum(energies.values()) + 1e-9)) * 100
        marker = " ◄ [ACTIVE]" if pct > 7.0 else ""
        print(f"{swara_labels[st]:<28} │ {bar:<32} {pct:4.1f}%{marker}")
    print("─" * 60)


def display_results(track_data: dict, predictions: list):
    """Nicely displays raga identification output in terminal."""
    identifier = RagaIdentifier()
    pcd = identifier.compute_observed_pcd(track_data["cents_folded"], track_data["confidences"])
    print_ascii_swara_histogram(pcd)

    print("\n" + "=" * 60)
    print("🎯 CARNATIC RAGA IDENTIFICATION RESULTS")
    print("=" * 60)
    print(f"• Estimated Tonic (S): {track_data['tonic_hz']:.1f} Hz")
    print(f"• Audio Duration:      {track_data['audio_duration_sec']:.2f} seconds")

    if not predictions:
        print("No raga confidently identified.")
        return

    top = predictions[0]
    print(f"\n🏆 TOP MATCH: {top.raga_name.upper()} ({top.confidence * 100:.1f}% Confidence)")
    print(f"  • Description: {top.description}")
    print(f"  • Detected Swaras: {', '.join(top.detected_swaras)}")
    if top.matched_prayogas:
        print(f"  • Characteristic Prayogas Heard:")
        for phrase in top.matched_prayogas:
            print(f"    - {phrase}")

    print("\nTop 5 Potential Candidates:")
    print(f"  {'Rank':<5} {'Raga':<20} {'Confidence':<12} {'Combo (PCDD)':<14} {'PCD Match':<11} {'Scale Match'}")
    print("  " + "─" * 70)
    for rank, p in enumerate(predictions[:5], 1):
        dyad_str = f"{p.dyad_similarity:6.2f}" if hasattr(p, "dyad_similarity") else "  -   "
        print(f"  {rank:<5} {p.raga_name:<20} {p.confidence * 100:5.1f}%      {dyad_str:<14} {p.pcd_similarity:6.2f}      {p.swara_consistency:6.2f}")
    print("=" * 72 + "\n")


def command_identify_file(args):
    """Analyzes an audio file and identifies the raga."""
    if not os.path.isfile(args.file):
        print(f"Error: File not found: {args.file}")
        sys.exit(1)

    print(f"Loading and analyzing audio: {args.file}...")
    user_tonic = parse_tonic_arg(args.tonic) if args.tonic else None

    track_data = load_audio_and_track_pitch(args.file, user_tonic_hz=user_tonic)
    identifier = RagaIdentifier()
    preds = identifier.identify_raga(
        cents_folded=track_data["cents_folded"],
        confidences=track_data["confidences"],
        top_k=5,
        cents_unfolded=track_data.get("cents_unfolded"),
    )
    display_results(track_data, preds)


def command_listen_mic(args):
    """Records live singing from microphone and performs instant raga recognition."""
    import sounddevice as sd
    import soundfile as sf

    sr = 22050
    duration = args.duration
    print("\n" + "=" * 60)
    print("🎤 LIVE CARNATIC SINGING LISTENER")
    print("=" * 60)
    print(f"Will record {duration} seconds from your default microphone.")
    print("Tip: Sing a melodic phrase, alapana, or swaras with steady pitch.\n")

    user_tonic = parse_tonic_arg(args.tonic) if args.tonic else None
    if user_tonic:
        print(f"Tonic calibrated to: {user_tonic:.1f} Hz")
    else:
        print("Tonic: Auto-detect (listening for your Adhara Shadjam S)")

    for countdown in [3, 2, 1]:
        print(f"Starting in {countdown}...")
        time.sleep(0.9)

    print("\n🔴 RECORDING NOW... (Sing clearly into your microphone!)")
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype='float32')
    sd.wait()
    print("✅ Recording complete! Processing pitch tracks...")

    audio = np.squeeze(audio)
    # Save temporary recording
    tmp_path = "user_mic_recording.wav"
    sf.write(tmp_path, audio, sr)

    # Run analysis
    track_data = load_audio_and_track_pitch(tmp_path, user_tonic_hz=user_tonic)
    identifier = RagaIdentifier()
    preds = identifier.identify_raga(
        cents_folded=track_data["cents_folded"],
        confidences=track_data["confidences"],
        top_k=5,
        cents_unfolded=track_data.get("cents_unfolded"),
    )
    display_results(track_data, preds)


def command_tanpura(args):
    """Plays or generates an acoustic Tanpura drone."""
    tonic_hz = parse_tonic_arg(args.tonic) or 146.83 # D3 default
    duration = args.duration
    out_file = args.output or "tanpura_drone.wav"

    print(f"Generating Tanpura drone (Tonic: {tonic_hz:.2f} Hz, Duration: {duration}s)...")
    save_tanpura_wav(out_file, tonic_hz=tonic_hz, duration_sec=duration)
    print(f"✅ Tanpura drone saved to: {out_file}")

    if args.play:
        import sounddevice as sd
        import soundfile as sf
        print("Playing Tanpura through speakers (Press Ctrl+C to stop)...")
        data, sr = sf.read(out_file)
        sd.play(data, sr)
        sd.wait()


def command_sing(args):
    """Demonstrates vocal synthesis of a raga with authentic gamakas."""
    raga_name = args.raga
    raga = get_raga(raga_name)
    if not raga:
        print(f"Error: Raga '{raga_name}' not in database. Run 'list-ragas' to view supported ragas.")
        sys.exit(1)

    tonic_hz = parse_tonic_arg(args.tonic) or 146.83
    out_file = args.output or f"sing_{raga_name.lower()}.wav"

    print(f"Synthesizing vocal demonstration of {raga_name} with microtonal gamakas...")
    generate_raga_sample_audio(raga_name, out_file, tonic_hz=tonic_hz)
    print(f"✅ Generated audio saved to: {out_file}")

    if args.play:
        import sounddevice as sd
        import soundfile as sf
        print(f"Playing vocal phrase for {raga_name}...")
        data, sr = sf.read(out_file)
        sd.play(data, sr)
        sd.wait()


def command_list_ragas(args):
    """Lists all supported ragas with scale information."""
    print("\n" + "=" * 70)
    print(f"{'SUPPORTED CARNATIC RAGAS':^70}")
    print("=" * 70)
    for name, raga in sorted(RAGA_DATABASE.items()):
        type_str = f"{raga.melakarta_no}th Melakarta" if raga.is_melakarta else f"Janya (Parent: {raga.melakarta_no})"
        print(f"\n🎵 {name.upper()} [{type_str}]")
        print(f"   Arohana:   {' - '.join(raga.arohana)}")
        print(f"   Avarohana: {' - '.join(raga.avarohana)}")
        print(f"   Vadi/Samvadi: {raga.vadi} / {raga.samvadi}")
        print(f"   About: {raga.description}")
    print("\n" + "=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Carnatic Raga AI - Singing Listener & Raga Identifier")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Command: identify
    p_id = subparsers.add_parser("identify", help="Identify raga from an audio file")
    p_id.add_argument("file", help="Path to audio file (.wav, .mp3, .flac)")
    p_id.add_argument("--tonic", help="Tonic / Shruti (e.g. 'D3', 'C#3', or Hz '146.83'). Default: auto-detect")

    # Command: listen
    p_mic = subparsers.add_parser("listen", help="Listen live from microphone and identify raga")
    p_mic.add_argument("--duration", type=float, default=15.0, help="Recording duration in seconds (default: 15s)")
    p_mic.add_argument("--tonic", help="Tonic / Shruti (e.g. 'D3', 'C#3', or Hz). Default: auto-detect")

    # Command: tanpura
    p_tan = subparsers.add_parser("tanpura", help="Generate/play Tanpura drone")
    p_tan.add_argument("--tonic", default="D3", help="Tonic shruti (default: D3 / 146.83 Hz)")
    p_tan.add_argument("--duration", type=float, default=15.0, help="Duration in seconds (default: 15s)")
    p_tan.add_argument("--output", help="Output .wav filename")
    p_tan.add_argument("--play", action="store_true", help="Play through speakers immediately")

    # Command: sing
    p_sing = subparsers.add_parser("sing", help="Synthesize singing demonstration of a raga")
    p_sing.add_argument("raga", help="Name of raga (e.g. Mohanam, Kalyani, Todi)")
    p_sing.add_argument("--tonic", default="D3", help="Tonic shruti (default: D3)")
    p_sing.add_argument("--output", help="Output .wav filename")
    p_sing.add_argument("--play", action="store_true", help="Play through speakers immediately")

    # Command: list-ragas
    subparsers.add_parser("list-ragas", help="List all supported ragas in database")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(0)

    if args.command == "identify":
        command_identify_file(args)
    elif args.command == "listen":
        command_listen_mic(args)
    elif args.command == "tanpura":
        command_tanpura(args)
    elif args.command == "sing":
        command_sing(args)
    elif args.command == "list-ragas":
        command_list_ragas(args)


if __name__ == "__main__":
    main()
