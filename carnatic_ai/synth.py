"""
Carnatic Vocal Melody & Gamaka Synthesizer.
Synthesizes realistic continuous pitch trajectories and vocal-like audio
with natural portamento (jaru), microtonal oscillations (kampita), and vocal formants.
Used both for automated benchmarking/testing of raga recognition and for the singing playback engine.
"""

import numpy as np
import soundfile as sf
from typing import List, Optional, Tuple

from .theory import SWARA_TO_SEMITONE, SWARASTHANA_CENTS


# Typical Formant frequencies and bandwidths for vocal vowel 'A' (as in 'Saa')
FORMANT_FREQS = [800.0, 1200.0, 2500.0, 3500.0]
FORMANT_BANDWIDTHS = [80.0, 100.0, 120.0, 150.0]


def swara_to_cent_offset(swara: str) -> float:
    """Translates a swara name to its cent offset from tonic S (0 cents)."""
    clean_sw = swara.strip().replace("'", "")
    st = SWARA_TO_SEMITONE.get(clean_sw, 0)
    cent = SWARASTHANA_CENTS.get(st, 0)
    # Check if upper octave note (e.g., S', R', G')
    if "'" in swara or "’" in swara:
        cent += 1200
    # Check if lower octave note (e.g., S., N., D.)
    elif "." in swara:
        cent -= 1200
    return float(cent)


def build_continuous_pitch_curve(
    swaras: List[str],
    durations: List[float],
    tonic_hz: float = 146.83,
    sr: int = 22050,
    apply_gamaka: bool = True,
) -> np.ndarray:
    """
    Constructs a smooth, continuous frequency curve in Hz with natural transitions (jaru)
    and authentic gamaka oscillations.
    """
    total_duration = sum(durations)
    total_samples = int(total_duration * sr)
    pitch_curve = np.zeros(total_samples)

    current_idx = 0
    prev_target_hz = tonic_hz

    for swara, dur in zip(swaras, durations):
        n_samples = int(dur * sr)
        if n_samples <= 0:
            continue

        cent_offset = swara_to_cent_offset(swara)
        target_hz = tonic_hz * (2.0 ** (cent_offset / 1200.0))

        # Time array for this note
        t_note = np.linspace(0, dur, n_samples, endpoint=False)

        # 1. Base Portamento (Jaru glide transition from previous note)
        glide_dur_samples = min(int(0.10 * sr), n_samples // 3)
        if glide_dur_samples > 0:
            glide = np.linspace(0, 1, glide_dur_samples)
            # Smooth cosine transition
            glide_curve = 0.5 * (1 - np.cos(np.pi * glide))
            freq_base = np.full(n_samples, target_hz)
            freq_base[:glide_dur_samples] = prev_target_hz + (target_hz - prev_target_hz) * glide_curve
        else:
            freq_base = np.full(n_samples, target_hz)

        # 2. Gamaka Oscillations
        freq_mod = np.zeros(n_samples)
        if apply_gamaka:
            clean_sw = swara.strip().replace("'", "").replace(".", "")
            
            # Kampita gamaka for sensitive oscillation notes (e.g., G2, R1, D1, N2, or G3 in certain ragas)
            if clean_sw in ["G2", "R1", "D1", "N2"]:
                # 4.5 Hz oscillation with ~35 cent amplitude
                osc_freq = 4.8
                cent_amp = 35.0
                mod_ratio = 2.0 ** (cent_amp * np.sin(2 * np.pi * osc_freq * t_note) / 1200.0)
                freq_base *= mod_ratio
            else:
                # Gentle vocal vibrato (5.5 Hz, ~12 cent amplitude)
                vibrato_ramp = np.minimum(1.0, t_note / 0.15) # Vibrato starts after note onset
                vibrato = 12.0 * vibrato_ramp * np.sin(2 * np.pi * 5.5 * t_note)
                freq_base *= 2.0 ** (vibrato / 1200.0)

        end_idx = min(total_samples, current_idx + n_samples)
        pitch_curve[current_idx:end_idx] = freq_base[: end_idx - current_idx]
        current_idx = end_idx
        prev_target_hz = target_hz

    # Pad remaining if rounding discrepancy
    if current_idx < total_samples:
        pitch_curve[current_idx:] = prev_target_hz

    return pitch_curve


def synthesize_vocal_audio(
    pitch_curve_hz: np.ndarray,
    sr: int = 22050,
    voice_timbre: str = "vocal",
) -> np.ndarray:
    """
    Synthesizes rich acoustic vocal-like waveform from a continuous pitch curve.
    Uses phase integration of instantaneous frequency + harmonic formant filtering.
    """
    dt = 1.0 / sr
    # Integrate instantaneous frequency to get phase: phi(t) = 2 * pi * sum(f(t) * dt)
    phases = 2 * np.pi * np.cumsum(pitch_curve_hz) * dt

    # Harmonic series (up to 12 harmonics)
    harmonics = [
        (1, 1.0),
        (2, 0.70),
        (3, 0.50),
        (4, 0.35),
        (5, 0.25),
        (6, 0.18),
        (7, 0.12),
        (8, 0.08),
        (9, 0.06),
        (10, 0.04),
    ]

    raw_signal = np.zeros_like(pitch_curve_hz)
    for h_num, h_amp in harmonics:
        raw_signal += h_amp * np.sin(h_num * phases)

    # Apply formant filtering to give vocal vowel resonance
    from scipy.signal import butter, lfilter, iirpeak
    # Vocal formant peaks
    filtered = np.copy(raw_signal)
    for f_res, bw in zip(FORMANT_FREQS, FORMANT_BANDWIDTHS):
        if f_res < sr / 2 - 100:
            Q = f_res / bw
            b, a = iirpeak(f_res, Q, fs=sr)
            formant_band = lfilter(b, a, raw_signal)
            filtered += 0.8 * formant_band

    # Gentle envelope on phrase boundaries
    attack_len = int(0.04 * sr)
    release_len = int(0.08 * sr)
    
    if len(filtered) > attack_len + release_len:
        filtered[:attack_len] *= np.linspace(0, 1, attack_len)
        filtered[-release_len:] *= np.linspace(1, 0, release_len)

    # Normalize amplitude
    max_amp = np.max(np.abs(filtered))
    if max_amp > 1e-6:
        filtered = (filtered / max_amp) * 0.88

    return filtered


def generate_raga_sample_audio(
    raga_name: str,
    output_path: str,
    tonic_hz: float = 146.83,
    custom_swaras: Optional[List[str]] = None,
    note_duration: float = 0.55,
    sr: int = 22050,
) -> str:
    """
    Generates a high-fidelity synthetic vocal phrase for a raga and saves to WAV.
    If custom_swaras is not provided, concatenates the raga's characteristic prayogas.
    """
    from .theory import get_raga

    raga = get_raga(raga_name)
    if raga is None:
        raise ValueError(f"Unknown raga: {raga_name}")

    if custom_swaras is not None:
        swara_sequence = custom_swaras
    else:
        # Build comprehensive melodic phrase from arohana, prayogas, and avarohana
        swara_sequence = []
        # Arohana
        swara_sequence.extend(raga.arohana)
        # Characteristic prayogas
        for p in raga.characteristic_prayogas[:2]:
            swara_sequence.extend(p)
        # Avarohana
        swara_sequence.extend(raga.avarohana)

    durations = [note_duration] * len(swara_sequence)
    # Give sustained length to nyasa/ending notes
    if len(durations) > 0:
        durations[-1] = note_duration * 1.8
        durations[len(raga.arohana) - 1] = note_duration * 1.5

    pitch_curve = build_continuous_pitch_curve(
        swara_sequence,
        durations,
        tonic_hz=tonic_hz,
        sr=sr,
        apply_gamaka=True,
    )

    audio = synthesize_vocal_audio(pitch_curve, sr=sr)
    sf.write(output_path, audio, sr)
    return output_path
