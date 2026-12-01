"""
Acoustic Tanpura Synthesizer for Carnatic Shruti Reference.
Synthesizes the traditional four-string Tanpura pluck pattern (Pa - Sa - Sa - Sa)
with harmonic overtones and the characteristic buzz (jawari).
"""

import numpy as np
import soundfile as sf
from typing import Optional


def synthesize_tanpura_string(
    freq: float,
    duration: float = 2.5,
    sr: int = 22050,
    jawari_strength: float = 0.35,
) -> np.ndarray:
    """
    Synthesizes a single plucked Tanpura string with realistic jawari (buzz) overtones.
    """
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    
    # Fundamental and rich harmonics (up to 18 harmonics for rich acoustic buzz)
    harmonics = [
        (1.0, 1.0, 1.2),     # fundamental
        (2.0, 0.75, 1.8),    # 2nd harmonic
        (3.0, 0.55, 2.2),    # 3rd harmonic (Panchama overtone)
        (4.0, 0.40, 2.8),    # 4th harmonic
        (5.0, 0.30, 3.2),    # 5th harmonic (Gandhara overtone)
        (6.0, 0.22, 3.8),
        (7.0, 0.15, 4.2),
        (8.0, 0.10, 4.8),
        (9.0, 0.08, 5.2),
        (10.0, 0.06, 5.8),
    ]
    
    # Jawari effect: subtle dynamic phase modulation representing string-thread boundary contact
    jawari_mod = jawari_strength * np.sin(2 * np.pi * 1.5 * t) * np.exp(-1.5 * t)

    signal = np.zeros_like(t)
    for mult, amp, decay_rate in harmonics:
        f_h = freq * mult
        if f_h < sr / 2:
            env = np.exp(-decay_rate * t)
            # Slight overtone shimmering
            phase_mod = jawari_mod * (mult / 3.0)
            signal += amp * env * np.sin(2 * np.pi * f_h * t + phase_mod)

    # Initial pluck transient
    attack_len = int(0.01 * sr)
    signal[:attack_len] *= np.linspace(0, 1, attack_len)

    return signal


def generate_tanpura_cycle(
    tonic_hz: float = 146.83, # D3
    sr: int = 22050,
    string_first: str = "P",   # "P" (Panchama), "M" (Madhyama), or "N" (Nishada)
    pluck_interval: float = 1.0,
    total_cycles: int = 2,
) -> np.ndarray:
    """
    Generates a continuous Tanpura cycle of Pa-Sa-Sa-Sa:
    - String 1: Panchama (P = 1.5 * tonic) or Madhyama (M1 = 4/3 * tonic)
    - String 2: Madhya Shadjam (S' = 2.0 * tonic)
    - String 3: Madhya Shadjam (S' = 2.0 * tonic)
    - String 4: Mandra Shadjam (S = 1.0 * tonic)
    """
    if string_first == "M":
        first_freq = tonic_hz * (4.0 / 3.0)
    elif string_first == "N":
        first_freq = tonic_hz * (15.0 / 8.0)
    else:
        first_freq = tonic_hz * 1.5  # P

    freqs = [
        first_freq,         # Pa
        tonic_hz * 2.0,     # Sa'
        tonic_hz * 2.0,     # Sa'
        tonic_hz * 1.0,     # Sa (Mandra)
    ]

    cycle_duration = pluck_interval * 4 + 1.5
    cycle_samples = int(cycle_duration * sr)
    one_cycle = np.zeros(cycle_samples)

    string_dur = 3.5
    for i, f in enumerate(freqs):
        pluck_start = int(i * pluck_interval * sr)
        snd = synthesize_tanpura_string(f, duration=string_dur, sr=sr)
        end_idx = min(len(one_cycle), pluck_start + len(snd))
        one_cycle[pluck_start:end_idx] += snd[: end_idx - pluck_start]

    # Repeat for total_cycles
    full_audio = np.tile(one_cycle, total_cycles)
    max_val = np.max(np.abs(full_audio))
    if max_val > 0:
        full_audio = (full_audio / max_val) * 0.85

    return full_audio


def save_tanpura_wav(filename: str, tonic_hz: float = 146.83, duration_sec: float = 10.0, sr: int = 22050):
    """Generates and writes a Tanpura drone audio file."""
    cycles = max(1, int(duration_sec / 5.5) + 1)
    audio = generate_tanpura_cycle(tonic_hz=tonic_hz, sr=sr, total_cycles=cycles)
    target_samples = int(duration_sec * sr)
    audio = audio[:target_samples]
    sf.write(filename, audio, sr)
    return filename
