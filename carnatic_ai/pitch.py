"""
Audio Pitch Tracking and Tonic (Adhara Shadjam) Estimation for Carnatic Singing.
Features:
- YIN pitch tracking algorithm optimized for vocal range with confidence scoring.
- Tonic (Adhara Shadjam) automatic estimation and cent normalization.
- Gamaka-aware pitch smoothing and filtering.
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
import soundfile as sf


# Standard Indian Classical Shruti / Pitch Name mapping to approximate frequency (Hz)
SHRUTI_FREQUENCIES: Dict[str, float] = {
    "A2": 110.00,
    "A#2": 116.54, "Bb2": 116.54,
    "B2": 123.47,
    "C3": 130.81,  # 1 katte (Male standard low)
    "C#3": 138.59, # 1.5 katte
    "D3": 146.83,  # 2 katte (Male standard)
    "D#3": 155.56, # 2.5 katte
    "E3": 164.81,  # 3 katte
    "F3": 174.61,  # 4 katte
    "F#3": 185.00, # 4.5 katte
    "G3": 196.00,  # 5 katte (Female low / Male high)
    "G#3": 207.65, # 5.5 katte
    "A3": 220.00,  # 6 katte
    "A#3": 233.08, # 6.5 katte
    "B3": 246.94,  # 7 katte
    "C4": 261.63,  # Female standard (Middle C)
    "C#4": 277.18,
    "D4": 293.66,
    "D#4": 311.13,
    "E4": 329.63,
}


def hz_to_cents(f: np.ndarray, f_ref: float) -> np.ndarray:
    """Converts frequencies in Hz to cents relative to a reference tonic frequency f_ref."""
    with np.errstate(divide='ignore', invalid='ignore'):
        cents = 1200.0 * np.log2(np.where(f > 0, f / f_ref, 1.0))
        cents[f <= 0] = np.nan
    return cents


def cents_to_hz(cents: np.ndarray, f_ref: float) -> np.ndarray:
    """Converts cents relative to reference tonic f_ref back to Hz."""
    return f_ref * (2.0 ** (cents / 1200.0))


def fold_cents_to_octave(cents: np.ndarray) -> np.ndarray:
    """Folds cent values into a single octave [0, 1200) cents."""
    folded = np.copy(cents)
    valid = ~np.isnan(folded)
    folded[valid] = folded[valid] % 1200.0
    return folded


def yin_pitch_track(
    audio: np.ndarray,
    sr: int,
    frame_size: int = 2048,
    hop_size: int = 256,
    f_min: float = 80.0,
    f_max: float = 1600.0,
    threshold: float = 0.12,
    energy_thresh: float = 0.005,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes vocal pitch track using the YIN algorithm with parabolic interpolation.
    
    Returns:
        times: Array of time points (seconds)
        pitches: Array of fundamental frequencies (Hz), with 0.0 for unvoiced
        confidences: Array of voicing confidences [0.0, 1.0]
    """
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)  # Mono conversion
    
    # Normalize audio
    max_amp = np.max(np.abs(audio))
    if max_amp > 1e-6:
        audio = audio / max_amp

    min_tau = max(1, int(sr / f_max))
    max_tau = min(frame_size - 1, int(sr / f_min))
    
    num_frames = max(1, (len(audio) - frame_size) // hop_size + 1)
    pitches = np.zeros(num_frames)
    confidences = np.zeros(num_frames)
    times = np.arange(num_frames) * hop_size / sr

    for i in range(num_frames):
        start = i * hop_size
        frame = audio[start : start + frame_size]
        
        # Check energy
        rms = np.sqrt(np.mean(frame ** 2))
        if rms < energy_thresh:
            continue

        # Step 1: Difference Function
        # d_t(tau) = sum_{j=1}^W (x_j - x_{j+tau})^2
        w_size = frame_size // 2
        d = np.zeros(max_tau + 1)
        x = frame[:w_size]
        
        for tau in range(1, max_tau + 1):
            diff = x - frame[tau : tau + w_size]
            d[tau] = np.sum(diff ** 2)

        # Step 2: Cumulative Mean Normalized Difference Function
        # d'_t(tau) = d_t(tau) / ( (1/tau) * sum_{j=1}^tau d_t(j) )
        d_prime = np.zeros_like(d)
        d_prime[0] = 1.0
        running_sum = 0.0
        for tau in range(1, max_tau + 1):
            running_sum += d[tau]
            if running_sum > 0:
                d_prime[tau] = d[tau] * tau / running_sum
            else:
                d_prime[tau] = 1.0

        # Step 3: Absolute Thresholding
        tau_candidate = -1
        for tau in range(min_tau, max_tau):
            if d_prime[tau] < threshold:
                while tau + 1 < max_tau and d_prime[tau + 1] < d_prime[tau]:
                    tau += 1
                tau_candidate = tau
                break

        # Fallback to global minimum within range if below 0.35
        if tau_candidate == -1:
            local_min = min_tau + np.argmin(d_prime[min_tau : max_tau + 1])
            if d_prime[local_min] < 0.35:
                tau_candidate = local_min

        if tau_candidate > 0:
            # Step 4: Parabolic Interpolation for sub-sample precision
            t0 = tau_candidate
            if 0 < t0 < len(d_prime) - 1:
                alpha = d_prime[t0 - 1]
                beta = d_prime[t0]
                gamma = d_prime[t0 + 1]
                denom = 2 * (alpha - 2 * beta + gamma)
                if abs(denom) > 1e-6:
                    delta = (alpha - gamma) / denom
                    t_est = t0 + delta
                else:
                    t_est = float(t0)
            else:
                t_est = float(t0)

            est_freq = sr / t_est
            if f_min <= est_freq <= f_max:
                pitches[i] = est_freq
                confidences[i] = max(0.0, 1.0 - d_prime[t0])

    return times, pitches, confidences


def estimate_tonic(
    pitches: np.ndarray,
    confidences: np.ndarray,
    min_confidence: float = 0.5,
    search_range: Tuple[float, float] = (100.0, 300.0),
) -> float:
    """
    Estimates the Adhara Shadjam (Tonic S) frequency of a Carnatic singer.
    Leverages the natural acoustic resonance where Shadjam (S) and Panchamam (P, ~1.5x S)
    dominate the vocal trajectory.
    """
    valid_mask = (confidences >= min_confidence) & (pitches >= 70.0) & (pitches <= 1600.0)
    voiced_pitches = pitches[valid_mask]

    if len(voiced_pitches) < 15:
        # Fallback to D3 (Male 2 katte) if not enough voiced frames
        return 146.83

    # Fold high-octave instruments (e.g., Carnatic flute / violin playing 350-1400 Hz)
    # into the standard 100-320 Hz tonic reference octave for register scoring.
    vp_reg = voiced_pitches.copy()
    while np.median(vp_reg) > 320.0:
        vp_reg = vp_reg / 2.0

    # Candidate search between search_range[0] and search_range[1] with 0.5-Hz steps
    candidates = np.linspace(search_range[0], search_range[1], int(search_range[1] - search_range[0]) * 2 + 1)
    scores = np.zeros_like(candidates)
    n_pts = len(voiced_pitches)

    for i, s_cand in enumerate(candidates):
        # Convert all voiced pitches to cents relative to s_cand
        cents = 1200.0 * np.log2(voiced_pitches / s_cand) % 1200.0
        
        # Check candidate S (0 / 1200 cents), octave S' (1200 cents), and consonant intervals P (702) & M1 (498)
        dist_s = np.minimum(cents, 1200.0 - cents)
        dist_p = np.abs(cents - 701.955)
        dist_m = np.abs(cents - 498.045)
        
        score_s = np.sum(np.exp(-0.5 * (dist_s / 30.0) ** 2))
        score_p = np.sum(np.exp(-0.5 * (dist_p / 30.0) ** 2))
        score_m = np.sum(np.exp(-0.5 * (dist_m / 30.0) ** 2))
        
        # Consonance support
        consonance = max(score_p, score_m * 0.8)
        raw_score = score_s * 2.5 + consonance * 0.8

        # Unfolded register awareness:
        # In Carnatic singing/playing, S is the grounding root of the central octave (Madhya Sthayi).
        # Normal range spans [0.88 * s_cand, 2.15 * s_cand].
        frac_below = np.sum(vp_reg < s_cand * 0.88) / n_pts
        frac_in_octave = np.sum((vp_reg >= s_cand * 0.88) & (vp_reg <= s_cand * 2.15)) / n_pts
        
        register_multiplier = (frac_in_octave ** 1.5) * max(0.05, 1.0 - frac_below * 2.8)
        scores[i] = raw_score * register_multiplier

    best_idx = np.argmax(scores)
    best_cand = float(candidates[best_idx])
    
    # Octave disambiguation: if best_cand is > 220Hz and has strong half-octave pitch presence, fold down
    if best_cand > 220.0:
        half_cand = best_cand / 2.0
        if half_cand >= search_range[0]:
            # Check how many voiced notes were near half_cand
            near_half = np.sum(np.abs(voiced_pitches - half_cand) < 10.0)
            if near_half > 5:
                best_cand = half_cand

    return best_cand


def detect_first_sustained_pitch(
    pitches: np.ndarray,
    confidences: np.ndarray,
    min_frames: int = 8,
) -> Optional[float]:
    """
    Finds the median frequency of the very first sustained sung note in the performance.
    In Carnatic vocal music (especially arohana or alapana), the initial sustained note is almost always S.
    """
    valid = (confidences >= 0.5) & (pitches >= 70.0)
    current_seg = []
    for p, v in zip(pitches, valid):
        if v:
            current_seg.append(p)
        else:
            if len(current_seg) >= min_frames:
                med = float(np.median(current_seg))
                std = float(np.std(current_seg))
                if std < 15.0 and 80.0 <= med <= 400.0:
                    return med
            current_seg = []

    if len(current_seg) >= min_frames:
        med = float(np.median(current_seg))
        std = float(np.std(current_seg))
        if std < 15.0 and 80.0 <= med <= 400.0:
            return med

    return None


def refine_tonic_around(
    nominal_hz: float,
    voiced_pitches: np.ndarray,
    cent_radius: float = 85.0,
    steps: int = 69,
) -> float:
    """
    Micro-tunes the Adhara Shadjam (S) around a nominal frequency within +/- cent_radius cents
    to match the singer's natural vocal centroid.
    """
    if len(voiced_pitches) < 15 or nominal_hz <= 0:
        return nominal_hz

    cents_range = np.linspace(-cent_radius, cent_radius, steps)
    test_hz_candidates = nominal_hz * (2.0 ** (cents_range / 1200.0))
    scores = np.zeros_like(test_hz_candidates)

    for i, s_cand in enumerate(test_hz_candidates):
        cents = 1200.0 * np.log2(voiced_pitches / s_cand) % 1200.0
        dist_s = np.minimum(cents, 1200.0 - cents)
        dist_p = np.abs(cents - 701.955)
        # S and P harmonic peak alignment with sharp Gaussian
        score_s = np.sum(np.exp(-0.5 * (dist_s / 25.0) ** 2))
        score_p = np.sum(np.exp(-0.5 * (dist_p / 25.0) ** 2))
        scores[i] = score_s * 2.0 + score_p * 1.0

    best_idx = np.argmax(scores)
    return float(test_hz_candidates[best_idx])


def extract_pitch_candidates(
    pitches: np.ndarray,
    confidences: np.ndarray,
    min_confidence: float = 0.45,
    max_candidates: int = 8,
) -> List[Tuple[float, float]]:
    """
    Ascertains the full list of prominent pitch frequencies actually sung/played in the audio
    (ignoring start-pitch bias), then scores each peak as a candidate Adhara Shadjam (S)
    using S-P-M consonance and octave-folded register awareness.
    Returns a sorted list of (candidate_tonic_hz, normalized_prior) pairs.
    """
    vp = pitches[(confidences >= min_confidence) & (pitches >= 70.0) & (pitches <= 1600.0)]
    if len(vp) < 15:
        return [(146.83, 1.0)]

    # 1. Build circular 120-bin chroma histogram relative to 100 Hz to find actual pitch clusters
    c_abs = (1200.0 * np.log2(vp / 100.0)) % 1200.0
    hist, _ = np.histogram(c_abs, bins=120, range=(0.0, 1200.0))
    k = np.exp(-0.5 * (np.arange(-3, 4) * 10.0 / 18.0) ** 2)
    k /= np.sum(k)
    sm = np.convolve(np.pad(hist, 3, mode='wrap'), k, mode='valid')

    peaks = []
    max_sm = np.max(sm) if len(sm) > 0 else 0.0
    for i in range(120):
        if sm[i] > sm[(i - 1) % 120] and sm[i] >= sm[(i + 1) % 120] and sm[i] > max_sm * 0.08:
            cent_peak = (i + 0.5) * 10.0
            hz = 100.0 * (2.0 ** (cent_peak / 1200.0))
            while hz < 95.0:
                hz *= 2.0
            while hz > 280.0:
                hz /= 2.0
            peaks.append((hz, float(sm[i])))

    peaks.sort(key=lambda x: x[1], reverse=True)
    cands: List[Tuple[float, float]] = []
    # Add top raw pitch peaks AND their implied S = P / 1.5 roots (for upper-tetrachord melodies)
    expanded_peaks = list(peaks)
    for hz, w in peaks[:3]:
        p_root = hz / 1.5
        while p_root < 95.0:
            p_root *= 2.0
        while p_root > 280.0:
            p_root /= 2.0
        expanded_peaks.append((p_root, w * 0.85))

    for hz, w in expanded_peaks:
        if all(abs(1200.0 * np.log2(hz / h0)) > 45.0 for h0, _ in cands):
            cands.append((hz, w))
        if len(cands) >= max_candidates:
            break

    if not cands:
        return [(estimate_tonic(pitches, confidences), 1.0)]

    # 2. Score each ascertained pitch peak for S-P-M consonance & register alignment (no start-pitch bias)
    vp_reg = vp.copy()
    while np.median(vp_reg) > 320.0:
        vp_reg = vp_reg / 2.0

    scored = []
    for hz_base, _ in cands:
        # Test both the folded octave and its double (up to 280 Hz) so female vocalists (196-260 Hz)
        # aren't stuck in the 98-130 Hz sub-octave against a 200-450 Hz register.
        oct_options = [hz_base]
        if hz_base * 2.0 <= 280.0:
            oct_options.append(hz_base * 2.0)

        best_oct_ref = None
        best_oct_sc = -1.0
        for hz_opt in oct_options:
            ref = refine_tonic_around(hz_opt, vp, cent_radius=40.0)
            cents = (1200.0 * np.log2(vp / ref)) % 1200.0
            ds = np.minimum(cents, 1200.0 - cents)
            dp = np.abs(cents - 701.955)
            dm = np.abs(cents - 498.045)
            ss = np.sum(np.exp(-0.5 * (ds / 30.0) ** 2))
            sp = np.sum(np.exp(-0.5 * (dp / 30.0) ** 2))
            sm_c = np.sum(np.exp(-0.5 * (dm / 30.0) ** 2))
            raw = ss * 2.0 + sp * 1.4 + sm_c * 0.5
            fb = np.sum(vp_reg < ref * 0.88) / len(vp_reg)
            fi = np.sum((vp_reg >= ref * 0.88) & (vp_reg <= ref * 2.15)) / len(vp_reg)
            reg = (fi ** 1.2) * max(0.1, 1.0 - fb * 2.2)
            sc = float(raw * reg)
            if sc > best_oct_sc:
                best_oct_sc = sc
                best_oct_ref = ref

        if best_oct_ref is not None:
            scored.append((best_oct_ref, best_oct_sc))

    max_sc = max(s for _, s in scored) if scored else 1.0
    return [(h, s / (max_sc + 1e-9)) for h, s in sorted(scored, key=lambda x: x[1], reverse=True)]


def load_audio_and_track_pitch(
    file_path: str,
    target_sr: int = 22050,
    user_tonic_hz: Optional[float] = None,
) -> Dict:
    """
    Reads an audio file, extracts pitch tracks, determines the tonic,
    and returns normalized cent contour.
    """
    audio, sr = sf.read(file_path)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # Resample if necessary using scipy
    if sr != target_sr:
        from scipy import signal
        num_samples = int(len(audio) * target_sr / sr)
        audio = signal.resample(audio, num_samples)
        sr = target_sr

    times, pitches, confs = yin_pitch_track(audio, sr=sr)
    
    valid_mask = (confs >= 0.45) & (pitches >= 70.0)
    vp = pitches[valid_mask]

    first_note = detect_first_sustained_pitch(pitches, confs)

    # Determine Adhara Shadjam (Tonic S):
    # 1. If the user explicitly selected a Shruti, respect it and micro-tune within +/- 85 cents (~5% freq tolerance).
    # 2. If Shruti is Auto, use the first sustained note ONLY if it sits in the normal tonic register (<= 270 Hz)
    #    and at least 70% of sung pitches are >= 0.84 * first_note (so starting on G3/P/S' doesn't hijack S).
    if user_tonic_hz is not None and user_tonic_hz > 0:
        tonic_hz = refine_tonic_around(user_tonic_hz, vp, cent_radius=35.0)
    else:
        use_first = False
        if first_note is not None and len(vp) > 0 and first_note <= 270.0:
            frac_above = float(np.sum(vp >= first_note * 0.84)) / len(vp)
            if frac_above >= 0.70:
                use_first = True

        if use_first:
            tonic_hz = refine_tonic_around(first_note, vp, cent_radius=65.0)
        else:
            base_est = estimate_tonic(pitches, confs)
            tonic_hz = refine_tonic_around(base_est, vp, cent_radius=55.0)

    cents = hz_to_cents(pitches, tonic_hz)
    folded_cents = fold_cents_to_octave(cents)

    return {
        "audio_duration_sec": len(audio) / sr,
        "sample_rate": sr,
        "tonic_hz": tonic_hz,
        "times": times,
        "pitches_hz": pitches,
        "confidences": confs,
        "cents_unfolded": cents,
        "cents_folded": folded_cents,
    }
