"""
Gamaka Processing Engine for Carnatic Music.
Addresses head/tail inflection artifacts and microtonal oscillations:
1. Gamaka Head (Nokku / Spurita / Onset attack) pruning.
2. Gamaka Tail (Orikkai / Ravai / Release flick) pruning.
3. Kampita (Heavy microtonal oscillation 3.5 - 5.5 Hz) demodulation to extract
   the perceptual swarasthana anchor (sthirata).
4. Sanchara gesture segmentation separating ornamentations from anchor swaras.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from scipy.signal import medfilt


def demodulate_kampita_oscillations(
    cents: np.ndarray,
    confidences: np.ndarray,
    hop_sec: float = 256.0 / 22050.0,
    window_sec: float = 0.11,
) -> np.ndarray:
    """
    Demodulates kampita oscillations (typically 3.5 - 5.5 Hz) by tracking the central
    perceptual pitch anchor (sthirata) using an edge-preserving moving median filter.
    This prevents the crests and troughs of oscillations (e.g. G2 oscillating between
    R1 and M1 in Todi) from being erroneously classified as separate discrete notes.
    """
    demodulated = np.copy(cents)
    valid_mask = (~np.isnan(cents)) & (confidences >= 0.40)
    
    if np.sum(valid_mask) < 5:
        return demodulated

    # Calculate kernel size (must be odd integer)
    k_size = int(round(window_sec / hop_sec))
    if k_size % 2 == 0:
        k_size += 1
    k_size = max(5, min(k_size, 25))

    # Continuous chunks of voiced frames
    chunk_start = None
    for i, v in enumerate(valid_mask):
        if v and chunk_start is None:
            chunk_start = i
        elif not v and chunk_start is not None:
            chunk_len = i - chunk_start
            if chunk_len >= k_size:
                sub = cents[chunk_start:i]
                filtered = medfilt(sub, kernel_size=k_size)
                demodulated[chunk_start:i] = filtered
            chunk_start = None

    if chunk_start is not None:
        chunk_len = len(valid_mask) - chunk_start
        if chunk_len >= k_size:
            sub = cents[chunk_start:]
            filtered = medfilt(sub, kernel_size=k_size)
            demodulated[chunk_start:] = filtered

    return demodulated


def prune_gamaka_heads_and_tails(
    cents: np.ndarray,
    confidences: np.ndarray,
    hop_sec: float = 256.0 / 22050.0,
    max_inflection_sec: float = 0.085,
    min_anchor_sec: float = 0.160,
) -> np.ndarray:
    """
    Prunes ornamental onset heads (Nokku / Spurita) and release tails (Orikkai / Ravai).
    In Carnatic vocal music, singers initiate or terminate a sustained note with a rapid
    flick to a higher or lower semitone (lasting ~30-80ms). These boundary inflections
    belong to the musical gesture of the anchor note and must not be counted as separate swaras.
    """
    cleaned_cents = np.copy(cents)
    valid_mask = (~np.isnan(cents)) & (confidences >= 0.40)
    
    max_infl_frames = int(round(max_inflection_sec / hop_sec))
    min_anchor_frames = int(round(min_anchor_sec / hop_sec))

    # Find contiguous voiced segments
    segments: List[Tuple[int, int]] = []
    start = None
    for i, v in enumerate(valid_mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            segments.append((start, i))
            start = None
    if start is not None:
        segments.append((start, len(valid_mask)))

    for seg_start, seg_end in segments:
        seg_len = seg_end - seg_start
        # If segment is too short, leave as is
        if seg_len < min_anchor_frames + max_infl_frames:
            continue

        seg_cents = cents[seg_start:seg_end]

        # 1. Check HEAD (Onset inflection):
        # Look at the first max_infl_frames vs the following anchor
        head_frames = min(max_infl_frames, seg_len // 3)
        anchor_frames = min(min_anchor_frames, seg_len - head_frames)
        
        head_vals = seg_cents[:head_frames]
        anchor_vals = seg_cents[head_frames : head_frames + anchor_frames]
        
        head_med = np.median(head_vals)
        anchor_med = np.median(anchor_vals)
        anchor_std = np.std(anchor_vals)

        # If the anchor is steady and the head is an unstable/brief flick (not a steady note),
        # clamp head to the anchor pitch
        diff_head = abs(head_med - anchor_med)
        if 60.0 <= diff_head <= 400.0 and anchor_std < 45.0 and (np.std(head_vals) > 22.0 or head_frames <= 4):
            cleaned_cents[seg_start : seg_start + head_frames] = anchor_med

        # 2. Check TAIL (Release inflection / Orikkai):
        tail_frames = min(max_infl_frames, seg_len // 3)
        anchor_body_vals = seg_cents[seg_len - tail_frames - anchor_frames : seg_len - tail_frames]
        tail_vals = seg_cents[seg_len - tail_frames :]
        
        tail_med = np.median(tail_vals)
        anchor_body_med = np.median(anchor_body_vals)
        anchor_body_std = np.std(anchor_body_vals)

        diff_tail = abs(tail_med - anchor_body_med)
        if 60.0 <= diff_tail <= 400.0 and anchor_body_std < 45.0 and (np.std(tail_vals) > 22.0 or tail_frames <= 4):
            cleaned_cents[seg_end - tail_frames : seg_end] = anchor_body_med

    return cleaned_cents


def process_gamaka_contour(
    cents_unfolded: np.ndarray,
    confidences: np.ndarray,
    hop_sec: float = 256.0 / 22050.0,
) -> np.ndarray:
    """
    Applies the full two-stage Gamaka refinement:
    Stage 1: Kampita oscillation demodulation to find central pitch axis.
    Stage 2: Head/tail inflection pruning to absorb nokku/orikkai into anchor notes.
    Returns cleaned, anchor-aligned cent contour.
    """
    demod = demodulate_kampita_oscillations(cents_unfolded, confidences, hop_sec=hop_sec)
    pruned = prune_gamaka_heads_and_tails(demod, confidences, hop_sec=hop_sec)
    return pruned
