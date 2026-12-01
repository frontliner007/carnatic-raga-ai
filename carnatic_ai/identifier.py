"""
Raga Identification Engine for Carnatic Music.
Combines:
1. Continuous Pitch Class Distribution (PCD) with Gaussian smoothing.
2. Earth Mover's / Cosine similarity against theoretical raga templates.
3. Anya Swara (extraneous note) energy penalty.
4. Continuous pitch-to-swara segmentation and transcription.
5. Signature Prayoga (characteristic phrase) sequence alignment.
"""

import os
import json
import numpy as np
from typing import Dict, List, Set, Tuple, Optional, Any
from dataclasses import dataclass

from .theory import RAGA_DATABASE, Raga, SWARASTHANA_CENTS, SEMITONE_TO_SWARA, SWARA_TO_SEMITONE
from .gamaka import process_gamaka_contour


@dataclass
class RagaPrediction:
    raga_name: str
    confidence: float             # 0.0 to 1.0
    pcd_similarity: float         # PCD template match score
    swara_consistency: float      # How well active notes match raga scale
    prayoga_bonus: float          # Match against characteristic phrases
    matched_prayogas: List[str]   # Specific signature phrases detected
    detected_swaras: List[str]    # Swaras observed in the performance
    description: str
    dyad_similarity: float = 0.0  # 144-D Pitch Class Dyad (note combo) similarity


class RagaIdentifier:
    def __init__(self, num_bins: int = 120, smoothing_sigma_cents: float = 34.0):
        """
        Initializes the Raga Identifier.
        num_bins: Number of bins across the 1200-cent octave (120 bins = 10 cents/bin).
        smoothing_sigma_cents: Gaussian kernel width for smoothing natural gamaka oscillations.
        """
        self.num_bins = num_bins
        self.bin_width = 1200.0 / num_bins
        self.bin_centers = np.linspace(self.bin_width / 2.0, 1200.0 - self.bin_width / 2.0, num_bins)
        self.sigma = smoothing_sigma_cents
        
        # Precompute theoretical PCD templates for each raga
        self.raga_templates = self._build_all_raga_templates()

        # Load empirical swarakalpana master phrases from shivkumar.org archive
        self.swarakalpana_phrases = {}
        self.swarakalpana_raw = {}
        sk_file = os.path.join(os.path.dirname(__file__), "empirical_swarakalpana.json")
        if os.path.isfile(sk_file):
            try:
                with open(sk_file, "r") as f:
                    self.swarakalpana_raw = json.load(f)
                for r_name, p_list in self.swarakalpana_raw.items():
                    valid_p = []
                    for phrase_str, cnt in p_list:
                        tokens = [s.strip() for s in phrase_str.split("-")]
                        if len(tokens) >= 3 and cnt >= 5:
                            valid_p.append(tokens)
                    self.swarakalpana_phrases[r_name] = valid_p[:10]
            except Exception:
                pass

        # Precompute 144-D Pitch Class Dyad (PCDD) Combo Vector templates
        self.raga_dyad_templates = self._build_all_raga_dyad_templates()
        self.raga_allowed_dyads = {
            name: self._build_raga_allowed_dyads(raga)
            for name, raga in RAGA_DATABASE.items()
        }

    def _build_raga_allowed_dyads(self, raga: Raga) -> set:
        """
        Builds the set of allowed direct note-to-note transitions (modulo 12)
        from the raga's arohana, avarohana, characteristic prayogas, and octave wrap.
        """
        allowed = set()
        for seq in [raga.arohana, raga.avarohana] + (raga.characteristic_prayogas or []):
            sts = [SWARA_TO_SEMITONE[s] % 12 for s in seq if s in SWARA_TO_SEMITONE]
            for i in range(len(sts) - 1):
                allowed.add((sts[i], sts[i + 1]))
        sorted_st = sorted(raga.swarasthanas)
        if len(sorted_st) >= 2:
            allowed.add((0, sorted_st[1]))
            allowed.add((sorted_st[1], 0))
            allowed.add((sorted_st[-1], 0))
            allowed.add((0, sorted_st[-1]))
        return allowed

    def compute_skipped_swara_penalty(
        self,
        transcribed_swaras: List[str],
        core_swaras: set,
        raga: Raga,
    ) -> float:
        """
        Penalizes ragas when the singer repeatedly skips an intermediate scale swara
        (e.g., repeatedly singing Ga -> Pa or Pa -> Ga skips Ma, ruling out Kalyani
        and Shankarabharanam in favor of Mohanam).
        """
        filtered = [
            sw for sw in transcribed_swaras
            if sw != "REST" and sw in SWARA_TO_SEMITONE and (not core_swaras or sw in core_swaras)
        ]
        dedup_sts = []
        for sw in filtered:
            st = SWARA_TO_SEMITONE[sw] % 12
            if not dedup_sts or dedup_sts[-1] != st:
                dedup_sts.append(st)

        if len(dedup_sts) < 3:
            return 0.0

        allowed = self.raga_allowed_dyads.get(raga.name, set())
        sorted_st = sorted(raga.swarasthanas)
        st_idx = {st: i for i, st in enumerate(sorted_st)}
        n = len(sorted_st)

        total_trans = 0
        skipped_trans = 0
        for i in range(len(dedup_sts) - 1):
            u, v = dedup_sts[i], dedup_sts[i + 1]
            if u == v:
                continue
            total_trans += 1
            if (u, v) in allowed:
                continue
            if u in st_idx and v in st_idx and n > 2:
                dist = abs(st_idx[u] - st_idx[v])
                circ_dist = min(dist, n - dist)
                if circ_dist > 1:
                    skipped_trans += 1

        if total_trans == 0:
            return 0.0
        skip_ratio = skipped_trans / total_trans
        # Forgive occasional expressive leaps (<= 12%); penalize systematic swara skipping
        return float(min(0.45, max(0.0, skip_ratio - 0.12) * 0.85))

    def _build_raga_template(self, raga: Raga) -> np.ndarray:
        """
        Synthesizes a realistic continuous Pitch Class Distribution (PCD) template
        for a raga based on its swarasthanas, vadi, samvadi, and gamaka spreads.
        """
        pcd = np.zeros(self.num_bins)

        for st in raga.swarasthanas:
            center_cent = SWARASTHANA_CENTS[st]
            swara_name = SEMITONE_TO_SWARA[st]

            # Determine prominence weight:
            # Shadjam (S) and Panchamam (P) have foundational anchor weight
            weight = 1.0
            if st == 0:  # S
                weight = 1.8
            elif st == 7:  # P
                weight = 1.5
            elif swara_name == raga.vadi:
                weight = 1.6
            elif swara_name == raga.samvadi:
                weight = 1.3

            # Gaussian spread around the swarasthana (simulating gamaka oscillations)
            # Kampita notes (e.g. G2, D1, N2 in Todi) have broader oscillations
            note_sigma = self.sigma
            if swara_name in ["R1", "G2", "D1", "N2"]:
                note_sigma = self.sigma * 1.35

            # Circular distance on the 1200-cent ring
            diff = np.abs(self.bin_centers - center_cent)
            circular_diff = np.minimum(diff, 1200.0 - diff)
            kernel = np.exp(-0.5 * (circular_diff / note_sigma) ** 2)
            pcd += weight * kernel

        # Normalize to probability distribution
        total = np.sum(pcd)
        if total > 0:
            pcd = pcd / total

        return pcd

    def _build_all_raga_templates(self) -> Dict[str, np.ndarray]:
        """
        Precomputes templates for all ragas in the database.
        Blends theoretical PCD models with empirical models learned from YouTube masters.
        """
        templates = {}
        for name, raga in RAGA_DATABASE.items():
            templates[name] = self._build_raga_template(raga)

        # Blend empirical PCDs learned from YouTube masters and shivkumar.org archive
        emp_files = [
            os.path.join(os.path.dirname(__file__), "empirical_pcds.json"),
            os.path.join(os.path.dirname(__file__), "empirical_shivkumar_pcds.json"),
        ]
        emp_accum = {name: [] for name in templates}
        for ef in emp_files:
            if os.path.isfile(ef):
                try:
                    with open(ef, "r") as f:
                        data = json.load(f)
                    for name, arr in data.items():
                        if name in templates and len(arr) == self.num_bins:
                            emp_accum[name].append(np.array(arr))
                except Exception:
                    pass

        for name, arr_list in emp_accum.items():
            if arr_list:
                mean_emp = np.mean(arr_list, axis=0)
                mean_emp = mean_emp / np.sum(mean_emp)
                # 50% theoretical foundation + 50% empirical master vocal distribution
                blended = 0.50 * templates[name] + 0.50 * mean_emp
                templates[name] = blended / np.sum(blended)

        return templates

    def _build_raga_dyad_template(self, raga: Raga) -> np.ndarray:
        """
        Builds a 144-dimensional Pitch Class Dyad (PCDD) transition template (12x12).
        Captures directional note-to-note transitions from:
        1. Arohana (ascending sequence)
        2. Avarohana (descending sequence)
        3. Characteristic Prayogas (signature vishesha phrases)
        4. Empirical swarakalpana bigrams from master recordings
        5. Natural note-sustaining dwells (self-transitions)
        """
        mat = np.zeros((12, 12), dtype=np.float64)
        st_set = raga.swarasthanas

        # 1. Arohana sequential transitions
        aro_sts = [SWARA_TO_SEMITONE[s] % 12 for s in raga.arohana if s in SWARA_TO_SEMITONE]
        for i in range(len(aro_sts) - 1):
            mat[aro_sts[i], aro_sts[i + 1]] += 4.0

        # 2. Avarohana sequential transitions
        ava_sts = [SWARA_TO_SEMITONE[s] % 12 for s in raga.avarohana if s in SWARA_TO_SEMITONE]
        for i in range(len(ava_sts) - 1):
            mat[ava_sts[i], ava_sts[i + 1]] += 4.0

        # 3. Characteristic Prayoga transitions
        for prayoga in raga.characteristic_prayogas:
            pr_sts = [SWARA_TO_SEMITONE[s] % 12 for s in prayoga if s in SWARA_TO_SEMITONE]
            for i in range(len(pr_sts) - 1):
                mat[pr_sts[i], pr_sts[i + 1]] += 3.0

        # 4. Master swarakalpana n-grams (filtered to verified raga swaras)
        if hasattr(self, "swarakalpana_raw") and raga.name in self.swarakalpana_raw:
            for phrase_str, cnt in self.swarakalpana_raw[raga.name]:
                tokens = [s.strip() for s in phrase_str.split("-")]
                if all(t in SWARA_TO_SEMITONE and (SWARA_TO_SEMITONE[t] % 12 in st_set) for t in tokens):
                    t_sts = [SWARA_TO_SEMITONE[t] % 12 for t in tokens]
                    for i in range(len(t_sts) - 1):
                        mat[t_sts[i], t_sts[i + 1]] += min(cnt, 15) * 0.35

        # 5. Natural sustained dwells (self-transitions) on core swaras
        for st in st_set:
            mat[st, st] += 2.0

        # 6. Scale-internal transitions baseline (small non-zero weight for valid leaps)
        for u in st_set:
            for v in st_set:
                mat[u, v] += 0.2

        vec = mat.flatten()
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def _build_all_raga_dyad_templates(self) -> Dict[str, np.ndarray]:
        """Precomputes 144-D dyad templates for all ragas in the database."""
        dyad_templates = {}
        for name, raga in RAGA_DATABASE.items():
            dyad_templates[name] = self._build_raga_dyad_template(raga)
        return dyad_templates

    def compute_observed_dyad_vector(
        self,
        transcribed_swaras: List[str],
        core_swaras: Optional[Set[str]] = None,
    ) -> np.ndarray:
        """
        Computes the observed 144-dimensional Pitch Class Dyad (PCDD) vector (12x12).
        Extracts note combo transitions from the singing sequence.
        Filters through core swaras to eliminate transient gamaka onsets, release flicks,
        and voice cracks before counting transitions.
        """
        mat = np.zeros((12, 12), dtype=np.float64)
        if not transcribed_swaras:
            return mat.flatten()

        # Filter out RESTs and non-core transient slips if core_swaras is provided
        filtered = []
        for sw in transcribed_swaras:
            if sw == "REST" or sw not in SWARA_TO_SEMITONE:
                continue
            if core_swaras and sw not in core_swaras:
                continue
            filtered.append(sw)

        # Deduplicate consecutive identical swaras to capture directed note-to-note leaps
        dedup_seq = []
        for sw in filtered:
            if not dedup_seq or dedup_seq[-1] != sw:
                dedup_seq.append(sw)

        if len(dedup_seq) >= 2:
            sts = [SWARA_TO_SEMITONE[s] % 12 for s in dedup_seq]
            for i in range(len(sts) - 1):
                mat[sts[i], sts[i + 1]] += 2.0

        # Account for sustained dwells on each note
        for sw in filtered:
            st = SWARA_TO_SEMITONE[sw] % 12
            mat[st, st] += 0.8

        vec = mat.flatten()
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def compute_observed_pcd(
        self,
        cents_folded: np.ndarray,
        confidences: np.ndarray,
        min_confidence: float = 0.5,
    ) -> np.ndarray:
        """
        Computes the observed 120-bin Pitch Class Distribution from vocal pitch tracking.
        Applies confidence weighting and circular Gaussian smoothing.
        """
        valid_mask = (~np.isnan(cents_folded)) & (confidences >= min_confidence)
        valid_cents = cents_folded[valid_mask]
        valid_weights = confidences[valid_mask]

        if len(valid_cents) == 0:
            return np.ones(self.num_bins) / self.num_bins

        # Weighted histogram
        raw_hist, _ = np.histogram(
            valid_cents,
            bins=self.num_bins,
            range=(0.0, 1200.0),
            weights=valid_weights,
        )

        # Apply circular Gaussian kernel smoothing
        # Create kernel
        k_radius = int(np.ceil(3 * self.sigma / self.bin_width))
        k_indices = np.arange(-k_radius, k_radius + 1)
        kernel = np.exp(-0.5 * ((k_indices * self.bin_width) / self.sigma) ** 2)
        kernel /= np.sum(kernel)

        # Circular convolution
        padded_hist = np.pad(raw_hist, k_radius, mode='wrap')
        smoothed_hist = np.convolve(padded_hist, kernel, mode='valid')

        total = np.sum(smoothed_hist)
        if total > 0:
            smoothed_hist /= total

        return smoothed_hist

    def transcribe_swaras(
        self,
        cents_folded: np.ndarray,
        confidences: np.ndarray,
        min_confidence: float = 0.45,
        min_note_duration_frames: int = 9,
    ) -> List[str]:
        """
        Segments the continuous pitch contour into a sequence of identified swara tokens.
        Filters out rapid transient pitch glides below min_note_duration_frames (~104ms).
        """
        raw_swaras: List[str] = []
        
        # Map each frame to the nearest swarasthana
        for cent, conf in zip(cents_folded, confidences):
            if np.isnan(cent) or conf < min_confidence:
                raw_swaras.append("REST")
            else:
                # Find nearest semitone (0..11)
                nearest_semitone = int(np.round(cent / 100.0)) % 12
                raw_swaras.append(SEMITONE_TO_SWARA[nearest_semitone])

        # Run-length compression into discrete note events
        compressed_sequence: List[str] = []
        if not raw_swaras:
            return compressed_sequence

        current_swara = raw_swaras[0]
        count = 1

        for sw in raw_swaras[1:]:
            if sw == current_swara:
                count += 1
            else:
                if current_swara != "REST" and count >= min_note_duration_frames:
                    compressed_sequence.append(current_swara)
                current_swara = sw
                count = 1

        if current_swara != "REST" and count >= min_note_duration_frames:
            compressed_sequence.append(current_swara)

        return compressed_sequence

    def match_prayogas(self, transcribed_swaras: List[str], raga: Raga) -> Tuple[float, List[str]]:
        """
        Searches the transcribed swara sequence for signature phrases (vishesha prayogas)
        as well as canonical Arohana / Avarohana contours of the raga.
        Returns a prayoga bonus score and list of matched phrases.
        """
        if not transcribed_swaras:
            return 0.0, []

        matched: List[str] = []
        bonus = 0.0
        # Deduplicate consecutive identical swaras so repeated holds don't break phrase matching
        dedup_sw = []
        for s in transcribed_swaras:
            s_clean = s.replace("'", "")
            if not dedup_sw or dedup_sw[-1] != s_clean:
                dedup_sw.append(s_clean)
        seq_norm = " ".join(dedup_sw)

        # Pool characteristic prayogas + arohana + avarohana + master swarakalpana phrases
        all_phrases = list(raga.characteristic_prayogas) if raga.characteristic_prayogas else []
        if raga.arohana:
            all_phrases.append(raga.arohana)
        if raga.avarohana:
            all_phrases.append(raga.avarohana)
        if hasattr(self, "swarakalpana_phrases") and raga.name in self.swarakalpana_phrases:
            all_phrases.extend(self.swarakalpana_phrases[raga.name])

        for prayoga in all_phrases:
            norm_tokens = [p.replace("'", "") for p in prayoga]
            # Require at least 3 distinct swaras (blocks trivial S-S-S or S-N2-S repeats)
            if len(set(norm_tokens)) < 3:
                continue
            prayoga_norm = " ".join(norm_tokens)

            if prayoga_norm in seq_norm:
                phrase_label = " - ".join(prayoga)
                if phrase_label not in matched:
                    matched.append(phrase_label)
                    # Longer matching phrases confer higher reward
                    bonus += 0.08 * len(prayoga)

        bonus = min(0.35, bonus)
        return bonus, matched

    def identify_raga(
        self,
        cents_folded: np.ndarray,
        confidences: np.ndarray,
        top_k: int = 5,
        cents_unfolded: Optional[np.ndarray] = None,
    ) -> List[RagaPrediction]:
        """
        Identifies the raga from continuous pitch track data.
        Returns top_k predictions ranked by unified confidence score.
        Differentiates Audava (5-note), Shadava (6-note), and Sampoorna (7-note)
        ragas accurately by tracking sustained note durations versus passing glides.
        Handles imperfect singing, false notes, and gamaka heads/tails with fault-tolerant Bayesian priors.
        """
        # Guard: Check if enough voiced singing frames are present
        valid_frames = np.sum((~np.isnan(cents_folded)) & (confidences >= 0.45))
        if valid_frames < 15:
            # Pure silence or unvoiced noise
            return []

        # If unfolded cent contour is provided, apply gamaka head/tail pruning & kampita demodulation
        clean_unfolded = None
        if cents_unfolded is not None:
            clean_unfolded = process_gamaka_contour(cents_unfolded, confidences)
            cents_folded = np.copy(clean_unfolded)
            valid_c = ~np.isnan(cents_folded)
            cents_folded[valid_c] = cents_folded[valid_c] % 1200.0

        observed_pcd = self.compute_observed_pcd(cents_folded, confidences)
        transcribed_swaras = self.transcribe_swaras(cents_folded, confidences, min_note_duration_frames=6)
        
        # Compute frame-to-frame pitch velocity (cents/frame) to separate
        # fast monotonic glides (> 12 c/frame) from brief "touch-and-go" target notes (<= 12 c/frame).
        n_frames = len(cents_folded)
        pitch_vel = np.full(n_frames, 999.0, dtype=np.float64)
        if n_frames >= 3:
            c_ref = clean_unfolded if clean_unfolded is not None else cents_folded
            for idx in range(1, n_frames - 1):
                c0, c1, c2 = c_ref[idx - 1], c_ref[idx], c_ref[idx + 1]
                if not (np.isnan(c0) or np.isnan(c1) or np.isnan(c2)):
                    d1 = abs(c1 - c0)
                    d2 = abs(c2 - c1)
                    if clean_unfolded is None:
                        d1 = min(d1, 1200.0 - d1)
                        d2 = min(d2, 1200.0 - d2)
                    pitch_vel[idx] = 0.5 * (d1 + d2)

        # 1. Measure sustained + low-velocity touch-and-go durations and recurrence count per semitone
        hop_sec = 256.0 / 22050.0  # ~11.6 ms per frame
        min_run = 8                # ~93 ms minimum sustained note run
        min_touch_run = 4          # ~46 ms minimum brief touch-and-go note (if low velocity)
        
        sustained_durations = {st: 0.0 for st in range(12)}
        segments_per_swara = {st: 0 for st in range(12)}

        for st in range(12):
            target_c = SWARASTHANA_CENTS[st]
            diff = np.abs(cents_folded - target_c)
            circ_diff = np.minimum(diff, 1200.0 - diff)
            in_note = (circ_diff <= 45.0) & (confidences >= 0.45)
            
            run_start = None
            total_sust = 0.0
            seg_count = 0
            for idx, v in enumerate(in_note):
                if v and run_start is None:
                    run_start = idx
                elif not v and run_start is not None:
                    run_len = idx - run_start
                    if run_len >= min_run:
                        total_sust += run_len * hop_sec
                        seg_count += 1
                    elif run_len >= min_touch_run:
                        if float(np.median(pitch_vel[run_start:idx])) <= 12.0:
                            total_sust += 0.75 * run_len * hop_sec
                            seg_count += 1
                    run_start = None
            if run_start is not None:
                run_len = n_frames - run_start
                if run_len >= min_run:
                    total_sust += run_len * hop_sec
                    seg_count += 1
                elif run_len >= min_touch_run:
                    if float(np.median(pitch_vel[run_start:n_frames])) <= 12.0:
                        total_sust += 0.75 * run_len * hop_sec
                        seg_count += 1
            sustained_durations[st] = total_sust
            segments_per_swara[st] = seg_count
            
        total_sust_all = sum(sustained_durations.values())
        
        # 2. Determine robust core active swaras (False-note & gamaka-head/tail resilient)
        active_semitones = set()
        if total_sust_all >= 0.3:
            for st in range(12):
                dur = sustained_durations[st]
                pct = (dur / total_sust_all) if total_sust_all > 0 else 0
                count = segments_per_swara[st]
                # A swara is an established scale note if:
                # 1. Total duration >= 0.20s and >= 2.0% of total singing, OR
                # 2. Total duration >= 0.14s, repeated across >= 2 segments, and >= 1.5%
                # (Preserves clean individual notes in longer takes while filtering <140ms slips.)
                if (dur >= 0.20 and pct >= 0.02) or (dur >= 0.14 and count >= 2 and pct >= 0.015):
                    active_semitones.add(st)
            
            # If fewer than 3 swaras were found (e.g. very sparse or fast singing), relax threshold
            if len(active_semitones) < 3:
                for st in range(12):
                    dur = sustained_durations[st]
                    pct = (dur / total_sust_all) if total_sust_all > 0 else 0
                    if dur >= 0.15 and pct >= 0.05:
                        active_semitones.add(st)
        else:
            # Fallback for very brief singing: use PCD energy peaks
            for st, cent_val in SWARASTHANA_CENTS.items():
                bin_idx = int(round(cent_val / self.bin_width)) % self.num_bins
                indices = [(bin_idx + offset) % self.num_bins for offset in range(-2, 3)]
                energy = np.sum(observed_pcd[indices])
                if energy > 0.055:
                    active_semitones.add(st)

        # Prune gamaka bleed when both variants of a swara slot appear (keep dominant variant)
        for low_st, high_st in [(1, 2), (3, 4), (5, 6), (8, 9), (10, 11)]:
            if low_st in active_semitones and high_st in active_semitones:
                d_low = sustained_durations[low_st]
                d_high = sustained_durations[high_st]
                if d_high >= 1.25 * max(d_low, 1e-6):
                    active_semitones.discard(low_st)
                elif d_low >= 1.25 * max(d_high, 1e-6):
                    active_semitones.discard(high_st)

        core_swara_names = {SEMITONE_TO_SWARA[st] for st in active_semitones}
        detected_swaras_list = [SEMITONE_TO_SWARA[st] for st in sorted(active_semitones)]

        # 3. Compute observed 144-D Pitch Class Dyad (note combo) vector
        observed_dyad = self.compute_observed_dyad_vector(transcribed_swaras, core_swara_names)
        has_dyad_data = bool(np.linalg.norm(observed_dyad) > 0)

        # Check whether at least one raga in the database contains all verified probable swaras
        any_exact_subset = any(
            active_semitones.issubset(r.swarasthanas) for r in RAGA_DATABASE.values()
        )

        # Generalized Carnatic Swara-Slot Energies (R1/R2, G2/G3, M1/M2, D1/D2, N2/N3)
        # Used to resolve single-swara Melakarta/Janya twin pairs across all 5 variable slots.
        slot_pairs = [
            (1, 2, 1.8),    # R1 (100c) vs R2 (200c)
            (3, 4, 1.8),    # G2 (300c) vs G3 (400c)
            (5, 6, 0.45),   # M1 (500c) vs M2 (600c): M2 gamaka often sweeps from M1
            (8, 9, 1.8),    # D1 (800c) vs D2 (900c)
            (10, 11, 1.8),  # N2 (1000c) vs N3 (1100c)
        ]
        slot_energies = {
            st: float(np.sum(observed_pcd[(st * 10 - 3) % 120 : (st * 10 + 3) % 120]))
            if st * 10 >= 3 else float(np.sum(observed_pcd[0:3]))
            for st in range(1, 12)
        }

        # Jeeva / Nyasa Swara (resting & most-sustained notes) alignment
        sorted_by_dur = sorted(sustained_durations.items(), key=lambda x: x[1], reverse=True)
        top_nyasa_sts = {st for st, d in sorted_by_dur[:3] if d >= 0.25}

        scored_predictions: List[Tuple[float, RagaPrediction]] = []

        for name, raga in RAGA_DATABASE.items():
            template_pcd = self.raga_templates[name]

            # 1. Cosine & Bhattacharyya Similarity on PCD (Empirically Blended)
            bc_sim = np.sum(np.sqrt(observed_pcd * template_pcd))
            dot_prod = np.sum(observed_pcd * template_pcd)
            norm_obs = np.sqrt(np.sum(observed_pcd ** 2))
            norm_tmpl = np.sqrt(np.sum(template_pcd ** 2))
            cos_sim = dot_prod / (norm_obs * norm_tmpl + 1e-9)
            
            pcd_score = 0.6 * bc_sim + 0.4 * cos_sim

            # 2. Dyad Similarity (144-D Note Combo Transition Match)
            if has_dyad_data:
                dyad_tmpl = self.raga_dyad_templates.get(name)
                if dyad_tmpl is not None:
                    dyad_score = float(np.dot(observed_dyad, dyad_tmpl))
                else:
                    dyad_score = 0.5
            else:
                dyad_score = 0.5

            raga_st = set(raga.swarasthanas)

            # 3. Scale Coverage (Recall): How many of the raga's required notes were sung
            matched_req = len(active_semitones.intersection(raga_st))
            coverage = matched_req / len(raga_st) if raga_st else 0.0

            # 4. Missing Swara Penalty:
            # Critical for Audava vs Sampoorna disambiguation!
            # If a Sampoorna raga (e.g. Shankarabharanam) is missing 2 notes, it receives a missing penalty.
            missing_notes = raga_st - active_semitones
            missing_ratio = len(missing_notes) / len(raga_st) if raga_st else 0.0

            # 5. Anya Swara (Alien Note) Penalty:
            # Only penalizes notes actually sung with established sustained presence outside this raga.
            # Isolated brief slips and gamaka onsets/tails (< 7%) are forgiven!
            alien_notes = active_semitones - raga_st
            alien_penalty = 0.0
            if total_sust_all > 0:
                for a_st in alien_notes:
                    alien_penalty += (sustained_durations[a_st] / total_sust_all) * 2.5
            else:
                for st in range(12):
                    if st not in raga_st:
                        cent_val = SWARASTHANA_CENTS[st]
                        bin_idx = int(round(cent_val / self.bin_width)) % self.num_bins
                        indices = [(bin_idx + offset) % self.num_bins for offset in range(-2, 3)]
                        alien_penalty += np.sum(observed_pcd[indices]) * 1.5
            alien_penalty = min(0.6, alien_penalty)

            # 6. Signature Prayoga Matching (Core-Validated)
            # A prayoga is ONLY credited if all its notes were verified core swaras in the singing!
            raw_bonus, matched_phrases = self.match_prayogas(transcribed_swaras, raga)
            valid_matched = []
            prayoga_bonus = 0.0
            for phrase in matched_phrases:
                phrase_swaras = [s.strip().replace("'", "") for s in phrase.split("-")]
                if all(sw in core_swara_names for sw in phrase_swaras):
                    valid_matched.append(phrase)
                    prayoga_bonus += 0.08 * len(phrase_swaras)
            prayoga_bonus = min(0.35, prayoga_bonus)

            # 7. Skipped-Swara Movement Penalty:
            # Rules out ragas with intermediate notes (e.g., Ma in Kalyani/Shankarabharanam)
            # when the singer repeatedly skips them (e.g., Ga <-> Pa).
            skip_penalty = self.compute_skipped_swara_penalty(transcribed_swaras, core_swara_names, raga)

            # 8. Generalized Swara-Slot Contrast (resolves 1-swara twins across Ri, Ga, Ma, Dha, Ni)
            slot_adj = 0.0
            for low_st, high_st, high_ratio in slot_pairs:
                e_low = slot_energies[low_st]
                e_high = slot_energies[high_st]
                if e_high > 0.022 and e_high >= high_ratio * e_low and e_high > 0.35 * max(e_low, 1e-6):
                    if high_st in raga_st and low_st not in raga_st:
                        slot_adj += 0.045
                    elif low_st in raga_st and high_st not in raga_st:
                        slot_adj -= 0.045
                elif e_low > 0.032 and e_low > 2.4 * e_high:
                    if low_st in raga_st and high_st not in raga_st:
                        slot_adj += 0.045
                    elif high_st in raga_st and low_st not in raga_st:
                        slot_adj -= 0.055

            # 9. Jeeva / Nyasa Swara Alignment (Vadi, Samvadi, S, P resting notes)
            raga_nyasa = {0, 7}.intersection(raga_st)
            if raga.vadi in SWARA_TO_SEMITONE:
                raga_nyasa.add(SWARA_TO_SEMITONE[raga.vadi] % 12)
            if raga.samvadi in SWARA_TO_SEMITONE:
                raga_nyasa.add(SWARA_TO_SEMITONE[raga.samvadi] % 12)
            nyasa_bonus = 0.02 * len(top_nyasa_sts.intersection(raga_nyasa))

            melakarta_bonus = 0.04 if (raga.is_melakarta and active_semitones == raga.swarasthanas) else 0.0

            # Unified Confidence Calculation with 144-D Note Combo Vectors
            total_score = (
                0.25 * pcd_score +
                0.30 * dyad_score +
                0.25 * coverage -
                0.25 * missing_ratio -
                alien_penalty -
                skip_penalty +
                prayoga_bonus +
                slot_adj +
                nyasa_bonus +
                melakarta_bonus
            )
            confidence = float(np.clip(total_score, 0.0, 1.0))

            # Strict Raga Elimination Rule:
            # Once false notes are filtered out, if even ONE verified probable swara
            # is not in this raga (e.g. Ma is sung -> rule out Mohanam), eliminate it.
            if len(alien_notes) > 0:
                if any_exact_subset:
                    confidence = 0.0
                else:
                    confidence = float(np.clip(confidence - 0.40 * len(alien_notes), 0.0, 1.0))

            raw_rank_score = total_score - (0.40 * len(alien_notes) if len(alien_notes) > 0 else 0.0)
            scored_predictions.append((
                raw_rank_score,
                RagaPrediction(
                    raga_name=name,
                    confidence=confidence,
                    pcd_similarity=float(pcd_score),
                    swara_consistency=float(coverage),
                    prayoga_bonus=float(prayoga_bonus),
                    matched_prayogas=valid_matched,
                    detected_swaras=detected_swaras_list,
                    description=raga.description,
                    dyad_similarity=float(dyad_score),
                ),
            ))

        # Sort by confidence descending, breaking ties (e.g. at 0.0%) by unclipped score
        scored_predictions.sort(key=lambda item: (item[1].confidence, item[0]), reverse=True)

        return [item[1] for item in scored_predictions[:top_k]]
