---
title: Carnatic Raga AI
emoji: 🎵
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Carnatic Raga AI (Python Prototype)

An AI-powered Carnatic Music perception and synthesis prototype capable of listening to a user sing, tracking continuous pitch contours, estimating Adhara Shadjam (Tonic $S$), identifying ragas, generating acoustic Tanpura drones, and synthesizing authentic vocal melodies with microtonal gamakas.

---

## Architecture Overview

```
Microphone / Audio File (.wav/.mp3)
       │
       ▼
[YIN Sub-Sample Pitch Tracker] ──► Real-time fundamental frequency f0(t)
       │
       ▼
[Tonic (Adhara Shadjam) Estimator] ──► Auto-detects singer's pitch (e.g. D3 = 146.8 Hz)
       │
       ▼
[Normalized Cent & Octave Folding] ──► cents(t) = 1200 * log2(f0 / f_S)
       │
       ▼
[PCD & Dyad Analysis Engine] ──► Gaussian-smoothed 120-bin Pitch Class Distribution
       │
       ▼
[Gamaka & Swara Transcriber] ──► S, R1, R2, G2, G3, M1, M2, P, D1, D2, N2, N3
       │
       ▼
[Signature Prayoga Matcher] ──► Matches vishesha sancharas & penalizes Anya Swaras
       │
       ▼
[Raga Identification Engine] ──► Ranked raga candidates with confidence score
```

---

## Quickstart Guide

### 1. Identify Raga from an Audio File
Analyze any recorded vocal singing (.wav, .mp3, .flac):
```bash
python carnatic_cli.py identify benchmark_audio/mohanam_test.wav
```
*(Optionally specify your known shruti with `--tonic D3` or `--tonic 146.8`)*

### 2. Live Microphone Singing Listener
Sing directly into your computer's microphone:
```bash
python carnatic_cli.py listen --duration 8 --tonic D3
```
*The app counts down (3, 2, 1), records your voice, plots your swarasthana distribution, and prints the identified raga with matched prayogas.*

### 3. Acoustic Tanpura Drone
Generate or play a rich 4-string acoustic Tanpura drone ($Pa - Sa' - Sa' - Sa$):
```bash
python carnatic_cli.py tanpura --tonic D3 --duration 30 --output my_tanpura.wav
```

### 4. Vocal Singing Demonstration
Synthesize a vocal demonstration of a raga with authentic portamento (*jaru*) and oscillations (*kampita gamakas*):
```bash
python carnatic_cli.py sing Kalyani --tonic D3 --output kalyani_demo.wav
```

### 5. Run Complete Benchmark
Run the automated test suite across major Carnatic ragas:
```bash
python test_raga_recognition.py
```

### 6. List Supported Ragas
View scales, Arohana/Avarohana, Vadi/Samvadi, and descriptions for all supported ragas:
```bash
python carnatic_cli.py list-ragas
```

---

## Directory Structure
- `carnatic_ai/theory.py`: 12 Swarasthanas, 72 Melakarta framework, Janya definitions, and signature prayogas.
- `carnatic_ai/pitch.py`: YIN pitch tracking, Adhara Shadjam estimation, and cent normalization.
- `carnatic_ai/identifier.py`: Pitch Class Distribution (PCD), Anya Swara penalty, and phrase sequence matching.
- `carnatic_ai/tanpura.py`: Acoustic 4-string Tanpura synthesizer with jawari resonance.
- `carnatic_ai/synth.py`: Vocal singing synthesizer with continuous pitch splines and gamaka modeling.
- `carnatic_cli.py`: Interactive CLI for file analysis, live microphone input, Tanpura, and synthesis.
- `test_raga_recognition.py`: Automated 8-raga verification suite.
