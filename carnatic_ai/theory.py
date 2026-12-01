"""
Carnatic Music Theory Definitions & Foundations.
Encapsulates Swarasthanas, 72 Melakarta framework, Janya ragas,
characteristic prayogas, and pitch cent mappings.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Set, Tuple, Optional


# 12 Semitones (Swarasthanas) mapped to Cents from Adhara Shadjam (S = 0 cents)
SWARASTHANA_CENTS: Dict[int, int] = {
    0: 0,      # S (Shadjam)
    1: 100,    # R1 (Shuddha Rishabham)
    2: 200,    # R2 (Chatushruti Rishabham) / G1 (Shuddha Gandharam)
    3: 300,    # R3 (Shatshruti Rishabham) / G2 (Sadharana Gandharam)
    4: 400,    # G3 (Antara Gandharam)
    5: 500,    # M1 (Shuddha Madhyamam)
    6: 600,    # M2 (Prati Madhyamam)
    7: 700,    # P (Panchamam)
    8: 800,    # D1 (Shuddha Dhaivatam)
    9: 900,    # D2 (Chatushruti Dhaivatam) / N1 (Shuddha Nishadam)
    10: 1000,  # D3 (Shatshruti Dhaivatam) / N2 (Kaisiki Nishadam)
    11: 1100,  # N3 (Kakali Nishadam)
}

# Standard Swara Names for the 12 Semitones
SEMITONE_TO_SWARA: Dict[int, str] = {
    0: "S",
    1: "R1",
    2: "R2",
    3: "G2",
    4: "G3",
    5: "M1",
    6: "M2",
    7: "P",
    8: "D1",
    9: "D2",
    10: "N2",
    11: "N3",
}

SWARA_TO_SEMITONE: Dict[str, int] = {
    "S": 0,
    "R1": 1,
    "R2": 2, "G1": 2,
    "R3": 3, "G2": 3,
    "G3": 4,
    "M1": 5,
    "M2": 6,
    "P": 7,
    "D1": 8,
    "D2": 9, "N1": 9,
    "D3": 10, "N2": 10,
    "N3": 11,
    "S'": 12,
}


@dataclass
class Raga:
    name: str
    melakarta_no: Optional[int]
    is_melakarta: bool
    arohana: List[str]
    avarohana: List[str]
    swarasthanas: Set[int]  # Set of semitones (0..11)
    vadi: str
    samvadi: str
    characteristic_prayogas: List[List[str]] = field(default_factory=list)
    description: str = ""

    @property
    def swara_names(self) -> List[str]:
        return [SEMITONE_TO_SWARA[st] for st in sorted(self.swarasthanas)]


# Database of Major Carnatic Ragas (Melakarta + Famous Janyas)
RAGA_DATABASE: Dict[str, Raga] = {
    "Mayamalavagowla": Raga(
        name="Mayamalavagowla",
        melakarta_no=15,
        is_melakarta=True,
        arohana=["S", "R1", "G3", "M1", "P", "D1", "N3", "S'"],
        avarohana=["S'", "N3", "D1", "P", "M1", "G3", "R1", "S"],
        swarasthanas={0, 1, 4, 5, 7, 8, 11},
        vadi="G3",
        samvadi="D1",
        characteristic_prayogas=[
            ["S", "R1", "G3", "M1"],
            ["P", "D1", "N3", "S'"],
            ["S'", "N3", "D1", "P"],
            ["M1", "G3", "R1", "S"],
            ["G3", "M1", "P", "M1", "G3", "R1", "S"],
        ],
        description="15th Melakarta, quintessential pedagogical raga with symmetrical tetrachords."
    ),
    "Kalyani": Raga(
        name="Kalyani",
        melakarta_no=65,
        is_melakarta=True,
        arohana=["S", "R2", "G3", "M2", "P", "D2", "N3", "S'"],
        avarohana=["S'", "N3", "D2", "P", "M2", "G3", "R2", "S"],
        swarasthanas={0, 2, 4, 6, 7, 9, 11},
        vadi="G3",
        samvadi="N3",
        characteristic_prayogas=[
            ["G3", "M2", "D2", "N3", "S'"],
            ["N3", "D2", "P", "M2", "G3"],
            ["R2", "G3", "M2", "P"],
            ["M2", "P", "D2", "N3", "S'"],
            ["D2", "N3", "D2", "P", "M2"],
            ["S'", "N3", "D2", "P", "M2", "G3", "R2", "S"],
        ],
        description="65th Melakarta (Mechakalyani), Prati Madhyamam queen of Carnatic music."
    ),
    "Shankarabharanam": Raga(
        name="Shankarabharanam",
        melakarta_no=29,
        is_melakarta=True,
        arohana=["S", "R2", "G3", "M1", "P", "D2", "N3", "S'"],
        avarohana=["S'", "N3", "D2", "P", "M1", "G3", "R2", "S"],
        swarasthanas={0, 2, 4, 5, 7, 9, 11},
        vadi="G3",
        samvadi="D2",
        characteristic_prayogas=[
            ["S", "R2", "G3", "M1", "P"],
            ["P", "D2", "N3", "S'"],
            ["S'", "N3", "D2", "P"],
            ["M1", "P", "D2", "P", "M1", "G3", "R2", "S"],
            ["G3", "M1", "P", "D2", "N3"],
        ],
        description="29th Melakarta (Dheerasankarabharanam), Major diatonic scale with majestic gamakas."
    ),
    "Kharaharapriya": Raga(
        name="Kharaharapriya",
        melakarta_no=22,
        is_melakarta=True,
        arohana=["S", "R2", "G2", "M1", "P", "D2", "N2", "S'"],
        avarohana=["S'", "N2", "D2", "P", "M1", "G2", "R2", "S"],
        swarasthanas={0, 2, 3, 5, 7, 9, 10},
        vadi="R2",
        samvadi="D2",
        characteristic_prayogas=[
            ["R2", "G2", "M1", "P", "D2", "N2"],
            ["S'", "N2", "D2", "P", "M1", "G2", "R2"],
            ["P", "D2", "N2", "D2", "P"],
            ["R2", "G2", "R2", "S"],
        ],
        description="22nd Melakarta, rich in pathos, mother of countless versatile janya ragas."
    ),
    "Todi": Raga(
        name="Todi",
        melakarta_no=8,
        is_melakarta=True,
        arohana=["S", "R1", "G2", "M1", "P", "D1", "N2", "S'"],
        avarohana=["S'", "N2", "D1", "P", "M1", "G2", "R1", "S"],
        swarasthanas={0, 1, 3, 5, 7, 8, 10},
        vadi="G2",
        samvadi="D1",
        characteristic_prayogas=[
            ["R1", "G2", "R1", "S"],
            ["M1", "D1", "N2", "D1", "P"],
            ["G2", "M1", "D1", "N2", "S'"],
            ["S'", "N2", "D1", "P", "M1", "G2", "R1", "S"],
        ],
        description="8th Melakarta (Hanumatodi), renowned for profound oscillations on R1 and G2."
    ),
    "Harikambhoji": Raga(
        name="Harikambhoji",
        melakarta_no=28,
        is_melakarta=True,
        arohana=["S", "R2", "G3", "M1", "P", "D2", "N2", "S'"],
        avarohana=["S'", "N2", "D2", "P", "M1", "G3", "R2", "S"],
        swarasthanas={0, 2, 4, 5, 7, 9, 10},
        vadi="G3",
        samvadi="D2",
        characteristic_prayogas=[
            ["S", "R2", "G3", "M1", "P"],
            ["D2", "N2", "S'", "N2", "D2", "P"],
            ["M1", "G3", "R2", "S"],
        ],
        description="28th Melakarta, parent of Mohanam, Kambhoji, and Sahana."
    ),
    "Charukesi": Raga(
        name="Charukesi",
        melakarta_no=26,
        is_melakarta=True,
        arohana=["S", "R2", "G3", "M1", "P", "D1", "N2", "S'"],
        avarohana=["S'", "N2", "D1", "P", "M1", "G3", "R2", "S"],
        swarasthanas={0, 2, 4, 5, 7, 8, 10},
        vadi="P",
        samvadi="S",
        characteristic_prayogas=[
            ["P", "D1", "N2", "S'"],
            ["S'", "N2", "D1", "P"],
            ["G3", "M1", "P", "D1", "N2", "D1", "P"],
            ["M1", "G3", "R2", "S"],
        ],
        description="26th Melakarta, blends the joyous lower tetrachord with melancholic upper tetrachord."
    ),
    "Shanmukhapriya": Raga(
        name="Shanmukhapriya",
        melakarta_no=56,
        is_melakarta=True,
        arohana=["S", "R2", "G2", "M2", "P", "D1", "N2", "S'"],
        avarohana=["S'", "N2", "D1", "P", "M2", "G2", "R2", "S"],
        swarasthanas={0, 2, 3, 6, 7, 8, 10},
        vadi="P",
        samvadi="R2",
        characteristic_prayogas=[
            ["R2", "G2", "M2", "P"],
            ["P", "D1", "N2", "S'"],
            ["S'", "N2", "D1", "P", "M2", "G2", "R2"],
        ],
        description="56th Melakarta, vibrant Prati Madhyamam raga invoking devotion and valor."
    ),
    "Mohanam": Raga(
        name="Mohanam",
        melakarta_no=28,
        is_melakarta=False,
        arohana=["S", "R2", "G3", "P", "D2", "S'"],
        avarohana=["S'", "D2", "P", "G3", "R2", "S"],
        swarasthanas={0, 2, 4, 7, 9},
        vadi="G3",
        samvadi="D2",
        characteristic_prayogas=[
            ["G3", "P", "D2", "P"],
            ["P", "D2", "S'", "D2", "P"],
            ["G3", "R2", "S", "D2", "S"],
            ["S", "R2", "G3", "R2", "G3", "P"],
            ["D2", "P", "G3", "R2", "S"],
        ],
        description="Audava-Audava pentatonic raga, universal beauty and peaceful resonance."
    ),
    "Hamsadhwani": Raga(
        name="Hamsadhwani",
        melakarta_no=29,
        is_melakarta=False,
        arohana=["S", "R2", "G3", "P", "N3", "S'"],
        avarohana=["S'", "N3", "P", "G3", "R2", "S"],
        swarasthanas={0, 2, 4, 7, 11},
        vadi="G3",
        samvadi="P",
        characteristic_prayogas=[
            ["S", "R2", "G3", "P"],
            ["P", "N3", "S'"],
            ["S'", "N3", "P", "G3", "R2"],
            ["G3", "P", "N3", "P", "G3", "R2", "S"],
        ],
        description="Auspicious invocatory pentatonic raga created by Ramaswami Dikshitar."
    ),
    "Hindolam": Raga(
        name="Hindolam",
        melakarta_no=20,
        is_melakarta=False,
        arohana=["S", "G2", "M1", "D1", "N2", "S'"],
        avarohana=["S'", "N2", "D1", "M1", "G2", "S"],
        swarasthanas={0, 3, 5, 8, 10},
        vadi="M1",
        samvadi="S",
        characteristic_prayogas=[
            ["S", "G2", "M1", "D1", "N2"],
            ["M1", "D1", "N2", "S'"],
            ["S'", "N2", "D1", "M1", "G2", "S"],
            ["G2", "M1", "D1", "M1", "G2", "S"],
        ],
        description="Audava-Audava pentatonic raga, deeply soulful and devotional."
    ),
    "Suddha Dhanyasi": Raga(
        name="Suddha Dhanyasi",
        melakarta_no=22,
        is_melakarta=False,
        arohana=["S", "G2", "M1", "P", "N2", "S'"],
        avarohana=["S'", "N2", "P", "M1", "G2", "S"],
        swarasthanas={0, 3, 5, 7, 10},
        vadi="P",
        samvadi="S",
        characteristic_prayogas=[
            ["S", "G2", "M1", "P"],
            ["P", "N2", "S'"],
            ["S'", "N2", "P", "M1", "G2", "S"],
            ["G2", "M1", "P", "N2", "P", "M1", "G2"],
        ],
        description="Pentatonic raga possessing immense sweetness and meditative serenity."
    ),
    "Abhogi": Raga(
        name="Abhogi",
        melakarta_no=22,
        is_melakarta=False,
        arohana=["S", "R2", "G2", "M1", "D2", "S'"],
        avarohana=["S'", "D2", "M1", "G2", "R2", "S"],
        swarasthanas={0, 2, 3, 5, 9},
        vadi="R2",
        samvadi="D2",
        characteristic_prayogas=[
            ["S", "R2", "G2", "M1", "D2"],
            ["D2", "M1", "G2", "R2", "S"],
            ["R2", "G2", "M1", "D2", "S'"],
        ],
        description="Pentatonic janya of Kharaharapriya omitting P and N, crisp and energetic."
    ),
    "Madhyamavati": Raga(
        name="Madhyamavati",
        melakarta_no=22,
        is_melakarta=False,
        arohana=["S", "R2", "M1", "P", "N2", "S'"],
        avarohana=["S'", "N2", "P", "M1", "R2", "S"],
        swarasthanas={0, 2, 5, 7, 10},
        vadi="R2",
        samvadi="P",
        characteristic_prayogas=[
            ["S", "R2", "M1", "P"],
            ["P", "N2", "S'"],
            ["S'", "N2", "P", "M1", "R2", "S"],
            ["R2", "M1", "P", "N2", "P"],
        ],
        description="Mangalakara raga traditionally sung at the conclusion of concerts."
    ),
    "Bilahari": Raga(
        name="Bilahari",
        melakarta_no=29,
        is_melakarta=False,
        arohana=["S", "R2", "G3", "P", "D2", "S'"],
        avarohana=["S'", "N3", "D2", "P", "M1", "G3", "R2", "S"],
        swarasthanas={0, 2, 4, 5, 7, 9, 11},
        vadi="G3",
        samvadi="D2",
        characteristic_prayogas=[
            ["G3", "P", "D2", "S'"],
            ["S'", "N3", "D2", "P", "M1", "G3"],
            ["P", "D2", "N3", "D2", "P"],
            ["R2", "G3", "P", "D2", "P"],
        ],
        description="Morning raga with joyous energy; pentatonic ascent and sampoorna descent."
    ),
    "Vasantha": Raga(
        name="Vasantha",
        melakarta_no=17,
        is_melakarta=False,
        arohana=["S", "M1", "G3", "M1", "D2", "N3", "S'"],
        avarohana=["S'", "N3", "D2", "M1", "G3", "R1", "S"],
        swarasthanas={0, 1, 4, 5, 9, 11},
        vadi="G3",
        samvadi="N3",
        characteristic_prayogas=[
            ["S", "G3", "M1", "D2", "N3", "S'"],
            ["S", "M1", "G3", "M1", "D2", "N3", "S'"],
            ["S'", "N3", "D2", "M1", "G3", "R1", "S"],
            ["S'", "N3", "D2", "M1", "G3", "S"],
            ["D2", "N3", "D2", "M1", "G3"],
        ],
        description="Spring raga (17th Melakarta Suryakantam janya) omitting P; bright G3-M1-D2-N3 phrasing."
    ),
    "Ananda Bhairavi": Raga(
        name="Ananda Bhairavi",
        melakarta_no=22,
        is_melakarta=False,
        arohana=["S", "G2", "R2", "G2", "M1", "P", "D2", "P", "S'"],
        avarohana=["S'", "N2", "D2", "P", "M1", "G2", "R2", "S"],
        swarasthanas={0, 2, 3, 5, 7, 9, 10},
        vadi="G2",
        samvadi="P",
        characteristic_prayogas=[
            ["S", "G2", "R2", "G2", "M1"],
            ["G2", "R2", "G2", "M1", "P"],
            ["P", "D2", "P", "S'"],
            ["M1", "P", "D2", "P"],
            ["S'", "N2", "D2", "P", "M1", "G2", "R2", "S"],
        ],
        description="Ancient rakti janya raga with signature vakra ascent (S G2 R2 G2 M1 P D2 P S')."
    ),
}


def get_all_ragas() -> List[Raga]:
    """Returns a list of all defined ragas."""
    return list(RAGA_DATABASE.values())


def get_raga(name: str) -> Optional[Raga]:
    """Retrieves a raga by name (case-insensitive)."""
    for key, raga in RAGA_DATABASE.items():
        if key.lower() == name.lower():
            return raga
    return None
