"""Konstanten: Raster der vorgerechneten Netze, feste Annahmen, Farben und Presets."""

ABSTAENDE = (3, 5, 10, 20, 30)             # D: Schild im 1. Schritt der Runde, Kreuzung im D-ten
FENSTER = (3, 5, 10, 20, 30)               # k: Länge des Fensters in Meldungen
GELERNT = 0                                # Wert von k für das gelernte Gedächtnis
GEDAECHTNIS = (GELERNT,) + FENSTER
NETZ_SEEDS = (1, 2, 3, 4, 5)               # Zufalls-Seeds der trainierten Netze
DEFAULT_D, DEFAULT_K, DEFAULT_SEED = 10, GELERNT, 1

H = 8                                      # Einheiten des GRU
ZIEL_TREFFER = 0.95                        # ab diesem Anteil gilt ein Netz als „gelöst“ (Raten: 0,5)

# Training (Regel für alle Läufe des Rasters): Episoden zu T = max(40, 4 D) Schritten, also mindestens drei belohnte Kreuzungen; die Schrittzahl
# wächst mit T, damit jeder Lauf gleich viele Updates bekommt (6240).
T_MIN = 40
SCHRITTE_JE_40 = 200_000
ZETTEL_D = (5, 10)                         # Zusatzversuch: Fenster aus 1 Paar, mit eigenen Zügen in der Eingabe
KURZ_D = 20                                # Zusatzversuch: Episoden zu 40 Schritten bei D = 20 (nur eine belohnte Kreuzung)

# Bewertung der gierigen Regel
BEWERTUNG_LAEUFE, BEWERTUNG_KREUZUNGEN, BEWERTUNG_SEED = 2000, 20, 4711

COLOR_GELERNT = "#2F6B65"
COLOR_FENSTER = "#c2702d"
COLOR_LINE = "#4c78a8"


def gedaechtnis_name(k: int) -> str:
    return "gelernt" if k == GELERNT else f"Fenster {k}"


PRESETS = {
    "Gelerntes Gedächtnis (Voreinstellung)": {"d": DEFAULT_D, "k": GELERNT, "seed": DEFAULT_SEED},
    "Fenster zu kurz": {"d": 10, "k": 5, "seed": DEFAULT_SEED},
    "Fenster lang genug": {"d": 10, "k": 10, "seed": DEFAULT_SEED},
    "Langer Abstand": {"d": 30, "k": GELERNT, "seed": DEFAULT_SEED},
}
PRESET_HELP = {
    "Gelerntes Gedächtnis (Voreinstellung)": "Kreuzung im 10. Schritt, das Netz entscheidet selbst, was es behält.",
    "Fenster zu kurz": "Kreuzung im 10. Schritt, gemerkt werden nur die letzten 5 Meldungen: Das Schild ist beim Abbiegen nicht mehr dabei.",
    "Fenster lang genug": "Kreuzung im 10. Schritt, die letzten 10 Meldungen: Das Schild ist gerade noch dabei.",
    "Langer Abstand": "Kreuzung im 30. Schritt mit gelerntem Gedächtnis.",
}
