"""Orakel: die gespeicherten Netze mit einem zweiten, eigenen Rechenweg (GRU Zahl für Zahl, eigene Welt, anderer Zufall)."""

import math
import random

import pytest

import ggd_constants as C
import ggd_evaluation as E


def _zelle(p, x, h):
    """Ein GRU-Schritt ohne Matrixrechnung: p als Listen, x und h als Listen."""
    H = len(h)

    def zeile(j, spalte):
        return sum(x[i] * p["Wx"][i][spalte] for i in range(len(x))) + p["b"][spalte]

    z = [1 / (1 + math.exp(-(zeile(j, j) + sum(h[i] * p["Uz"][i][j] for i in range(H))))) for j in range(H)]
    r = [1 / (1 + math.exp(-(zeile(j, H + j) + sum(h[i] * p["Ur"][i][j] for i in range(H))))) for j in range(H)]
    c = [math.tanh(zeile(j, 2 * H + j) + sum(r[i] * h[i] * p["Uh"][i][j] for i in range(H))) for j in range(H)]
    return [(1 - z[j]) * h[j] + z[j] * c[j] for j in range(H)]


def _anteil_richtig(art, D, k, seed, laeufe=6, kreuzungen=12):
    netz = E.lade_netz(art, D, k, seed)
    p = {n: v.tolist() for n, v in netz.p.items()}
    mit = art == "zettel"
    I, H = len(p["Wx"]), len(p["Uz"])
    zufall = random.Random(1000 * D + 10 * k + seed)
    richtig = 0
    for _ in range(laeufe):
        h, fenster, zug = [0.0] * H, [[0.0] * I for _ in range(max(k, 1))], None

        def entscheide(x):
            nonlocal h, fenster
            if k:
                fenster = fenster[1:] + [x]
                h = [0.0] * H
                for eintrag in fenster:
                    h = _zelle(p, eintrag, h)
            else:
                h = _zelle(p, x, h)
            q = [sum(h[i] * p["Wq"][i][a] for i in range(H)) + p["bq"][a] for a in range(2)]
            return 0 if q[0] >= q[1] else 1

        zug = entscheide([0.0] * I)
        for _ in range(kreuzungen):
            schild = zufall.randrange(2)
            for pos in range(1, D + 1):
                x = [0.0] * I
                if mit:
                    x[zug] = 1.0
                meldung = schild if pos == 1 else 2 if pos == D else 3
                x[(2 if mit else 0) + meldung] = 1.0
                zug = entscheide(x)
            richtig += zug == schild
    return richtig / (laeufe * kreuzungen)


STICHPROBE = [("gelernt", D, 0, s) for D in C.ABSTAENDE for s in (1, 4)] + [
    ("fenster", 3, 3, 1), ("fenster", 10, 5, 2), ("fenster", 10, 10, 1), ("fenster", 5, 30, 1), ("fenster", 30, 3, 1),
    ("kurz", C.KURZ_D, 0, 1), ("zettel", 5, 1, 2),
]


@pytest.mark.parametrize("fall", STICHPROBE, ids=lambda f: "_".join(map(str, f)))
def test_zweiter_rechenweg_bestaetigt_die_tabelle(fall):
    """72 Entscheidungen je Netz: Netze mit 0 oder 100 % müssen genau passen, die übrigen innerhalb der Stichprobenstreuung."""
    soll = E.tabellen()[fall]["treffer"]
    ist = _anteil_richtig(*fall)
    if soll in (0.0, 1.0):
        assert ist == soll
    else:
        assert ist == pytest.approx(soll, abs=0.25)


def test_zu_kurzes_fenster_kennt_das_schild_nicht():
    """Nach Bauart: ist k < D, sind die Netzzustände an der Kreuzung für beide Schilder identisch."""
    for D, k in ((10, 5), (20, 3), (30, 20)):
        spur = E.spur(E.lade_netz("fenster", D, k, 1), D)
        assert max(spur["groesst"][k:]) == 0.0
        assert max(spur["groesst"][:k]) > 0.0
