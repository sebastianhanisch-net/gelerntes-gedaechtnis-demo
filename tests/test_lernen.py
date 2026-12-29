"""Lernregel und Messung: Handregeln, Parameter je Variante, kurzer Trainingslauf."""

import numpy as np
import pytest

import ggd_constants as C
import ggd_lernen as L
import ggd_welt as W


def _immer_oben(x, h):
    return np.zeros(len(x), int), h


def _merken(x, h):
    h = h.copy()
    h[x[:, W.OBEN] == 1, 0] = 0
    h[x[:, W.UNTEN] == 1, 0] = 1
    return h[:, 0].astype(int), h


def _zettel(x, h):
    """Eingabe: (eigener Zug, Meldung); kein eigener Zustand: das Schild im eigenen Zug weiterreichen."""
    meldung = x[:, 2:]
    return np.where(meldung[:, W.OBEN] == 1, 0, np.where(meldung[:, W.UNTEN] == 1, 1, x[:, :2].argmax(1))), h


@pytest.mark.parametrize("D", [3, 10])
def test_messung_an_handregeln(D):
    P = W.welt(D)
    assert L.treffer(P, _immer_oben, 1, False, n=1000)["treffer"] == pytest.approx(0.5, abs=0.02)
    assert L.treffer(P, _merken, 1, False, n=500)["treffer"] == 1.0
    zettel = L.treffer(P, _zettel, 1, True, n=500)
    assert zettel == dict(treffer=1.0, erste=1.0, spaeter=1.0)


def test_erste_und_spaetere_kreuzung_getrennt():
    """Eine Regel, die nur das erste Schild behält, trifft die erste Kreuzung immer und die späteren nur so oft wie geraten."""
    def nur_das_erste(x, h):
        h = h.copy()
        neu = (h[:, 1] == 0) & (x[:, :2].sum(1) == 1)
        h[neu, 0] = x[neu, W.UNTEN]
        h[neu, 1] = 1
        return h[:, 0].astype(int), h

    q = L.treffer(W.welt(5), nur_das_erste, 2, False, n=2000)
    assert q["erste"] == 1.0 and q["spaeter"] == pytest.approx(0.5, abs=0.02)


def test_parameter_je_variante():
    for D in C.ABSTAENDE:
        for variante in ("gelernt", "fenster"):
            T, schritte, mit = L.lauf_parameter(variante, D)
            assert T == max(40, 4 * D) and not mit
            assert schritte // (32 * T) * 40 == 6240          # gleich viele Lernschritte am Netz
            assert (T - 1) // D >= 3                           # mindestens drei belohnte Kreuzungen (bei t = D, 2 D, ...)
    T, schritte, mit = L.lauf_parameter("kurz", C.KURZ_D)
    assert (T, schritte, mit) == (40, 200_000, False) and (T - 1) // C.KURZ_D == 1
    assert L.lauf_parameter("zettel", 10) == (40, 200_000, True)
    with pytest.raises(ValueError):
        L.lauf_parameter("anders", 10)


def test_episoden_enthalten_die_behaupteten_kreuzungen():
    """An den Daten selbst: je Episode (T Aktionen) so viele Schritte mit Belohnung ungleich null wie Kreuzungen."""
    for variante, D, erwartet in (("gelernt", 10, 3), ("gelernt", 20, 3), ("kurz", 20, 1)):
        P = W.welt(D)
        T, _, mit = L.lauf_parameter(variante, D)
        netz = L.neues_netz(P, 0, 1, mit)
        _, _, bel = L.sammle(P, netz, 1.0, 4, T, 1, 0, mit)
        assert ((bel != 0).sum(1) == erwartet).all()


def test_kurzer_lauf_lernt_den_kurzen_abstand():
    """Ein verkürztes Training (40.000 Schritte statt 200.000) reicht bei Abstand 2 zum Merken: Lernregel und Messung hängen richtig zusammen."""
    P = W.welt(2)
    netz = L.lerne(P, L.neues_netz(P, 0, 1, False), 1, False, schritte=40_000, T=20)
    assert L.bewerte(P, netz, False, n=500)["treffer"] > 0.95
