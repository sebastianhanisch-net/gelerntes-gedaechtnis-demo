"""Jede Zahl der README gegen die vorgerechneten Tabellen und die Konstanten."""

from pathlib import Path

import pytest

import ggd_constants as C
import ggd_evaluation as E
import ggd_lernen as L
import ggd_vorrechnung as V

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")


def test_raster_tabelle():
    for D in C.ABSTAENDE:
        zeile = "| " + " | ".join([str(D)] + [str(E.zelle(D, k).geloest) for k in C.GEDAECHTNIS]) + " |"
        assert zeile in README, zeile
        assert all(E.zelle(D, k).zahl == 5 for k in C.GEDAECHTNIS)


def test_befunde_zum_raster():
    r = E.raster()
    assert f"{r.kurz_geloest} von {r.kurz_netze} Netzen gelöst" in README
    assert f"{r.passend_geloest} von {r.passend_netze} Netzen gelöst, mit Fenster länger als nötig {r.gross_geloest} von {r.gross_netze}" in README
    assert f"{r.gelernt_geloest} von {r.gelernt_netze} Netzen gelöst" in README
    kurz = [w for D in C.ABSTAENDE for k in C.FENSTER if k < D for w in E.zelle(D, k).werte]
    assert all(abs(w - 0.5) < 0.005 for w in kurz)                        # „alle liegen bei rund 50 %“


def test_die_nicht_geloesten_netze():
    offen = sorted(f for f, z in E.tabellen().items() if f[0] in ("gelernt", "fenster") and z["treffer"] < C.ZIEL_TREFFER
                   and (f[2] == 0 or f[2] >= f[1]))
    assert offen == [("fenster", 30, 30, 4), ("gelernt", 30, 0, 4)]
    assert "Zufalls-Seed 4" in README


def test_kurze_uebungsabschnitte():
    f = E.falle()
    assert f"{f.kurz_geloest} von {f.zahl} gelöst statt {f.lang_geloest} von {f.zahl} bei {4 * C.KURZ_D} Schritten" in README
    assert f"erste Kreuzung zu {E.prozent(f.erste)}, die späteren zu {E.prozent(f.spaeter)}" in README
    assert f"({C.T_MIN} Schritte bei D = {C.KURZ_D}" in README
    assert (C.KURZ_D - 1, C.T_MIN) == (19, 40) and (C.T_MIN - 1) // C.KURZ_D == 1    # genau eine belohnte Kreuzung


def test_zettel():
    geloest, zahl = E.zettel()
    assert f"{geloest} von {zahl} gelöst (D = {C.ZETTEL_D[0]} und {C.ZETTEL_D[1]})" in README


@pytest.mark.parametrize("D", C.ABSTAENDE)
def test_uebungsabschnitte_und_lernschritte(D):
    T, schritte, mit = L.lauf_parameter("gelernt", D)
    assert T == max(40, 4 * D) and (T - 1) // D >= 3 and not mit
    assert schritte // (32 * T) * 40 == 6240
    assert "max(40, 4·D)" in README and "6240" in README


def test_umfang():
    assert len(V.laeufe()) == 165 and "165 Läufe" in README
    assert (C.BEWERTUNG_LAEUFE, C.BEWERTUNG_KREUZUNGEN, C.ZIEL_TREFFER, C.H) == (2000, 20, 0.95, 8)
    for teil in ("2000 Läufen", "20 Kreuzungen", "95 %", "8 Zahlen", "{3, 5, 10, 20, 30}"):
        assert teil in README, teil
