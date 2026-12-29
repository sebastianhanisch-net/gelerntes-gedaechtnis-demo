"""Verdikte als reine Funktionen: Zweige und jede Zahl im Text an handgesetzten Werten."""

import ggd_evaluation as E


def test_fenster_zu_kurz():
    art, text = E.verdict_fall(E.Zelle(10, 5, (0.5, 0.49, 0.51)))
    assert art == "warning" and "(5)" in text and "(10)" in text and "50 %" in text


def test_alle_geloest():
    art, text = E.verdict_fall(E.Zelle(10, 0, (1.0, 0.96, 0.95)))
    assert art == "success" and "Alle 3 Netze" in text and "95 %" in text


def test_teilweise_geloest():
    art, text = E.verdict_fall(E.Zelle(30, 0, (1.0, 0.5, 0.949)))
    assert art == "info" and "1 von 3" in text and "50 %" in text


def test_keines_geloest_obwohl_das_schild_im_fenster_steht():
    art, text = E.verdict_fall(E.Zelle(5, 10, (0.5, 0.6, 0.7)))
    assert art == "warning" and "Keines der 3" in text and "60 %" in text


def test_grenze_bei_k_gleich_d_ist_nicht_zu_kurz():
    art, _ = E.verdict_fall(E.Zelle(10, 10, (1.0,)))
    assert art == "success"


def test_raster_text():
    art, text = E.verdict_raster(E.Raster(75, 70, 40, 39, 50, 0, 0.52, 25, 24))
    assert art == "info"
    for zahl in ("24 von 25", "70 von 75", "39 von 40", "0 von 50", "52 %", "95 %"):
        assert zahl in text, zahl


def test_falle_und_zettel_text():
    text = E.falle_text(E.Falle(1, 5, 5, 1.0, 0.55))
    for zahl in ("1 von 5", "5 von 5", "100 %", "55 %", "40 Schritten", "80 Schritten"):
        assert zahl in text, zahl
    assert "nie belohnt" not in E.falle_text(E.Falle(5, 5, 5, None, None))
    assert "0 von 10" in E.zettel_text(0, 10)


def test_gru_schritte():
    assert [E.gru_schritte(k) for k in (0, 3, 30)] == [1, 3, 30]
