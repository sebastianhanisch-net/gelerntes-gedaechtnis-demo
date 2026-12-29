"""Welt und Netz von Hand: Ablauf des Labyrinths, Eingabe, Gradient gegen Differenzenquotient, Fenster gegen „ab null lesen“."""

import numpy as np
import pytest

import ggd_netz as N
import ggd_welt as W


def test_ablauf_von_hand():
    P = W.welt(3)                                   # Zustände (z, p), p = 0..3, also 4 je Schild
    s = 0 * 4 + 0                                   # Schild oben, Start
    folge = []
    for _ in range(7):
        s = int(P.T[0, s].argmax()) if P.T[0, s].max() == 1 else None
        if s is None:
            break
        folge.append((s % 4, int(P.Z[0, s].argmax())))
    # Schild (oben), Gang, Kreuzung; danach ist das neue Schild zufällig (0,5 / 0,5)
    assert folge == [(1, W.OBEN), (2, W.GANG), (3, W.KREUZUNG)]
    kreuzung = 0 * 4 + 3
    assert P.T[0, kreuzung, 1] == 0.5 and P.T[0, kreuzung, 4 + 1] == 0.5
    assert list(P.R[3]) == [10.0, -10.0] and list(P.R[4 + 3]) == [-10.0, 10.0]
    assert P.R[[0, 1, 2]].sum() == 0 and list(P.b0.nonzero()[0]) == [0, 4]


def test_uebergaenge_sind_wahrscheinlichkeiten():
    for D in (2, 3, 10):
        P = W.welt(D)
        assert np.allclose(P.T.sum(2), 1) and np.allclose(P.Z.sum(2), 1)
    with pytest.raises(ValueError):
        W.welt(1)


def test_eingabe_ohne_und_mit_eigenen_zuegen():
    P = W.welt(3)
    a, o = np.array([1, -1]), np.array([W.GANG, -1])
    assert W.eingabe(P, a, o, False).tolist() == [[0, 0, 0, 1], [0, 0, 0, 0]]
    assert W.eingabe(P, a, o, True).tolist() == [[0, 1, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0]]


@pytest.mark.parametrize("fenster", [0, 3])
def test_gradient_gegen_differenzenquotient(fenster):
    I, H, A, B, T = 3, 4, 2, 3, 5
    netz = N.FensterGRU(I, fenster, A, 7, H) if fenster else N.Netz(I, H, A, 7)
    zufall = np.random.default_rng(0)
    X, ziel = zufall.random((B, T, I)), zufall.random((B, T, A))

    def verlust():
        return 0.5 * float(((netz.vor(X)[0] - ziel) ** 2).sum())

    Q, hs, merk = netz.vor(X)
    g = netz.zurueck(Q - ziel, hs, merk)
    eps = 1e-6
    for name, gewicht in netz.p.items():
        for idx in [tuple(zufall.integers(0, d) for d in gewicht.shape) for _ in range(4)]:
            alt = gewicht[idx]
            gewicht[idx] = alt + eps
            oben = verlust()
            gewicht[idx] = alt - eps
            unten = verlust()
            gewicht[idx] = alt
            assert g[name][idx] == pytest.approx((oben - unten) / (2 * eps), abs=1e-6), (name, idx)


def test_fenster_ist_dasselbe_netz_ab_null():
    """Ein Fenster, das mindestens so lang wie die Folge ist, liefert dasselbe wie das durchlaufende Netz; ein kurzes nur das Lesen der letzten k."""
    I, T, k = 4, 6, 3
    lang, kurz = N.FensterGRU(I, T, 2, 3), N.FensterGRU(I, k, 2, 3)
    netz = N.Netz(I, 8, 2, 3)
    X = np.random.default_rng(1).random((2, T, I))
    Q_netz = netz.vor(X)[0]
    Q_lang = lang.vor(X)[0]
    Q_kurz = kurz.vor(X)[0]
    assert np.allclose(Q_lang[:, -1], Q_netz[:, -1])
    for t in range(T):
        ab = max(0, t - k + 1)
        h = np.zeros((2, 8))
        for j in range(ab, t + 1):
            h, _ = netz.schritt(X[:, j], h)
        assert np.allclose(Q_kurz[:, t], netz.aus(h)), t


def test_fenster_im_einzelschritt_wie_im_block():
    netz = N.FensterGRU(4, 3, 2, 5)
    X = np.random.default_rng(2).random((1, 7, 4))
    reg = np.zeros((1, netz.H))
    for t in range(7):
        reg, _ = netz.schritt(X[:, t], reg)
        assert np.allclose(netz.aus(reg), netz.vor(X)[0][:, t])
