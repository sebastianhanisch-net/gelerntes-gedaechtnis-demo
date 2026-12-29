"""Lernen und Bewerten.

Die Grundidee eines rekurrenten Q-Netzes stammt von Hausknecht und Stone (Deep Recurrent Q-Learning), hier stark verkleinert. Eigene Wahl sind GRU statt
LSTM, das Lernen aus ganzen gespeicherten Episoden (Gradient rückwärts durch die Zeit), Double-DQN, quadratischer Verlust und Adam; dazu ein Zielnetz. Die Aufgabe läuft ohne Ende; die Episode ist nur
abgeschnitten, an ihrem Ende wird weitergeschätzt. Zufall nur über rw_rng (SplitMix64)."""

import numpy as np

import ggd_constants as C
import rw_rng as rng
from ggd_netz import FensterGRU, Netz
from ggd_welt import Welt, eingabe, welt

GAMMA = 0.95
S_AKT, S_ERK, S_ZUF, S_UEB, S_BEOB, S_BATCH = 82, 83, 84, 85, 86, 87      # Zufallsströme im Training
S_E0, S_EA, S_EB = 91, 92, 93                                              # Zufallsströme in der Bewertung

VARIANTEN = ("gelernt", "fenster", "kurz", "zettel")


def lauf_parameter(variante: str, D: int) -> tuple[int, int, bool]:
    """(Episodenlänge T, Schrittzahl, eigene Züge in der Eingabe) je Variante.
    gelernt und fenster: T = max(40, 4 D), Schrittzahl wächst mit T (gleich viele Updates).
    kurz und zettel: T = 40 und 200 000 Schritte."""
    if variante not in VARIANTEN:
        raise ValueError(variante)
    if variante in ("gelernt", "fenster"):
        T = max(C.T_MIN, 4 * D)
        return T, C.SCHRITTE_JE_40 * T // C.T_MIN, False
    return C.T_MIN, C.SCHRITTE_JE_40, variante == "zettel"


def neues_netz(P: Welt, k: int, seed: int, mit_aktion: bool):
    I = (P.A if mit_aktion else 0) + P.O
    return FensterGRU(I, k, P.A, seed, C.H) if k else Netz(I, C.H, P.A, seed)


def sammle(P, netz, eps, n, T, seed, runde, mit_aktion):
    """n Episoden der Länge T mit eps-gieriger Regel. X (n, T+1, I), a (n, T), r (n, T)."""
    lauf = np.arange(n)
    s = rng.auswahl(seed, S_AKT, lauf, runde, np.tile(P.b0, (n, 1)))
    a = np.full(n, -1)
    o = np.full(n, -1)
    h = np.zeros((n, netz.H))
    X = np.zeros((n, T + 1, netz.I))
    akt, bel = np.zeros((n, T), int), np.zeros((n, T))
    for t in range(T):
        X[:, t] = eingabe(P, a, o, mit_aktion)
        h, _ = netz.schritt(X[:, t], h)
        a = netz.aus(h).argmax(1)
        z = runde * T + t
        zuf = rng.uniform(seed, S_ERK, lauf, z) < eps
        a = np.where(zuf, rng.ganzzahl(seed, S_ZUF, lauf, z, P.A), a)
        akt[:, t], bel[:, t] = a, P.R[s, a]
        s = rng.auswahl(seed, S_UEB, lauf, z, P.T[a, s])
        o = rng.auswahl(seed, S_BEOB, lauf, z, P.Z[a, s])
    X[:, T] = eingabe(P, a, o, mit_aktion)
    return X, akt, bel


def lerne(P, netz, seed, mit_aktion, schritte, T, n=32, updates=40, batch=32, lr=5e-3, ziel_alle=200, skala=10.0, eps_start=1.0, eps_ende=0.1):
    """Trainiert `netz` und gibt es zurück. eps fällt in den ersten 30 % der Runden von eps_start auf eps_ende."""
    ziel = netz.kopie()
    runden = schritte // (n * T)
    XS = np.zeros((runden * n, T + 1, netz.I))
    AS, RS = np.zeros((runden * n, T), int), np.zeros((runden * n, T))
    m = {k: np.zeros_like(v) for k, v in netz.p.items()}
    v = {k: np.zeros_like(val) for k, val in netz.p.items()}
    u = 0
    for runde in range(runden):
        eps = max(eps_ende, eps_start - (eps_start - eps_ende) * runde / (0.3 * runden))
        X, a, r = sammle(P, netz, eps, n, T, seed, runde, mit_aktion)
        XS[runde * n:(runde + 1) * n], AS[runde * n:(runde + 1) * n], RS[runde * n:(runde + 1) * n] = X, a, r
        voll = (runde + 1) * n
        for _ in range(updates):
            u += 1
            i = rng.ganzzahl(seed, S_BATCH, 0, u * batch + np.arange(batch), voll)
            Q, hs, merk = netz.vor(XS[i])
            Qz = ziel.vor(XS[i])[0]
            beste = Q[:, 1:].argmax(2)
            y = RS[i] / skala + GAMMA * np.take_along_axis(Qz[:, 1:], beste[..., None], 2)[..., 0]
            d = np.take_along_axis(Q[:, :T], AS[i][..., None], 2)[..., 0] - y
            dQ = np.zeros_like(Q)
            np.put_along_axis(dQ[:, :T], AS[i][..., None], (d / d.size)[..., None], 2)
            g = netz.zurueck(dQ, hs, merk)
            norm = np.sqrt(sum(float((x * x).sum()) for x in g.values()))
            f = min(1.0, 1.0 / (norm + 1e-12))
            for k in netz.p:
                gk = g[k] * f
                m[k] = 0.9 * m[k] + 0.1 * gk
                v[k] = 0.999 * v[k] + 0.001 * gk * gk
                netz.p[k] -= lr * (m[k] / (1 - 0.9 ** u)) / (np.sqrt(v[k] / (1 - 0.999 ** u)) + 1e-8)
            if u % ziel_alle == 0:
                ziel = netz.kopie()
    return netz


def treffer(P, regel, H, mit_aktion, n=C.BEWERTUNG_LAEUFE, kreuzungen=C.BEWERTUNG_KREUZUNGEN, seed=C.BEWERTUNG_SEED) -> dict:
    """Anteil richtiger Entscheidungen an der Kreuzung: gesamt, an der ersten Kreuzung und an den späteren.
    regel(x, h) -> (Aktion, neues h); h hat die Form (n, H) und ist am Start null."""
    D = P.D
    lauf = np.arange(n)
    s = rng.auswahl(seed, S_E0, lauf, 0, np.tile(P.b0, (n, 1)))
    a, o = np.full(n, -1), np.full(n, -1)
    h = np.zeros((n, H))
    richtig = []
    for t in range(D * kreuzungen + 1):
        a, h = regel(eingabe(P, a, o, mit_aktion), h)
        an = s % (D + 1) == D
        if an.any():
            richtig.append(int((P.R[s[an], a[an]] > 0).sum()))
        s = rng.auswahl(seed, S_EA, lauf, t, P.T[a, s])
        o = rng.auswahl(seed, S_EB, lauf, t, P.Z[a, s])
    assert len(richtig) == kreuzungen
    return dict(treffer=sum(richtig) / (n * kreuzungen), erste=richtig[0] / n,
                spaeter=sum(richtig[1:]) / (n * (kreuzungen - 1)) if kreuzungen > 1 else richtig[0] / n)


def netz_regel(netz):
    def regel(x, h):
        h, _ = netz.schritt(x, h)
        return netz.aus(h).argmax(1), h
    return regel


def trainiere(variante: str, D: int, k: int, seed: int):
    """Ein Lauf des Rasters: (trainiertes Netz, Kennzahlen)."""
    P = welt(D)
    T, schritte, mit_aktion = lauf_parameter(variante, D)
    netz = lerne(P, neues_netz(P, k, seed, mit_aktion), seed, mit_aktion, schritte, T)
    return netz, bewerte(P, netz, mit_aktion)


def bewerte(P, netz, mit_aktion, **kw) -> dict:
    return treffer(P, netz_regel(netz), netz.H, mit_aktion, **kw)
