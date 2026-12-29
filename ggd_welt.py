"""Die Aufgabe: ein T-Labyrinth, in dem das Gehen vorgegeben ist (Idee nach Bakker 2001, auf das Kleinste verkürzt).

Ein Schild meldet „oben“ oder „unten“ (gleich wahrscheinlich). Danach meldet die Welt „Gang“, im D-ten Schritt „Kreuzung“. Nur an der Kreuzung zählt die
Aktion: richtig abbiegen bringt +10, falsch −10. Danach kommt ein neues Schild. Das Ganze läuft ohne Ende.

Zustände (z, p): z = Schild oben/unten, p = Position. p = 0 nur am Start, p = 1 Schild, p = 2 .. D−1 Gang, p = D Kreuzung."""

from dataclasses import dataclass

import numpy as np

OBEN, UNTEN, KREUZUNG, GANG = 0, 1, 2, 3       # Meldungen
ANZAHL_AKTIONEN, ANZAHL_MELDUNGEN = 2, 4


@dataclass(frozen=True, eq=False)
class Welt:
    D: int
    T: np.ndarray    # (A, S, S): Übergang
    Z: np.ndarray    # (A, S', O): Meldung im neuen Zustand
    R: np.ndarray    # (S, A): Belohnung
    b0: np.ndarray   # (S,): Start
    A: int = ANZAHL_AKTIONEN
    O: int = ANZAHL_MELDUNGEN


def welt(D: int) -> Welt:
    if D < 2:
        raise ValueError("D muss mindestens 2 sein (Schild, dann Kreuzung)")
    n = D + 1
    T = np.zeros((2, 2 * n, 2 * n))
    Z = np.zeros((2, 2 * n, ANZAHL_MELDUNGEN))
    R = np.zeros((2 * n, 2))
    for z in range(2):
        for p in range(n):
            s = z * n + p
            if p == 0:
                T[:, s, z * n + 1] = 1.0
            elif p < D:
                T[:, s, z * n + p + 1] = 1.0
            else:
                T[:, s, 1] = 0.5
                T[:, s, n + 1] = 0.5
                R[s] = [10.0, -10.0] if z == 0 else [-10.0, 10.0]
            if p == 1:
                Z[:, s, z] = 1.0
            elif p == D:
                Z[:, s, KREUZUNG] = 1.0
            else:
                Z[:, s, GANG] = 1.0
    b0 = np.zeros(2 * n)
    b0[0] = b0[n] = 0.5
    return Welt(D, T, Z, R, b0)


def eingabe(P: Welt, a, o, mit_aktion: bool):
    """Eingabe des Netzes je Lauf: (vorige Aktion, Meldung) als Einsen und Nullen; o = -1: Start, alles null. Ohne eigene Züge nur die Meldung."""
    n = len(o)
    A = P.A if mit_aktion else 0
    x = np.zeros((n, A + P.O))
    da = o >= 0
    if mit_aktion:
        x[da, a[da]] = 1.0
    x[da, A + o[da]] = 1.0
    return x
