"""Die beiden Gedächtnisse, beide mit demselben kleinen GRU (nur numpy).

`Netz` trägt seinen Zustand von Schritt zu Schritt weiter: Was darin bleibt, ist gelernt. `FensterGRU` setzt den Zustand vor jeder Entscheidung auf null
und liest nur die letzten k Eingaben: Was weiter zurückliegt, kann es nicht wissen.

Gewichte: Wx (Eingabe auf Update-Gatter z, Reset-Gatter r, Kandidat c), Uz, Ur, Uh (Zustand auf z, r, c), b (Schwellen), Wq, bq (lineare Ausgabe Q)."""

import numpy as np

import rw_rng as rng

S_INIT = 81                                     # Zufallsstrom der Startgewichte


def sigma(x):
    return 1 / (1 + np.exp(-x))


class Netz:
    """GRU + lineare Ausgabe. p: dict der Gewichte."""

    def __init__(self, I, H, A, seed):
        def w(k, n, m):
            u = rng.uniform(seed, S_INIT, k, np.arange(n * m)).reshape(n, m)
            return (2 * u - 1) * np.sqrt(6.0 / (n + m))
        self.I, self.H = I, H
        self.p = dict(Wx=w(0, I, 3 * H), Uz=w(1, H, H), Ur=w(2, H, H), Uh=w(3, H, H), b=np.zeros(3 * H), Wq=w(4, H, A), bq=np.zeros(A))
        self.p["b"][:H] = -1.0          # Update-Gatter anfangs eher zu: erst einmal behalten

    @classmethod
    def aus_gewichten(cls, p):
        n = object.__new__(cls)
        n.I, n.H = p["Wx"].shape[0], p["Uz"].shape[0]
        n.p = dict(p)
        return n

    def kopie(self):
        n = object.__new__(Netz)
        n.I, n.H = self.I, self.H
        n.p = {k: v.copy() for k, v in self.p.items()}
        return n

    def schritt(self, x, h):
        p, H = self.p, self.H
        g = x @ p["Wx"] + p["b"]
        z = sigma(g[:, :H] + h @ p["Uz"])
        r = sigma(g[:, H:2 * H] + h @ p["Ur"])
        c = np.tanh(g[:, 2 * H:] + (r * h) @ p["Uh"])
        return h + z * (c - h), (x, h, z, r, c)

    def aus(self, h):
        return h @ self.p["Wq"] + self.p["bq"]

    def zustand(self, h):
        """Der Zustand des GRU (hier: h selbst)."""
        return h

    def vor(self, X):
        """X (B, T, I) -> Q (B, T, A), H (B, T, H), Zwischenwerte."""
        B, T, _ = X.shape
        h = np.zeros((B, self.H))
        hs, merk = np.empty((B, T, self.H)), []
        for t in range(T):
            h, m = self.schritt(X[:, t], h)
            hs[:, t] = h
            merk.append(m)
        return hs @ self.p["Wq"] + self.p["bq"], hs, merk

    def zurueck(self, dQ, hs, merk):
        """Rückwärts durch die Zeit: Gradient der Gewichte zum Gradienten dQ der Ausgaben."""
        p, H = self.p, self.H
        g = {k: np.zeros_like(v) for k, v in p.items()}
        g["Wq"] = hs.reshape(-1, H).T @ dQ.reshape(-1, dQ.shape[2])
        g["bq"] = dQ.sum((0, 1))
        dH = dQ @ p["Wq"].T
        d = np.zeros((dQ.shape[0], H))
        for t in range(dQ.shape[1] - 1, -1, -1):
            x, h, z, r, c = merk[t]
            d = d + dH[:, t]
            dc = d * z * (1 - c * c)
            dz = d * (c - h) * z * (1 - z)
            drh = dc @ p["Uh"].T
            dr = drh * h * r * (1 - r)
            dg = np.concatenate([dz, dr, dc], 1)
            g["Wx"] += x.T @ dg
            g["b"] += dg.sum(0)
            g["Uh"] += (r * h).T @ dc
            g["Uz"] += h.T @ dz
            g["Ur"] += h.T @ dr
            d = d * (1 - z) + drh * r + dz @ p["Uz"].T + dr @ p["Ur"].T
        return g


class FensterGRU:
    """Dasselbe GRU, aber vor jeder Entscheidung nur die letzten k Eingaben ab Zustand null. Nach außen ist der „Zustand“ (H = I·k Zahlen)
    das Fenster selbst, die ältesten Eingaben zuerst."""

    def __init__(self, I, k, A, seed, H=8):
        self.innen = Netz(I, H, A, seed)
        self.I, self.k, self.H = I, k, I * k
        self.p = self.innen.p

    @classmethod
    def aus_gewichten(cls, p, k):
        n = object.__new__(cls)
        n.innen = Netz.aus_gewichten(p)
        n.I, n.k, n.H, n.p = n.innen.I, k, n.innen.I * k, n.innen.p
        return n

    def kopie(self):
        n = object.__new__(FensterGRU)
        n.innen = self.innen.kopie()
        n.I, n.k, n.H, n.p = self.I, self.k, self.H, n.innen.p
        return n

    def schritt(self, x, fenster):
        return np.concatenate([fenster[:, self.I:], x], 1), None

    def zustand(self, fenster):
        """Der Zustand des GRU nach dem Lesen des Fensters."""
        h = np.zeros((len(fenster), self.innen.H))
        for j in range(self.k):
            h, _ = self.innen.schritt(fenster[:, j * self.I:(j + 1) * self.I], h)
        return h

    def aus(self, fenster):
        return self.innen.aus(self.zustand(fenster))

    def vor(self, X):
        B, T, I = X.shape
        lang = np.concatenate([np.zeros((B, self.k - 1, I)), X], 1)
        W = np.stack([lang[:, j:j + T] for j in range(self.k)], 2).reshape(B * T, self.k, I)
        Q, hs, merk = self.innen.vor(W)
        return Q[:, -1].reshape(B, T, -1), hs, merk

    def zurueck(self, dQ, hs, merk):
        B, T, A = dQ.shape
        voll = np.zeros((B * T, self.k, A))
        voll[:, -1] = dQ.reshape(B * T, A)
        return self.innen.zurueck(voll, hs, merk)
