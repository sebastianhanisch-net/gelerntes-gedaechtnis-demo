"""Kennzahlen, Verdikte und das, was die App live nachrechnet. Trainiert wird hier nichts: Netze und Trefferquoten kommen aus `ggd_vorrechnung.py`."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import median

import numpy as np

import ggd_constants as C
import rw_rng as rng
from ggd_netz import FensterGRU, Netz
from ggd_welt import GANG, KREUZUNG, OBEN, UNTEN

ORDNER = Path(__file__).resolve().parent
S_STRECKE = 95                      # Zufallsstrom für die gezeigte Schilderfolge


@dataclass(frozen=True)
class Settings:
    d: int = C.DEFAULT_D
    k: int = C.DEFAULT_K
    seed: int = C.DEFAULT_SEED


@lru_cache(maxsize=1)
def tabellen() -> dict:
    """{(variante, D, k, seed): Zeile} aus ggd_tabellen.json."""
    daten = json.loads((ORDNER / "ggd_tabellen.json").read_text(encoding="utf-8"))
    return {(z["variante"], z["D"], z["k"], z["seed"]): z for z in daten["laeufe"]}


def variante(k: int) -> str:
    return "gelernt" if k == C.GELERNT else "fenster"


def lade_netz(art: str, D: int, k: int, seed: int):
    praefix = f"{art}_{D}_{k}_{seed}/"
    with np.load(ORDNER / "ggd_netze.npz") as z:
        p = {s[len(praefix):]: z[s] for s in z.files if s.startswith(praefix)}
    if not p:
        raise KeyError(praefix)
    return FensterGRU.aus_gewichten(p, k) if k else Netz.aus_gewichten(p)


@dataclass(frozen=True)
class Zelle:
    """Alle Netze-Seeds eines Falls."""
    d: int
    k: int
    werte: tuple[float, ...]

    @property
    def mitte(self) -> float:
        return median(self.werte)

    @property
    def geloest(self) -> int:
        return sum(w >= C.ZIEL_TREFFER for w in self.werte)

    @property
    def zahl(self) -> int:
        return len(self.werte)


def zelle(D: int, k: int, art: str | None = None) -> Zelle:
    art = art or variante(k)
    seeds = sorted(s for (v, d, kk, s) in tabellen() if (v, d, kk) == (art, D, k))
    return Zelle(D, k, tuple(tabellen()[(art, D, k, s)]["treffer"] for s in seeds))


def gru_schritte(k: int) -> int:
    """GRU-Schritte je Entscheidung: gelernt 1, ein Fenster der Länge k jedes Mal alle k."""
    return 1 if k == C.GELERNT else k


# ------------------------------------------------------------------ live nachgerechnet

def _lies(netz, h, meldung: int):
    """Eine Meldung einlesen (ohne eigene Züge); h hat die Form (1, netz.H)."""
    x = np.zeros((1, netz.I))
    x[0, meldung] = 1.0
    h, _ = netz.schritt(x, h)
    return h


def _runde(netz, h, D: int, schild: int):
    """Eine Runde Schild .. Kreuzung. Gibt den Zustand nach jedem Schritt (Liste der Länge D) und das neue h zurück."""
    zustaende = []
    for p in range(1, D + 1):
        meldung = schild if p == 1 else KREUZUNG if p == D else GANG
        h = _lies(netz, h, meldung)
        zustaende.append(netz.zustand(h)[0])
    return zustaende, h


def spur(netz, D: int) -> dict:
    """Wie viel vom Schild steckt noch im Netz? Zweimal dieselbe Runde, einmal mit Schild oben, einmal mit Schild unten, gleiche Vorgeschichte:
    Abstand der beiden Netzzustände nach jedem Schritt. Gemittelt über die vier Vorgeschichten aus zwei Runden; dazu kleinster und größter Wert."""
    abstaende = []
    for erste in (OBEN, UNTEN):
        for zweite in (OBEN, UNTEN):
            h = np.zeros((1, netz.H))
            h = netz.schritt(np.zeros((1, netz.I)), h)[0]             # Startschritt ohne Meldung
            for schild in (erste, zweite):
                _, h = _runde(netz, h, D, schild)
            oben, _ = _runde(netz, h, D, OBEN)
            unten, _ = _runde(netz, h, D, UNTEN)
            abstaende.append([float(np.linalg.norm(a - b)) for a, b in zip(oben, unten)])
    a = np.array(abstaende)
    return dict(schritt=list(range(1, D + 1)), mittel=a.mean(0).tolist(), kleinst=a.min(0).tolist(), groesst=a.max(0).tolist())


def strecke(netz, D: int, seed: int, kreuzungen: int = 8) -> list[tuple[int, int]]:
    """Eine gezeigte Strecke: (Schild, Antwort an der Kreuzung) je Runde."""
    schilder = rng.ganzzahl(seed, S_STRECKE, 0, np.arange(kreuzungen), 2)
    h = np.zeros((1, netz.H))
    h = netz.schritt(np.zeros((1, netz.I)), h)[0]
    out = []
    for schild in schilder:
        _, h = _runde(netz, h, D, int(schild))
        out.append((int(schild), int(netz.aus(h)[0].argmax())))
    return out


def pfeil(z: int) -> str:
    return "↑" if z == OBEN else "↓"


# ------------------------------------------------------------------ Verdikte (reine Funktionen)

def prozent(x: float) -> str:
    return f"{100 * x:.0f} %"


def verdict_fall(z: Zelle) -> tuple[str, str]:
    n, g = z.zahl, z.geloest
    ziel = prozent(C.ZIEL_TREFFER)
    if z.k != C.GELERNT and z.k < z.d:
        return "warning", (f"Das Fenster ({z.k}) ist kürzer als der Abstand ({z.d}): Beim Abbiegen steht das Schild nicht mehr darin. "
                           f"Kein Netz kann es wissen; im Median sind {prozent(z.mitte)} richtig, Raten wären 50 %.")
    was = "Das gelernte Gedächtnis" if z.k == C.GELERNT else f"Das Fenster ({z.k} Meldungen, Abstand {z.d})"
    if g == n:
        return "success", f"{was}: Alle {n} Netze biegen in mindestens {ziel} der Fälle richtig ab."
    if g > 0:
        return "info", (f"{was}: {g} von {n} Netzen biegen in mindestens {ziel} der Fälle richtig ab, die übrigen nicht. "
                        f"Der schlechteste Lauf liegt bei {prozent(min(z.werte))}.")
    return "warning", f"{was}: Keines der {n} Netze erreicht {ziel}. Im Median sind {prozent(z.mitte)} richtig."


@dataclass(frozen=True)
class Raster:
    """Zählungen über das ganze Raster."""
    passend_netze: int       # Netze mit Fenster k >= D
    passend_geloest: int
    gross_netze: int         # davon mit Fenster länger als nötig (k > D)
    gross_geloest: int
    kurz_netze: int          # Netze mit Fenster k < D
    kurz_geloest: int
    kurz_hoechster: float
    gelernt_netze: int
    gelernt_geloest: int


def raster() -> Raster:
    passend, gross, kurz, gelernt = [], [], [], []
    for D in C.ABSTAENDE:
        gelernt += zelle(D, C.GELERNT).werte
        for k in C.FENSTER:
            (passend if k >= D else kurz).extend(zelle(D, k).werte)
            if k > D:
                gross += zelle(D, k).werte
    g = lambda werte: sum(w >= C.ZIEL_TREFFER for w in werte)   # noqa: E731
    return Raster(len(passend), g(passend), len(gross), g(gross), len(kurz), g(kurz), max(kurz), len(gelernt), g(gelernt))


def verdict_raster(r: Raster) -> tuple[str, str]:
    return "info", (f"**Gelernt:** {r.gelernt_geloest} von {r.gelernt_netze} Netzen erreichen mindestens {prozent(C.ZIEL_TREFFER)} – ohne Fensterlänge "
                    f"als Einstellung. **Fenster, lang genug (k ≥ D):** {r.passend_geloest} von {r.passend_netze}, davon länger als nötig (k > D) "
                    f"{r.gross_geloest} von {r.gross_netze}. **Fenster zu kurz (k < D):** {r.kurz_geloest} von {r.kurz_netze}, das beste Netz kommt auf {prozent(r.kurz_hoechster)}.")


# ------------------------------------------------------------------ die beiden Zusatzversuche

@dataclass(frozen=True)
class Falle:
    """Kurze Übungsabschnitte (eine belohnte Kreuzung) gegen lange (drei), gelerntes Gedächtnis bei D = KURZ_D."""
    kurz_geloest: int
    lang_geloest: int
    zahl: int
    erste: float | None      # Median über die schwachen Netze der kurzen Abschnitte: erste Kreuzung
    spaeter: float | None    # ... und die späteren


def falle() -> Falle:
    kurz, lang = zelle(C.KURZ_D, C.GELERNT, "kurz"), zelle(C.KURZ_D, C.GELERNT)
    schwach = [z for z in (tabellen()[("kurz", C.KURZ_D, C.GELERNT, s)] for s in C.NETZ_SEEDS) if z["treffer"] < C.ZIEL_TREFFER]
    return Falle(kurz.geloest, lang.geloest, kurz.zahl,
                 median(z["erste"] for z in schwach) if schwach else None, median(z["spaeter"] for z in schwach) if schwach else None)


def falle_text(f: Falle) -> str:
    text = (f"**Die Falle mit dem kurzen Übungsabschnitt.** Dasselbe gelernte Gedächtnis bei D = {C.KURZ_D}, aber mit Übungsabschnitten von nur "
            f"{C.T_MIN} Schritten: Darin kommt genau **eine** belohnte Kreuzung vor. Dann erreichen **{f.kurz_geloest} von {f.zahl}** Netzen "
            f"{prozent(C.ZIEL_TREFFER)}; mit {4 * C.KURZ_D} Schritten (drei Kreuzungen, gleich viele Lernschritte am Netz, doppelt so viel Erfahrung) "
            f"sind es **{f.lang_geloest} von {f.zahl}**.")
    if f.erste is not None:
        text += (f" Die schwachen Netze treffen die erste Kreuzung im Median zu {prozent(f.erste)}, die späteren zu {prozent(f.spaeter)}: "
                 "Ein altes Schild durch ein neues zu ersetzen wurde dabei nie belohnt.")
    return text


def zettel() -> tuple[int, int]:
    """(gelöste Netze, alle Netze) im Zusatzversuch mit eigenen Zügen und einem Fenster aus 1 Paar."""
    werte = [w for D in C.ZETTEL_D for w in zelle(D, 1, "zettel").werte]
    return sum(w >= C.ZIEL_TREFFER for w in werte), len(werte)


def zettel_text(geloest: int, zahl: int) -> str:
    return ("**Der Zettel an sich selbst.** Sähe das Netz auch seine eigenen Züge, könnte schon ein Fenster aus **einem** Paar das Schild behalten: im "
            "Gang immer in die Richtung des Schilds ziehen und am Ende so abbiegen (die Züge im Gang bewirken nichts). Gefunden haben das "
            f"**{geloest} von {zahl}** Netzen (Abstände {' und '.join(str(D) for D in C.ZETTEL_D)}). In allen anderen Läufen dieser Demo sieht das "
            "Netz nur die Meldungen.")
