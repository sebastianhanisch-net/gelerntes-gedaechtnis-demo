"""Rechnet alle Netze der Demo vor: `python ggd_vorrechnung.py [--prozesse N]`.

Jeder Lauf schreibt eine Datei nach `vorrechnung/` (nicht im Repo) und wird beim nächsten Aufruf übersprungen; am Ende entstehen `ggd_netze.npz`
(alle Gewichte) und `ggd_tabellen.json` (Trefferquoten). Die App und die Tests lesen nur diese beiden Dateien.

Das Training ist auf demselben Rechner wiederholbar; zwischen verschiedenen Rechnern ist es nicht bitgleich zu erwarten (exp, tanh, Matrixprodukte)."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

import ggd_constants as C
import ggd_lernen as L

ORDNER = Path(__file__).resolve().parent
ZWISCHEN = ORDNER / "vorrechnung"


def laeufe() -> list[tuple]:
    """Das Raster: (variante, D, k, seed)."""
    liste = [("gelernt", D, C.GELERNT, s) for D in C.ABSTAENDE for s in C.NETZ_SEEDS]
    liste += [("fenster", D, k, s) for D in C.ABSTAENDE for k in C.FENSTER for s in C.NETZ_SEEDS]
    liste += [("kurz", C.KURZ_D, C.GELERNT, s) for s in C.NETZ_SEEDS]
    liste += [("zettel", D, 1, s) for D in C.ZETTEL_D for s in C.NETZ_SEEDS]
    return liste


def name(lauf) -> str:
    return "_".join(str(x) for x in lauf)


def speichere(lauf, gewichte: dict, werte: dict):
    ZWISCHEN.mkdir(exist_ok=True)
    tmp = ZWISCHEN / (name(lauf) + ".tmp.npz")
    np.savez(tmp, _werte=json.dumps(werte), **gewichte)
    os.replace(tmp, ZWISCHEN / (name(lauf) + ".npz"))


def rechne(lauf):
    t0 = time.time()
    netz, werte = L.trainiere(*lauf)
    speichere(lauf, netz.p, werte)
    return lauf, werte, time.time() - t0


def aufwand(lauf) -> int:
    """Grobes Maß zum Sortieren: die längsten Läufe zuerst."""
    variante, D, k, _ = lauf
    return L.lauf_parameter(variante, D)[0] * (k + 3)


def sammle_ergebnisse():
    netze, zeilen = {}, []
    for lauf in laeufe():
        variante, D, k, seed = lauf
        with np.load(ZWISCHEN / (name(lauf) + ".npz")) as z:
            werte = json.loads(str(z["_werte"]))
            for schluessel in z.files:
                if schluessel != "_werte":
                    netze[f"{name(lauf)}/{schluessel}"] = z[schluessel]
        T, schritte, mit_aktion = L.lauf_parameter(variante, D)
        zeilen.append(dict(variante=variante, D=D, k=k, seed=seed, T=T, schritte=schritte, **{n: round(w, 6) for n, w in werte.items()}))
    np.savez_compressed(ORDNER / "ggd_netze.npz", **netze)
    (ORDNER / "ggd_tabellen.json").write_text(json.dumps(dict(laeufe=zeilen), indent=1), encoding="utf-8", newline="\n")
    print(f"{len(zeilen)} Netze gesammelt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prozesse", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    offen = sorted((l for l in laeufe() if not (ZWISCHEN / (name(l) + ".npz")).exists()), key=aufwand, reverse=True)
    print(f"{len(offen)} von {len(laeufe())} Läufen offen, {args.prozesse} Prozesse", flush=True)
    if offen:
        with mp.Pool(args.prozesse) as pool:
            for i, (lauf, werte, sek) in enumerate(pool.imap_unordered(rechne, offen, chunksize=1), 1):
                print(f"[{i}/{len(offen)}] {name(lauf)}: {werte['treffer']:.3f} ({sek:.0f} s)", flush=True)
    sammle_ergebnisse()


if __name__ == "__main__":
    main()
