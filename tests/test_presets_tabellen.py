"""Presets, Einrasten und Vollständigkeit der vorgerechneten Dateien."""

import numpy as np
import pytest

import ggd_constants as C
import ggd_evaluation as E
import ggd_lernen as L
import ggd_presets as P
import ggd_vorrechnung as V
from ggd_welt import welt


def test_presets_sind_vollstaendig_und_gueltig():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        for key, state_key in P.PRESET_KEYS.items():
            assert preset[key] in P.SETTING_SPECS[state_key].werte, (name, key)


def test_standard_preset_gleich_standardeinstellung():
    assert E.Settings(**next(iter(C.PRESETS.values()))) == E.Settings()


def test_einrasten():
    spec = P.SETTING_SPECS["d_slider"]
    assert [P.einrasten(spec, w) for w in (-5, 4, 8, 100)] == [3, 3, 10, 30]


def test_presets_zeigen_was_ihr_name_sagt():
    zu_kurz = C.PRESETS["Fenster zu kurz"]
    lang = C.PRESETS["Fenster lang genug"]
    assert zu_kurz["k"] < zu_kurz["d"] and lang["k"] >= lang["d"]
    assert E.zelle(zu_kurz["d"], zu_kurz["k"]).geloest == 0
    assert E.zelle(lang["d"], lang["k"]).geloest == 5


def test_tabellen_und_netze_sind_vollstaendig():
    laeufe = V.laeufe()
    assert len(laeufe) == len(set(laeufe)) == 25 + 125 + 5 + 10
    assert set(E.tabellen()) == set(laeufe)
    with np.load(E.ORDNER / "ggd_netze.npz") as z:
        vorhanden = {s.split("/")[0] for s in z.files}
    assert vorhanden == {V.name(l) for l in laeufe}


@pytest.mark.parametrize("fall", [("gelernt", 10, 0, 1), ("gelernt", 30, 0, 2), ("fenster", 10, 5, 1), ("fenster", 20, 30, 1),
                                  ("kurz", 20, 0, 1), ("zettel", 10, 1, 1)], ids=lambda f: "_".join(map(str, f)))
def test_gespeicherte_netze_ergeben_die_tabellenwerte(fall):
    """Neu bewertet (nicht neu trainiert); Toleranz, weil Matrixprodukte zwischen Rechnern im letzten Bit abweichen können."""
    art, D, k, seed = fall
    _, _, mit = L.lauf_parameter(art, D)
    werte = L.bewerte(welt(D), E.lade_netz(art, D, k, seed), mit)
    for name, soll in werte.items():
        assert E.tabellen()[fall][name] == pytest.approx(soll, abs=0.01), name
