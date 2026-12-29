"""Muss man das Gedächtnis vorher festlegen? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein T-Labyrinth, in dem man sich ein Schild merken muss: ein Fenster der letzten k Meldungen gegen ein gelerntes Gedächtnis (rekurrentes Q-Netz),
beide mit demselben kleinen Netz und demselben Lerner. Alle Netze sind vorgerechnet (ggd_vorrechnung.py).

Lauffähig mit: streamlit run app.py
"""
# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)

import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import ggd_constants as C
import ggd_evaluation as E
from ggd_layout import dunkles_design, kopf_css
from ggd_presets import (
    init_session_state_defaults,
    load_permalink_settings,
    sidebar_presets,
    sync_query_params,
)
from ggd_visualization import build_raster, build_spur

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Gelerntes Gedächtnis – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _netzbild(art, d, k, seed):
    netz = E.lade_netz(art, d, k, seed)
    return E.spur(netz, d), E.strecke(netz, d, seed)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in ggd_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧠 Muss man das Gedächtnis vorher festlegen?")
st.markdown(
    """
Eine Runde hat **D Schritte**: Im ersten zeigt ein **Schild** „oben“ oder „unten“, im D-ten kommt die **Kreuzung**, an der man richtig abbiegen muss; dazwischen liegt nur Gang.
Ein **Fenster** merkt sich die letzten **k Meldungen**, und diese Länge legt man vorher fest. Ein **gelerntes Gedächtnis** (ein kleines rekurrentes Netz)
entscheidet beim Lernen selbst, was es behält. Braucht man dann keine Länge mehr?

Weiter unten: der **🔬 Vergleich** über alle Abstände, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert das gelernte Gedächtnis", expanded=True):
    st.markdown(
        """
1. Das Netz führt **8 Zahlen** mit sich (seinen Zustand) und ändert sie bei jeder Meldung. Zwei „Gatter“ regeln je Zahl, ob sie bleibt oder neu geschrieben wird und wie viel vom alten Zustand in den neuen Wert eingeht (ein GRU).
2. Aus den 8 Zahlen schätzt es, was „oben“ und was „unten“ abbiegen wert ist, und nimmt das Bessere.
3. Beim **Lernen** probiert es aus, bekommt nur an der Kreuzung +10 oder −10 und rechnet den Fehler **rückwärts durch die Zeit** bis zum Schild zurück. So lernt es, was es behalten muss.
4. Das **Fenster** ist ein Netz derselben Bauart, eigens trainiert, das vor jeder Entscheidung seine 8 Zahlen löscht und nur die letzten k Meldungen noch einmal liest.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    d = st.select_slider("Abstand D (Kreuzung im D-ten Schritt)", options=C.ABSTAENDE, key="d_slider",
                         help="Das Schild kommt im 1. Schritt der Runde, die Kreuzung im D-ten.")
    k = st.select_slider("Gedächtnis", options=C.GEDAECHTNIS, key="k_slider", format_func=C.gedaechtnis_name,
                         help="„gelernt“: das Netz trägt seinen Zustand weiter. „Fenster k“: es kennt nur die letzten k Meldungen.")
    seed = st.select_slider("Netz (Zufalls-Seed)", options=C.NETZ_SEEDS, key="seed_slider",
                            help="Fünf Netze je Fall, verschieden gestartet und trainiert.")

sync_query_params({"d_slider": int(d), "k_slider": int(k), "seed_slider": int(seed)})

art = E.variante(k)
fall = E.zelle(d, k)
spur, strecke = _netzbild(art, d, k, seed)
zeile = E.tabellen()[(art, d, k, seed)]

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
m1, m2, m3 = st.columns(3)
m1.metric("Richtig (dieses Netz)", E.prozent(zeile["treffer"]), delta="Raten: 50 %", delta_color="off")
m2.metric(f"Netze ab {E.prozent(C.ZIEL_TREFFER)}", f"{fall.geloest} von {fall.zahl}", delta="über 5 Zufalls-Seeds", delta_color="off")
m3.metric("Netzschritte je Schritt", f"{E.gru_schritte(k)}", delta="jede Meldung einmal" if k == C.GELERNT else "k Meldungen neu", delta_color="off")

st.markdown("**Wie viel vom Schild steckt noch im Netz?**")
st.plotly_chart(build_spur(spur, k), width="stretch", key="spur_chart")
st.caption("Dieselbe Runde zweimal, einmal mit Schild „oben“, einmal mit „unten“: der Abstand der 8 Zahlen nach jedem Schritt. 0 heißt, das Netz kann die "
           "beiden Fälle nicht mehr unterscheiden. Linie: Mittel über vier Vorgeschichten, Band: kleinster bis größter Wert.")
richtig = sum(a == b for a, b in strecke)
st.markdown(
    f"Eine Strecke mit acht Kreuzungen, Schild → Antwort: " + " · ".join(f"{E.pfeil(a)}→{E.pfeil(b)}" for a, b in strecke)
    + f" – **{richtig} von {len(strecke)}** richtig."
)

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Braucht man die Länge vorher?")
kind, text = E.verdict_fall(fall)
getattr(st, kind)(text)
st.markdown(
    f"""
**Über alle Abstände:** Sieht das Netz nur die Meldungen, muss das Fenster mindestens D Meldungen lang sein. Diese Zahl muss man vorher
wissen oder großzügig wählen. Das gelernte Gedächtnis hat keine Fensterlänge. Sein Training braucht aber Übungsabschnitte mit mehreren Kreuzungen;
ihre Länge wurde hier aus D berechnet (max({C.T_MIN}, 4·D) Schritte, siehe 🚧).
"""
)

st.markdown("---")

# --- Vergleich -----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Vergleich: jeder Abstand mit jedem Gedächtnis")
st.caption("In jedem Feld: wie viele der fünf Netze mindestens 95 % richtig abbiegen. Farbe: Median des Anteils richtiger Antworten. Rot umrandet: die aktuelle Wahl.")
zellen = [[E.zelle(D, K) for K in C.GEDAECHTNIS] for D in C.ABSTAENDE]
st.plotly_chart(build_raster(zellen, d, k), width="stretch", key="raster_chart")
kind, text = E.verdict_raster(E.raster())
getattr(st, kind)(text)

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(E.falle_text(E.falle()))
st.markdown(E.zettel_text(*E.zettel()))
st.markdown(
    """
| Grenze | Was das heißt |
|---|---|
| Eine einzige, sehr einfache Welt | Ein Schild, ein Gang, vier Meldungen. Über größere Aufgaben sagt das nichts. |
| Der Abstand steht je Welt fest | D ändert sich nicht. Ob ein gelerntes Gedächtnis bei wechselndem Abstand mehr bringt als ein Fenster, ist nicht geprüft. |
| Übungsabschnitte passend zum Abstand | Ihre Länge wurde aus D berechnet, für beide Arten von Netzen gleich. |
| Fünf Netze je Fall | Die Zählungen sind kleine Stichproben, keine Wahrscheinlichkeiten. |
| Ein fest eingestellter Lerner | Mit anderen Einstellungen können die Zählungen anders ausfallen. |
| Fenster als Netz, das neu liest | Ein Fenster kann man auch anders bauen; die Zahl der Netzschritte gilt nur für diese Bauart. |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Aufgabe.** Zustand $(z, p)$ mit Schild $z$ und Position $p = 1, \dots, D$. Meldung: bei $p = 1$ das Schild, bei $p = D$ „Kreuzung“, sonst „Gang“.
Belohnung nur bei $p = D$: $+10$, wenn die Aktion zu $z$ passt, sonst $-10$; danach ein neues $z$ mit Wahrscheinlichkeit $\tfrac12$ je Richtung.

**Gedächtnis (GRU).** Mit Eingabe $x_t$ (Meldung als Einsen und Nullen) und Zustand $h_{t-1} \in \mathbb{R}^8$:

$$u_t = \sigma(W_u x_t + U_u h_{t-1} + b_u), \qquad r_t = \sigma(W_r x_t + U_r h_{t-1} + b_r)$$

$$\tilde h_t = \tanh\!\big(W_c x_t + U_c (r_t \odot h_{t-1}) + b_c\big), \qquad h_t = (1 - u_t) \odot h_{t-1} + u_t \odot \tilde h_t, \qquad Q(\cdot) = W_q h_t + b_q$$

**Fenster.** $h_t$ entsteht aus $h = 0$ durch Lesen von $x_{t-k+1}, \dots, x_t$. Bei $p = D$ ist das Schild genau dann darunter, wenn $k \ge D$.

**Lernziel.** Quadratischer Fehler zwischen $Q(a_t)$ und $r_t/10 + 0{,}95 \cdot Q^-_{t+1}(a^*)$ mit $a^* = \arg\max_a Q_{t+1}(a)$ (Zielnetz $Q^-$,
alle 200 Lernschritte aufgefrischt), gemittelt über ganze Übungsabschnitte; Gradient rückwärts durch die Zeit.

**Literatur.**
* M. Hausknecht, P. Stone: Deep Recurrent Q-Learning for Partially Observable MDPs, https://arxiv.org/abs/1507.06527. Ein gelerntes Gedächtnis in einem Q-Netz.
  Auf Atari-Spielen fanden sie bei gleich langer Vorgeschichte keinen systematischen Vorteil gegenüber gestapelten Bildern.
* B. Bakker: Reinforcement Learning with Long Short-Term Memory, NeurIPS 2001. Ein T-Labyrinth, in dem das Gehen mitgelernt wird; dort wurden
  gezieltes Ausprobieren und ein anderer Lerner (Advantage(λ)) verwendet.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
