# Muss man das Gedächtnis vorher festlegen?

**[→ Demo live ausprobieren](https://sebastianhanisch-gelerntes-gedaechtnis-demo.streamlit.app/)**

Ein Stück der Reihe „Teilbeobachtbare Entscheidungen“ und die Fortsetzung von [Wie weit zurück?](https://github.com/sebastianhanisch-net/gedaechtnis-fenster-demo): Dort merkt sich eine Regel ein **Fenster** der letzten k Schritte, und k legt man vorher fest. Hier tritt daneben ein **gelerntes Gedächtnis**, ein kleines rekurrentes Q-Netz, das beim Lernen selbst entscheidet, was es behält.

## Kernfrage

Braucht man die Länge vorher? In einem T-Labyrinth hat eine Runde **D Schritte**: Im ersten zeigt ein Schild „oben“ oder „unten“, im D-ten kommt die Kreuzung, an der man richtig abbiegen muss. Dazwischen liegt nur Gang.

## Modell

* **Welt:** Das Schild ist Schritt 1, die Kreuzung Schritt D. Meldungen: „oben“, „unten“, „Gang“, „Kreuzung“. Man geht von selbst weiter; die Aktion („oben“ oder „unten“) zählt nur an der Kreuzung (+10 richtig, −10 falsch). Danach kommt ein neues Schild, jede Richtung mit Wahrscheinlichkeit ½.
* **Gedächtnis:** ein GRU mit 8 Zahlen Zustand. **Gelernt:** Der Zustand läuft von Meldung zu Meldung weiter. **Fenster k:** ein Netz derselben Bauart, eigens trainiert, beginnt vor jeder Entscheidung bei null und liest nur die letzten k Meldungen.
* **Nach Bauart:** Ein Fenster enthält an der Kreuzung das Schild genau dann, wenn k ≥ D.

Formeln stehen im Expander „📐 Mathematische Formulierung“ der App.

## Methodik

* **Lerner** (in NumPy): ein rekurrentes Q-Netz nach der Grundidee von Hausknecht und Stone, stark verkleinert. Eigene Wahl sind GRU statt LSTM, das Lernen aus ganzen gespeicherten Abschnitten (Gradient rückwärts durch die Zeit), Double-DQN, quadratischer Verlust und Adam; dazu ein Zielnetz. Beide Arten von Netzen nutzen denselben Lerner.
* **Übungsabschnitte:** max(40, 4·D) Schritte, also mindestens drei belohnte Kreuzungen; jeder Lauf des Hauptrasters bekommt 6240 Lernschritte am Netz.
* **Raster:** D ∈ {3, 5, 10, 20, 30}; gelerntes Gedächtnis oder Fenster k ∈ {3, 5, 10, 20, 30}; je fünf Netze (Zufalls-Seeds 1 bis 5). Dazu zwei Zusatzversuche, zusammen 165 Läufe.
* **Messung:** die gierige Regel des fertigen Netzes in 2000 Läufen mit je 20 Kreuzungen. Ein Netz zählt als gelöst, wenn es an mindestens 95 % der Kreuzungen richtig abbiegt; Raten wären 50 %.
* **Vorgerechnet:** `python ggd_vorrechnung.py` schreibt `ggd_netze.npz` und `ggd_tabellen.json`. Die App trainiert nicht.

## Befunde (gemessen, keine Behauptungen)

Gelöste Netze je Feld, von fünf:

| D | gelernt | Fenster 3 | Fenster 5 | Fenster 10 | Fenster 20 | Fenster 30 |
|---|---|---|---|---|---|---|
| 3 | 5 | 5 | 5 | 5 | 5 | 5 |
| 5 | 5 | 0 | 5 | 5 | 5 | 5 |
| 10 | 5 | 0 | 0 | 5 | 5 | 5 |
| 20 | 5 | 0 | 0 | 0 | 5 | 5 |
| 30 | 4 | 0 | 0 | 0 | 0 | 4 |

| Frage | Befund |
|---|---|
| Fenster kürzer als der Abstand | 0 von 50 Netzen gelöst; alle liegen bei rund 50 % richtig. |
| Fenster mindestens so lang wie der Abstand | 74 von 75 Netzen gelöst, mit Fenster länger als nötig 50 von 50. |
| Gelerntes Gedächtnis | 24 von 25 Netzen gelöst, ohne Fensterlänge als Einstellung. |
| Netzschritte je Schritt der Runde | gelernt 1, Fenster k (nach Bauart dieses Fensters). Zählt man nur die Kreuzung: gelernt D, Fenster k. |
| Kurze Übungsabschnitte (40 Schritte bei D = 20, eine belohnte Kreuzung) | 1 von 5 gelöst statt 5 von 5 bei 80 Schritten. Die schwachen Netze treffen im Median die erste Kreuzung zu 100 %, die späteren zu 63 %. |
| Eigene Züge sichtbar, Fenster aus einem Paar | 0 von 10 gelöst (D = 5 und 10), obwohl eine Regel von Hand damit immer richtig liegt („Zettel an sich selbst“). |

Die beiden nicht gelösten Netze bei D = 30 sind gelerntes Gedächtnis und Fenster 30 jeweils mit Zufalls-Seed 4.

Die Zahlen prüft `tests/test_claims.py` gegen `ggd_tabellen.json`.

**In Worten:** Sieht das Netz nur die Meldungen, muss das Fenster mindestens D Meldungen lang sein. Ein längeres Fenster als nötig hat hier (Fenster bis 30) am Endergebnis nichts verschlechtert, es rechnet aber in jedem Schritt k Netzschritte. Das gelernte Gedächtnis hat keine Fensterlänge. Sein Training braucht aber Übungsabschnitte mit mehreren Kreuzungen; ihre Länge wurde hier aus D berechnet.

## Ehrliche Grenzen

* **Eine sehr einfache Welt:** ein Schild, ein Gang, vier Meldungen. Über größere Aufgaben sagt das nichts.
* **Der Abstand steht je Welt fest.** Ob ein gelerntes Gedächtnis bei wechselndem Abstand mehr bringt als ein Fenster, ist nicht geprüft.
* **Die Länge der Übungsabschnitte wurde aus D berechnet**, für beide Arten von Netzen gleich.
* **Fünf Netze je Fall** sind kleine Stichproben, keine Wahrscheinlichkeiten.
* **Ein fest eingestellter Lerner.** Mit anderen Einstellungen können die Zählungen anders ausfallen.
* **Fenster als Netz, das neu liest.** Ein Fenster kann man auch anders bauen; die Zahl der Netzschritte gilt nur für diese Bauart.

## Befunde und Korrekturen gegenüber dem Plan

* Der erste Plan verglich gelerntes Gedächtnis und Fenster mit verschiedenen Arten von Netzen. Ein unabhängiges Gegenlesen zeigte, dass der Vorsprung daher kommen konnte. Jetzt sind Netz und Lerner für beide gleich.
* In einer Vormessung mit Übungsabschnitten, in denen nur eine belohnte Kreuzung vorkam, sah das gelernte Gedächtnis bei langen Abständen schwach aus. Ursache war die Länge der Abschnitte; der Versuch steht als eigener Punkt in der App.

## Verifikation

- **Welt und Netz:** Ablauf von Hand, Gradient gegen Differenzenquotient, Fenster gegen dasselbe Netz ab null.
- **Messung:** Handregeln (immer oben, Schild merken, Zettel) ergeben die bekannten Werte.
- **Orakel:** `tests/test_oracle_gedaechtnis.py` rechnet gespeicherte Netze mit eigenem GRU Zahl für Zahl und eigener Welt nach.
- **Tabellen:** Vollständigkeit aller 165 Läufe und Neubewertung einzelner Netze.
- **Oberfläche:** AppTest-Rauchtest, Layout- und Footer-Test.
- **README:** `tests/test_claims.py`.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `ggd_welt.py` | T-Labyrinth |
| `ggd_netz.py` | GRU und Fenster-Variante, mit Gradient |
| `ggd_lernen.py` | Lerner und Messung |
| `ggd_vorrechnung.py` | rechnet das Raster, schreibt Netze und Tabellen |
| `ggd_evaluation.py` | Kennzahlen und Verdikt-Texte |
| `ggd_visualization.py` | Plotly-Abbildungen |
| `ggd_presets.py` | Permalink und Schnellstart |
| `ggd_constants.py` | Raster, feste Annahmen, Presets |
| `ggd_layout.py` | fester Kopf |
| `rw_rng.py` | Zufallsquelle (SplitMix64), in der Reihe gemeinsam |
| `modul_frisch.py` | Module nach einem Update neu laden |
| `ggd_netze.npz`, `ggd_tabellen.json` | vorgerechnete Netze und Messwerte |
| `tests/` | siehe Verifikation |

## Bewusst nicht umgesetzt

* Gezieltes Ausprobieren und Advantage(λ) wie bei Bakker; hier geht man von selbst, das Ausprobieren ist einfach.
* Wechselnde Abstände innerhalb einer Welt, weitere Welten, andere Netze wie LSTM.

## Literatur

* M. Hausknecht, P. Stone: Deep Recurrent Q-Learning for Partially Observable MDPs, https://arxiv.org/abs/1507.06527. Ein gelerntes Gedächtnis in einem Q-Netz. Auf Atari-Spielen fanden sie bei gleich langer Vorgeschichte keinen systematischen Vorteil gegenüber gestapelten Bildern.
* B. Bakker: Reinforcement Learning with Long Short-Term Memory, NeurIPS 2001. Ein T-Labyrinth, in dem das Gehen mitgelernt wird; dort wurden gezieltes Ausprobieren und ein anderer Lerner (Advantage(λ)) verwendet.

## Lokal ausführen

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -q
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
