"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import plotly.graph_objects as go

import ggd_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), showlegend=False, plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_spur(spur: dict, k: int):
    """Abstand der Netzzustände (Schild oben gegen unten) über die Schritte einer Runde."""
    D = spur["schritt"][-1]
    farbe = C.COLOR_GELERNT if k == C.GELERNT else C.COLOR_FENSTER
    x = spur["schritt"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x + x[::-1], y=spur["groesst"] + spur["kleinst"][::-1], fill="toself", fillcolor="rgba(128,128,128,0.18)",
                             line=dict(width=0), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=spur["mittel"], mode="lines+markers", line=dict(color=farbe, width=3),
                             hovertemplate="Schritt %{x}: %{y:.2f}<extra></extra>"))
    if k != C.GELERNT and k < D:
        fig.add_vline(x=k + 0.5, line=dict(color=C.COLOR_FENSTER, dash="dash"))
        fig.add_annotation(x=k + 0.5, y=1, yref="paper", text="Schild fällt aus dem Fenster", showarrow=False, xanchor="left", yanchor="bottom",
                           bgcolor="rgba(255,255,255,0.88)", font=dict(color="#333333"))
    fig.update_xaxes(title_text="Schritt der Runde (1 = Schild, letzter = Kreuzung)", range=[0.5, D + 0.5], dtick=1 if D <= 10 else 5)
    fig.update_yaxes(title_text="Unterschied im Netzzustand", rangemode="tozero")
    return _base(fig, 320)


def build_raster(zellen: list[list], d: int, k: int):
    """Raster: je Abstand (Zeile) und Gedächtnis (Spalte) die Zahl der Netze, die das Ziel erreichen; Farbe = Median des Anteils richtiger Antworten."""
    spalten = [C.gedaechtnis_name(x) for x in C.GEDAECHTNIS]
    zeilen = [f"D = {x}" for x in C.ABSTAENDE]
    z = [[c.mitte for c in zeile] for zeile in zellen]
    text = [[f"{c.geloest}/{c.zahl}" for c in zeile] for zeile in zellen]
    hover = [[f"Abstand {c.d}, {C.gedaechtnis_name(c.k)}: Median {100 * c.mitte:.0f} % richtig" for c in zeile] for zeile in zellen]
    fig = go.Figure(go.Heatmap(z=z, x=spalten, y=zeilen, zmin=0.5, zmax=1.0, colorscale=[[0, "#f2e3d5"], [1, "#2F6B65"]], xgap=3, ygap=3,
                               customdata=hover, hovertemplate="%{customdata}<extra></extra>",
                               colorbar=dict(title=dict(text="richtig", side="top"), tickformat=".0%", tickvals=[0.5, 0.75, 1.0])))
    for i, zeile in enumerate(text):
        for j, t in enumerate(zeile):
            fig.add_annotation(x=spalten[j], y=zeilen[i], text=t, showarrow=False, font=dict(color="#ffffff" if z[i][j] > 0.75 else "#333333"))
    i, j = C.ABSTAENDE.index(d), C.GEDAECHTNIS.index(k)
    fig.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5, line=dict(color="#d62728", width=3))
    fig.update_yaxes(autorange="reversed")
    return _base(fig, 340)
