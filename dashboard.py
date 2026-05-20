"""
Dashboard Web Interaktif — Analisis Sentimen Gojek vs Grab
Jalankan: python dashboard.py  →  buka http://127.0.0.1:8050
"""

import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import pandas as pd
import numpy as np
from collections import Counter
import re
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, callback
import warnings
warnings.filterwarnings("ignore")

# ─── LOAD & PREP DATA ─────────────────────────────────────────────────────────
print("Memuat data...")
df = pd.read_csv(r"d:\grabgojek\output\data_bersih.csv")
df["tanggal"] = pd.to_datetime(df["tanggal"], errors="coerce")
df["bulan"]   = df["tanggal"].dt.to_period("M").astype(str)

# Hitung statistik global sekali saja
summary   = df.groupby(["app","sentimen"]).size().unstack(fill_value=0)
pct       = summary.div(summary.sum(axis=1), axis=0).mul(100).round(1)
rating_st = df.groupby("app")["rating"].agg(["mean","median","std"]).round(2)

APPS   = ["Gojek","Grab"]
COLORS = {"Gojek":"#00aa13","Grab":"#00b14f",
          "Positif":"#4ecca3","Netral":"#f0a500","Negatif":"#e05c5c"}

DARK   = "#0d1117"
PANEL  = "#161b22"
BORDER = "#30363d"
TEXT   = "#e6edf3"
MUTED  = "#8b949e"

# ─── HELPERS ──────────────────────────────────────────────────────────────────
def layout_base(title=""):
    return dict(
        paper_bgcolor=PANEL, plot_bgcolor=DARK,
        font=dict(color=TEXT, family="Inter, sans-serif"),
        title=dict(text=title, font=dict(size=15, color=TEXT), x=0.5),
        margin=dict(l=40, r=30, t=50, b=40),
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
    )

def make_kpi(label, value, sub=""):
    return html.Div([
        html.P(label, style={"color": MUTED, "fontSize":"13px","margin":"0","letterSpacing":"1px"}),
        html.H2(value, style={"color": TEXT, "fontSize":"32px","margin":"6px 0 2px","fontWeight":"700"}),
        html.P(sub,   style={"color": MUTED, "fontSize":"12px","margin":"0"}),
    ], style={
        "background": PANEL, "border": f"1px solid {BORDER}",
        "borderRadius":"12px","padding":"20px 24px",
        "flex":"1","minWidth":"180px",
    })

# ─── FIGURES ──────────────────────────────────────────────────────────────────

def fig_rating_dist(app_filter):
    subset = df if app_filter == "Semua" else df[df["app"] == app_filter]
    dist   = subset.groupby(["app","rating"]).size().unstack(fill_value=0)
    fig    = go.Figure()
    for app in [a for a in APPS if a in dist.index]:
        fig.add_trace(go.Bar(
            name=app, x=[f"★{i}" for i in range(1,6)],
            y=[dist.loc[app].get(i,0) for i in range(1,6)],
            marker_color=COLORS[app], opacity=0.88,
            hovertemplate="%{x}: <b>%{y:,}</b><extra></extra>",
        ))
    fig.update_layout(**layout_base("Distribusi Rating"),
                      barmode="group", legend=dict(bgcolor=PANEL, bordercolor=BORDER))
    return fig

def fig_avg_rating():
    means = [rating_st.loc[a,"mean"] if a in rating_st.index else 0 for a in APPS]
    fig   = go.Figure(go.Bar(
        x=APPS, y=means,
        marker_color=[COLORS[a] for a in APPS],
        text=[f"★ {v:.2f}" for v in means],
        textposition="outside", opacity=0.88,
        hovertemplate="%{x}: <b>%{y:.2f}</b><extra></extra>",
    ))
    fig.update_layout(**layout_base("Rata-rata Rating"), yaxis_range=[0,5.5])
    return fig

def fig_sentimen_pie(app):
    order  = ["Positif","Netral","Negatif"]
    colors = [COLORS[s] for s in order]
    vals   = [pct.loc[app].get(s,0) if app in pct.index else 0 for s in order]
    fig    = go.Figure(go.Pie(
        labels=order, values=vals, hole=0.45,
        marker=dict(colors=colors, line=dict(color=DARK, width=2)),
        textinfo="label+percent",
        hovertemplate="%{label}: <b>%{value:.1f}%</b><extra></extra>",
    ))
    fig.update_layout(**layout_base(f"Sentimen — {app}"),
                      showlegend=False,
                      annotations=[dict(text=app, x=0.5, y=0.5,
                                        font_size=16, showarrow=False,
                                        font_color=TEXT)])
    return fig

def fig_sentimen_stacked():
    order  = ["Positif","Netral","Negatif"]
    fig    = go.Figure()
    for s in order:
        fig.add_trace(go.Bar(
            name=s, x=APPS,
            y=[pct.loc[a].get(s,0) if a in pct.index else 0 for a in APPS],
            marker_color=COLORS[s], opacity=0.88,
            hovertemplate=f"{s}: <b>%{{y:.1f}}%</b><extra></extra>",
        ))
    fig.update_layout(**layout_base("Perbandingan Sentimen (%)"),
                      barmode="stack", yaxis_range=[0,105],
                      legend=dict(bgcolor=PANEL, bordercolor=BORDER))
    return fig

def fig_tren(sentimen_filter):
    sub = df.dropna(subset=["tanggal"])
    if sentimen_filter != "Semua":
        sub = sub[sub["sentimen"] == sentimen_filter]
    tren = (sub.groupby(["bulan","app"])["rating"]
            .mean().unstack().sort_index().tail(24).dropna(how="all"))
    fig  = go.Figure()
    fill_colors = {"Gojek": "rgba(0,170,19,0.12)", "Grab": "rgba(0,177,79,0.12)"}
    for a in [a for a in APPS if a in tren.columns]:
        y_vals = tren[a].fillna(method="ffill").tolist()
        fig.add_trace(go.Scatter(
            x=tren.index.tolist(), y=y_vals,
            name=a, mode="lines+markers",
            line=dict(color=COLORS[a], width=2.5),
            marker=dict(size=6),
            fill="tonexty" if a == "Grab" else "none",
            fillcolor=fill_colors[a],
            hovertemplate="%{x}: <b>%{y:.2f}</b><extra></extra>",
        ))
    fig.add_hline(y=3, line_dash="dash", line_color=MUTED,
                  annotation_text="Rating Tengah (3)", annotation_font_color=MUTED)
    fig.update_layout(**layout_base("Tren Rating Bulanan (24 Bulan Terakhir)"),
                      yaxis=dict(range=[1, 5.5], gridcolor=BORDER, zerolinecolor=BORDER),
                      legend=dict(bgcolor=PANEL, bordercolor=BORDER),
                      xaxis_tickangle=-30)
    return fig

def fig_keluhan(app):
    KATA_NEGATIF = {
        "lambat","lama","mahal","boros","rugi","buruk","jelek","kecewa","gagal",
        "error","bug","crash","hang","lemot","parah","susah","ribet","bingung",
        "nyebelin","kesal","jengkel","hilang","kurang","mengecewakan","jahat",
        "nakal","menipu","bohong","tipu","curang","terlalu","lelet","batal",
        "batalkan","batalin","masalah","gangguan","nunggu","tunggu","delay",
        "telat","terlambat","cancel","refund","komplain","keluhan",
    }
    # Re-tokenize ringan dari ulasan_bersih jika ada, fallback ke dummy
    # Karena data_bersih.csv tidak simpan tokens, kita pakai proxy: cari kata di kolom sentimen negatif
    # → baca ulang gojek/grab mentah hanya kolom content untuk menghitung kata
    # Untuk efisiensi, kita hitung dari file bersih yang sudah ada dengan trick regex
    neg_df = df[df["app"] == app]
    # load ulasan asli sesuai app
    if app == "Gojek":
        src = pd.read_csv(r"d:\grabgojek\gojek.csv",
                          usecols=["content","score"], nrows=150_000,
                          on_bad_lines="skip", engine="python",
                          encoding="utf-8", encoding_errors="replace")
        src = src.rename(columns={"content":"ulasan","score":"rating"})
    else:
        src = pd.read_csv(r"d:\grabgojek\ulasan_com.grabtaxi.passenger (1).csv",
                          usecols=["Ulasan","Rating"],
                          on_bad_lines="skip", engine="python",
                          encoding="utf-8", encoding_errors="replace")
        src = src.rename(columns={"Ulasan":"ulasan","Rating":"rating"})

    src["rating"] = pd.to_numeric(src["rating"], errors="coerce")
    neg = src[src["rating"] <= 2]["ulasan"].dropna()

    counter = Counter()
    for teks in neg:
        teks = re.sub(r"[^a-z\s]", " ", str(teks).lower())
        for word in teks.split():
            if word in KATA_NEGATIF:
                counter[word] += 1

    top10 = counter.most_common(10)
    if not top10:
        return go.Figure().update_layout(**layout_base(f"Keluhan — {app}"))

    words, counts = zip(*top10)
    fig = go.Figure(go.Bar(
        x=list(counts), y=list(words),
        orientation="h", marker_color=COLORS["Negatif"],
        opacity=0.88,
        hovertemplate="%{y}: <b>%{x:,}</b><extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(**layout_base(f"Top 10 Keluhan — {app}"),
                      xaxis_title="Frekuensi")
    return fig

def fig_positif():
    KATA_POSITIF = {
        "bagus","baik","mantap","keren","oke","ok","lancar","cepat","murah",
        "hemat","puas","nyaman","mudah","praktis","enak","ramah","jelas","aman",
        "terpercaya","recommended","suka","senang","helpful","best","good",
        "great","amazing","love","worth","memuaskan","terbaik","terjangkau",
        "efisien","responsif","beres","berhasil",
    }
    fig = go.Figure()
    for app in APPS:
        if app == "Gojek":
            src = pd.read_csv(r"d:\grabgojek\gojek.csv",
                              usecols=["content","score"], nrows=150_000,
                              on_bad_lines="skip", engine="python",
                              encoding="utf-8", encoding_errors="replace")
            src = src.rename(columns={"content":"ulasan","score":"rating"})
        else:
            src = pd.read_csv(r"d:\grabgojek\ulasan_com.grabtaxi.passenger (1).csv",
                              usecols=["Ulasan","Rating"],
                              on_bad_lines="skip", engine="python",
                              encoding="utf-8", encoding_errors="replace")
            src = src.rename(columns={"Ulasan":"ulasan","Rating":"rating"})
        src["rating"] = pd.to_numeric(src["rating"], errors="coerce")
        pos  = src[src["rating"] >= 4]["ulasan"].dropna()
        counter = Counter()
        for teks in pos:
            teks = re.sub(r"[^a-z\s]", " ", str(teks).lower())
            for word in teks.split():
                if word in KATA_POSITIF:
                    counter[word] += 1
        top10 = counter.most_common(10)
        if top10:
            words, counts = zip(*top10)
            fig.add_trace(go.Bar(
                name=app, x=list(words), y=list(counts),
                marker_color=COLORS[app], opacity=0.88,
                hovertemplate="%{x}: <b>%{y:,}</b><extra></extra>",
            ))
    fig.update_layout(**layout_base("Top 10 Kata Positif (per App)"),
                      barmode="group",
                      legend=dict(bgcolor=PANEL, bordercolor=BORDER))
    return fig

# ─── KPI VALUES ───────────────────────────────────────────────────────────────
n_gojek    = int(summary.loc["Gojek"].sum()) if "Gojek" in summary.index else 0
n_grab     = int(summary.loc["Grab"].sum())  if "Grab"  in summary.index else 0
mean_gojek = rating_st.loc["Gojek","mean"] if "Gojek" in rating_st.index else 0
mean_grab  = rating_st.loc["Grab","mean"]  if "Grab"  in rating_st.index else 0
pos_gojek  = pct.loc["Gojek","Positif"] if "Gojek" in pct.index else 0
pos_grab   = pct.loc["Grab","Positif"]  if "Grab"  in pct.index else 0

# ─── APP LAYOUT ───────────────────────────────────────────────────────────────
app = dash.Dash(__name__, title="Gojek vs Grab — Dashboard")
app.layout = html.Div(style={
    "backgroundColor": DARK, "minHeight":"100vh",
    "fontFamily":"Inter, sans-serif", "color": TEXT, "padding":"24px 32px",
}, children=[

    # Header
    html.Div([
        html.H1("Analisis Sentimen Ulasan Pengguna",
                style={"margin":"0","fontSize":"26px","fontWeight":"700"}),
        html.P("Gojek vs Grab — Google Play Store | 238,479 ulasan",
               style={"color": MUTED,"margin":"4px 0 0","fontSize":"14px"}),
    ], style={"marginBottom":"28px"}),

    # KPI Cards
    html.Div([
        make_kpi("TOTAL ULASAN GOJEK", f"{n_gojek:,}", f"★ {mean_gojek:.2f} rata-rata"),
        make_kpi("TOTAL ULASAN GRAB",  f"{n_grab:,}",  f"★ {mean_grab:.2f} rata-rata"),
        make_kpi("SENTIMEN POSITIF GOJEK", f"{pos_gojek:.1f}%", "dari total ulasan"),
        make_kpi("SENTIMEN POSITIF GRAB",  f"{pos_grab:.1f}%",  "dari total ulasan"),
    ], style={"display":"flex","gap":"16px","flexWrap":"wrap","marginBottom":"24px"}),

    # Filter bar
    html.Div([
        html.Div([
            html.Label("Filter App", style={"color":MUTED,"fontSize":"12px","marginBottom":"6px","display":"block"}),
            dcc.Dropdown(
                id="filter-app",
                options=[{"label":"Semua","value":"Semua"},
                         {"label":"Gojek","value":"Gojek"},
                         {"label":"Grab","value":"Grab"}],
                value="Semua", clearable=False,
                style={"backgroundColor":PANEL,"color":DARK,"border":f"1px solid {BORDER}"},
            ),
        ], style={"width":"180px"}),
        html.Div([
            html.Label("Filter Sentimen (Tren)", style={"color":MUTED,"fontSize":"12px","marginBottom":"6px","display":"block"}),
            dcc.Dropdown(
                id="filter-sentimen",
                options=[{"label":"Semua","value":"Semua"},
                         {"label":"Positif","value":"Positif"},
                         {"label":"Netral","value":"Netral"},
                         {"label":"Negatif","value":"Negatif"}],
                value="Semua", clearable=False,
                style={"backgroundColor":PANEL,"color":DARK,"border":f"1px solid {BORDER}"},
            ),
        ], style={"width":"220px"}),
    ], style={"display":"flex","gap":"16px","marginBottom":"24px","alignItems":"flex-end"}),

    # Row 1: Distribusi Rating + Rata-rata Rating
    html.Div([
        html.Div(dcc.Graph(id="chart-dist",  config={"displayModeBar":False}),
                 style={"flex":"2","background":PANEL,"borderRadius":"12px","border":f"1px solid {BORDER}"}),
        html.Div(dcc.Graph(id="chart-avg",   config={"displayModeBar":False}),
                 style={"flex":"1","background":PANEL,"borderRadius":"12px","border":f"1px solid {BORDER}"}),
    ], style={"display":"flex","gap":"16px","marginBottom":"16px"}),

    # Row 2: Pie Gojek + Pie Grab + Stacked
    html.Div([
        html.Div(dcc.Graph(id="pie-gojek",   config={"displayModeBar":False}),
                 style={"flex":"1","background":PANEL,"borderRadius":"12px","border":f"1px solid {BORDER}"}),
        html.Div(dcc.Graph(id="pie-grab",    config={"displayModeBar":False}),
                 style={"flex":"1","background":PANEL,"borderRadius":"12px","border":f"1px solid {BORDER}"}),
        html.Div(dcc.Graph(id="chart-stack", config={"displayModeBar":False}),
                 style={"flex":"1","background":PANEL,"borderRadius":"12px","border":f"1px solid {BORDER}"}),
    ], style={"display":"flex","gap":"16px","marginBottom":"16px"}),

    # Row 3: Tren (full width)
    html.Div(
        dcc.Graph(id="chart-tren", config={"displayModeBar":False}),
        style={"background":PANEL,"borderRadius":"12px","border":f"1px solid {BORDER}","marginBottom":"16px"},
    ),

    # Row 4: Keluhan Gojek + Keluhan Grab + Positif
    html.Div([
        html.Div(dcc.Graph(id="chart-keluhan-gojek", config={"displayModeBar":False}),
                 style={"flex":"1","background":PANEL,"borderRadius":"12px","border":f"1px solid {BORDER}"}),
        html.Div(dcc.Graph(id="chart-keluhan-grab",  config={"displayModeBar":False}),
                 style={"flex":"1","background":PANEL,"borderRadius":"12px","border":f"1px solid {BORDER}"}),
        html.Div(dcc.Graph(id="chart-positif",       config={"displayModeBar":False}),
                 style={"flex":"1","background":PANEL,"borderRadius":"12px","border":f"1px solid {BORDER}"}),
    ], style={"display":"flex","gap":"16px","marginBottom":"16px"}),

    # Footer
    html.P("Data: Google Play Store  |  Preprocessing: Outlier Removal → Text Cleaning → Tokenisasi → Stopword Removal → Stemming (PySastrawi)  |  Sentimen: Rating 1-2=Negatif, 3=Netral, 4-5=Positif",
           style={"color":MUTED,"fontSize":"11px","textAlign":"center","marginTop":"8px"}),
])

# ─── CALLBACKS ────────────────────────────────────────────────────────────────
@app.callback(
    Output("chart-dist",  "figure"),
    Output("chart-avg",   "figure"),
    Output("pie-gojek",   "figure"),
    Output("pie-grab",    "figure"),
    Output("chart-stack", "figure"),
    Input("filter-app",   "value"),
)
def update_top(app_filter):
    return (
        fig_rating_dist(app_filter),
        fig_avg_rating(),
        fig_sentimen_pie("Gojek"),
        fig_sentimen_pie("Grab"),
        fig_sentimen_stacked(),
    )

@app.callback(
    Output("chart-tren", "figure"),
    Input("filter-sentimen", "value"),
)
def update_tren(sentimen_filter):
    return fig_tren(sentimen_filter)

@app.callback(
    Output("chart-keluhan-gojek", "figure"),
    Output("chart-keluhan-grab",  "figure"),
    Output("chart-positif",       "figure"),
    Input("filter-app", "value"),
)
def update_bottom(_):
    return fig_keluhan("Gojek"), fig_keluhan("Grab"), fig_positif()

# ─── RUN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\nDashboard berjalan di  http://127.0.0.1:8050")
    print("Tekan Ctrl+C untuk berhenti.\n")
    app.run(debug=False, host="127.0.0.1", port=8050)
