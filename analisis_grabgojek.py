"""
Analisis Sentimen Ulasan Pengguna: Gojek vs Grab
Pipeline: Load → Clean → Process → Sentiment → Insight
"""

# ─── 1. IMPORT LIBRARY ────────────────────────────────────────────────────────
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from collections import Counter
import re
import warnings
import os

warnings.filterwarnings("ignore")

# Cek dan install jika belum ada
try:
    from wordcloud import WordCloud
    HAS_WORDCLOUD = True
except ImportError:
    HAS_WORDCLOUD = False
    print("[INFO] wordcloud tidak terinstall. WordCloud dilewati.")

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
_stemmer = StemmerFactory().create_stemmer()

plt.rcParams.update({
    "figure.facecolor": "#1a1a2e",
    "axes.facecolor": "#16213e",
    "axes.edgecolor": "#4ecca3",
    "axes.labelcolor": "white",
    "xtick.color": "white",
    "ytick.color": "white",
    "text.color": "white",
    "font.family": "DejaVu Sans",
    "grid.color": "#2d4a6e",
    "grid.alpha": 0.5,
})

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("  ANALISIS SENTIMEN GOJEK vs GRAB")
print("=" * 60)


# ─── 2. LOAD DATA ─────────────────────────────────────────────────────────────
print("\n[1/6] Memuat data...")

# Gojek ~490MB — baca dengan nrows langsung
MAX_ROWS = 150_000
gojek_raw = pd.read_csv(
    r"d:\grabgojek\gojek.csv",
    usecols=["content", "score", "at", "thumbsUpCount"],
    nrows=MAX_ROWS,
    on_bad_lines="skip",
    encoding="utf-8",
    encoding_errors="replace",
    engine="python",
)
gojek_raw = gojek_raw.rename(columns={
    "content": "ulasan",
    "score": "rating",
    "at": "tanggal",
    "thumbsUpCount": "likes",
})
gojek_raw["app"] = "Gojek"

grab_raw = pd.read_csv(
    r"d:\grabgojek\ulasan_com.grabtaxi.passenger (1).csv",
    usecols=["Ulasan", "Rating", "Tanggal", "Likes"],
    low_memory=False,
)
grab_raw = grab_raw.rename(columns={
    "Ulasan": "ulasan",
    "Rating": "rating",
    "Tanggal": "tanggal",
    "Likes": "likes",
})
grab_raw["app"] = "Grab"

df_raw = pd.concat([gojek_raw, grab_raw], ignore_index=True)
print(f"  Gojek : {len(gojek_raw):,} ulasan")
print(f"  Grab  : {len(grab_raw):,} ulasan")
print(f"  Total : {len(df_raw):,} ulasan")


# ─── 3. CLEANING & OUTLIER REMOVAL ───────────────────────────────────────────
print("\n[2/6] Membersihkan data & menghapus outlier...")

df = df_raw.copy()

# Tipe data
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df["likes"] = pd.to_numeric(df["likes"], errors="coerce").fillna(0).astype(int)
df["tanggal"] = pd.to_datetime(df["tanggal"], errors="coerce")

# Hapus baris kritis yang kosong
before = len(df)
df = df.dropna(subset=["ulasan", "rating"])
df = df[df["ulasan"].str.strip().str.len() > 0]

# Outlier: rating harus 1–5
df = df[df["rating"].between(1, 5)]
df["rating"] = df["rating"].astype(int)

# Outlier: hapus ulasan ekstrem sangat pendek (<3 karakter) atau sangat panjang (>2000)
df = df[df["ulasan"].str.len().between(3, 2000)]

after = len(df)
print(f"  Baris dihapus (outlier/null): {before - after:,}")
print(f"  Data bersih: {after:,} ulasan")


# ─── 4. STOPWORD & TEXT PROCESSING ───────────────────────────────────────────
print("\n[3/6] Memproses teks (tokenisasi & stopword removal)...")

STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan",
    "adalah", "ada", "tidak", "bisa", "saya", "aku", "kamu", "kami",
    "mereka", "dia", "nya", "ya", "juga", "sudah", "atau", "tapi",
    "sangat", "banget", "sekali", "lebih", "paling", "seperti", "jadi",
    "kalau", "karena", 'lagi', "aja", "nih", "sih", "deh", "dong",
    "lah", "kan", "mah", "kok", "wah", "eh", "oh", "ah", "hah",
    "apk", "app", "aplikasi", "grab", "gojek", "google", "play", "store",
    "update", "versi", "pengguna", "user", "bintang", "rating",
    "pake", "pakai", "make", "buat", "terus", "udah", "udh", "gak",
    "ngga", "nggak", "ga", "g", "yg", "dgn", "dr", "utk", "krn",
    "tp", "tdk", "blm", "sdh", "lg", "nih", "klo", "klu", "kalau",
    "karna", "emg", "emang", "padahal", "meski", "walau", "namun",
    "pada", "dalam", "akan", "telah", "belum", "bagi", "atas", "bawah",
    "setelah", "sebelum", "waktu", "saat", "ketika", "hingga", "sampai",
    "mau", "mana", "siapa", "apa", "bagaimana", "kenapa", "kapan",
    "hal", "cara", "kali", "kali", "satu", "dua", "tiga", "banyak",
    "baik", "baiknya", "coba", "tolong", "mohon",
}

def bersihkan_teks(teks):
    teks = str(teks).lower()
    teks = re.sub(r"http\S+|www\.\S+", " ", teks)
    teks = re.sub(r"[^a-z\s]", " ", teks)
    teks = re.sub(r"\s+", " ", teks).strip()
    return teks

def tokenisasi(teks):
    tokens = teks.split()
    tokens = [t for t in tokens if t not in STOPWORDS_ID and len(t) > 2]
    tokens = [_stemmer.stem(t) for t in tokens]
    tokens = [t for t in tokens if t not in STOPWORDS_ID and len(t) > 2]
    return tokens

df["ulasan_bersih"] = df["ulasan"].apply(bersihkan_teks)
df["tokens"] = df["ulasan_bersih"].apply(tokenisasi)
df["jumlah_kata"] = df["tokens"].apply(len)

print(f"  Rata-rata kata per ulasan (setelah cleaning): {df['jumlah_kata'].mean():.1f}")


# ─── 5. KATEGORISASI SENTIMEN ─────────────────────────────────────────────────
print("\n[4/6] Mengkategorikan sentimen...")

def kategorikan_sentimen(rating):
    if rating <= 2:
        return "Negatif"
    elif rating == 3:
        return "Netral"
    else:
        return "Positif"

df["sentimen"] = df["rating"].apply(kategorikan_sentimen)

# Summary per app
summary = df.groupby(["app", "sentimen"]).size().unstack(fill_value=0)
pct = summary.div(summary.sum(axis=1), axis=0).mul(100).round(1)

print("\n  Distribusi Sentimen (%):")
print(pct.to_string())

rata2 = df.groupby("app")["rating"].agg(["mean", "median", "std"]).round(2)
rata2.columns = ["Rata-rata", "Median", "Std Dev"]
print("\n  Statistik Rating:")
print(rata2.to_string())


# ─── 6. ANALISIS KATA KELUHAN ─────────────────────────────────────────────────
print("\n[5/6] Mengidentifikasi kata keluhan dominan...")

# Kata positif & negatif sederhana
KATA_POSITIF = {
    "bagus", "baik", "mantap", "keren", "oke", "ok", "lancar", "cepat",
    "murah", "hemat", "puas", "nyaman", "mudah", "praktis", "enak",
    "ramah", "jelas", "aman", "terpercaya", "recommended", "suka",
    "senang", "terima kasih", "terimakasih", "makasih", "helpful",
    "best", "good", "great", "amazing", "love", "worth", "memuaskan",
    "terbaik", "terjangkau", "efisien", "responsif", "beres", "berhasil",
}

KATA_NEGATIF = {
    "lambat", "lama", "mahal", "boros", "rugi", "buruk", "jelek",
    "kecewa", "gagal", "error", "bug", "crash", "hang", "lemot",
    "parah", "susah", "ribet", "bingung", "nyebelin", "kesal", "jengkel",
    "hilang", "kurang", "mengecewakan", "jahat", "nakal", "menipu",
    "bohong", "tipu", "curang", "terlalu", "lelet", "batal", "batalkan",
    "batalin", "masalah", "gangguan", "tidak bisa", "tidak mau",
    "tidak jelas", "tidak responsif", "nunggu", "tunggu", "delay",
    "telat", "terlambat", "cancel", "refund", "komplain", "keluhan",
}

def hitung_topik(tokens_series, kata_kunci):
    semua_token = [t for tokens in tokens_series for t in tokens if t in kata_kunci]
    return Counter(semua_token)

keluhan_per_app = {}
for app in ["Gojek", "Grab"]:
    sub_neg = df[(df["app"] == app) & (df["sentimen"] == "Negatif")]
    top_keluhan = hitung_topik(sub_neg["tokens"], KATA_NEGATIF)
    keluhan_per_app[app] = top_keluhan.most_common(3)
    print(f"\n  Top 10 kata keluhan [{app}]:")
    for kata, n in top_keluhan.most_common(10):
        print(f"    {kata:<20} {n:>6,}x")


# ─── 7. VISUALISASI & INSIGHT ─────────────────────────────────────────────────
print("\n[6/6] Membuat visualisasi...")

WARNA = {
    "Gojek": "#00aa13",
    "Grab": "#00b14f",
    "Positif": "#4ecca3",
    "Netral": "#f0a500",
    "Negatif": "#e05c5c",
}

fig = plt.figure(figsize=(22, 26), facecolor="#0d1117")
fig.suptitle(
    "Analisis Sentimen Ulasan Pengguna\nGojek vs Grab — Google Play Store",
    fontsize=22, fontweight="bold", color="white", y=0.98
)

gs = fig.add_gridspec(4, 3, hspace=0.55, wspace=0.4)


# ── Plot 1: Distribusi Rating (Bar) ───────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :2])
rating_dist = df.groupby(["app", "rating"]).size().unstack(fill_value=0)
x = np.arange(5)
w = 0.35
bars1 = ax1.bar(x - w/2, rating_dist.loc["Gojek"], width=w, color="#00aa13", label="Gojek", alpha=0.85)
bars2 = ax1.bar(x + w/2, rating_dist.loc["Grab"],  width=w, color="#00b14f", label="Grab",  alpha=0.85, hatch="//")
ax1.set_xticks(x)
ax1.set_xticklabels(["★1", "★2", "★3", "★4", "★5"], fontsize=13)
ax1.set_title("Distribusi Rating (1–5 Bintang)", fontsize=14, fontweight="bold", pad=10)
ax1.set_ylabel("Jumlah Ulasan")
ax1.legend(fontsize=11)
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1000:.0f}K" if v >= 1000 else str(int(v))))
for bar in [*bars1, *bars2]:
    h = bar.get_height()
    if h > 0:
        ax1.text(bar.get_x() + bar.get_width()/2, h + h*0.02,
                 f"{h/1000:.1f}K" if h >= 1000 else str(int(h)),
                 ha="center", va="bottom", fontsize=8, color="white")
ax1.grid(axis="y", alpha=0.4)


# ── Plot 2: Rata-rata Rating (Gauge style) ────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
apps_list = ["Gojek", "Grab"]
means = [df[df["app"] == a]["rating"].mean() for a in apps_list]
colors = ["#00aa13", "#00b14f"]
bars = ax2.barh(apps_list, means, color=colors, alpha=0.85, height=0.5)
ax2.set_xlim(0, 5)
ax2.axvline(x=3, color="gray", linestyle="--", alpha=0.5, label="Tengah")
for i, (bar, val) in enumerate(zip(bars, means)):
    ax2.text(val + 0.05, bar.get_y() + bar.get_height()/2,
             f"★ {val:.2f}", va="center", fontsize=13, fontweight="bold", color="white")
ax2.set_title("Rata-rata Rating", fontsize=14, fontweight="bold", pad=10)
ax2.set_xlabel("Nilai (maks 5)")
ax2.grid(axis="x", alpha=0.4)


# ── Plot 3 & 4: Pie sentimen ──────────────────────────────────────────────────
sentimen_order = ["Positif", "Netral", "Negatif"]
pie_colors = [WARNA["Positif"], WARNA["Netral"], WARNA["Negatif"]]

for idx, app in enumerate(["Gojek", "Grab"]):
    ax = fig.add_subplot(gs[1, idx])
    sub = df[df["app"] == app]["sentimen"].value_counts()
    vals = [sub.get(s, 0) for s in sentimen_order]
    total = sum(vals)
    pct_vals = [v/total*100 for v in vals]
    wedges, texts, autotexts = ax.pie(
        vals, labels=None, colors=pie_colors,
        autopct="%1.1f%%", startangle=140,
        wedgeprops=dict(edgecolor="#0d1117", linewidth=2),
        pctdistance=0.75,
    )
    for at in autotexts:
        at.set_fontsize(11)
        at.set_color("white")
        at.set_fontweight("bold")
    ax.set_title(f"Distribusi Sentimen\n{app}", fontsize=13, fontweight="bold")
    legend_labels = [f"{s} ({v/total*100:.1f}%)" for s, v in zip(sentimen_order, vals)]
    ax.legend(wedges, legend_labels, loc="lower center",
              bbox_to_anchor=(0.5, -0.18), ncol=1, fontsize=9,
              facecolor="#16213e", edgecolor="#4ecca3", labelcolor="white")


# ── Plot 5: Sentimen stacked % ────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 2])
pct_stacked = pct.reindex(columns=["Positif", "Netral", "Negatif"], fill_value=0)
bottom = np.zeros(len(pct_stacked))
for s, c in zip(["Positif", "Netral", "Negatif"], pie_colors):
    vals = pct_stacked[s].values
    bars = ax5.bar(pct_stacked.index, vals, bottom=bottom, color=c, label=s,
                   alpha=0.85, edgecolor="#0d1117")
    for i, (bar, v) in enumerate(zip(bars, vals)):
        if v > 3:
            ax5.text(bar.get_x() + bar.get_width()/2,
                     bottom[i] + v/2, f"{v:.1f}%",
                     ha="center", va="center", fontsize=10, fontweight="bold", color="white")
    bottom += vals
ax5.set_ylim(0, 105)
ax5.set_title("Perbandingan\nSentimen (%)", fontsize=13, fontweight="bold")
ax5.set_ylabel("Persentase (%)")
ax5.legend(loc="upper right", fontsize=9, facecolor="#16213e",
           edgecolor="#4ecca3", labelcolor="white")
ax5.grid(axis="y", alpha=0.4)


# ── Plot 6 & 7: Top 10 Kata Keluhan ──────────────────────────────────────────
for idx, app in enumerate(["Gojek", "Grab"]):
    ax = fig.add_subplot(gs[2, idx])
    sub_neg = df[(df["app"] == app) & (df["sentimen"] == "Negatif")]
    top_k = hitung_topik(sub_neg["tokens"], KATA_NEGATIF).most_common(10)
    if top_k:
        words, counts = zip(*top_k)
        y_pos = range(len(words))
        cmap = plt.cm.RdYlGn_r(np.linspace(0.1, 0.7, len(words)))
        bars = ax.barh(list(y_pos), counts, color=cmap, alpha=0.85)
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(words, fontsize=10)
        ax.invert_yaxis()
        for bar, cnt in zip(bars, counts):
            ax.text(bar.get_width() + max(counts)*0.01, bar.get_y() + bar.get_height()/2,
                    f"{cnt:,}", va="center", fontsize=9, color="white")
        ax.set_title(f"Top 10 Kata Keluhan\n{app}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Frekuensi")
        ax.grid(axis="x", alpha=0.4)
    else:
        ax.text(0.5, 0.5, "Data tidak cukup", ha="center", va="center",
                transform=ax.transAxes, fontsize=12, color="gray")
        ax.set_title(f"Top 10 Kata Keluhan\n{app}", fontsize=13, fontweight="bold")


# ── Plot 8: Top 10 Kata Positif (gabungan) ───────────────────────────────────
ax8 = fig.add_subplot(gs[2, 2])
sub_pos = df[df["sentimen"] == "Positif"]
top_pos = hitung_topik(sub_pos["tokens"], KATA_POSITIF).most_common(10)
if top_pos:
    words_p, counts_p = zip(*top_pos)
    y_pos = range(len(words_p))
    cmap_p = plt.cm.YlGn(np.linspace(0.4, 0.9, len(words_p)))
    bars = ax8.barh(list(y_pos), counts_p, color=cmap_p, alpha=0.85)
    ax8.set_yticks(list(y_pos))
    ax8.set_yticklabels(words_p, fontsize=10)
    ax8.invert_yaxis()
    for bar, cnt in zip(bars, counts_p):
        ax8.text(bar.get_width() + max(counts_p)*0.01, bar.get_y() + bar.get_height()/2,
                 f"{cnt:,}", va="center", fontsize=9, color="white")
    ax8.set_title("Top 10 Kata Positif\n(Gabungan)", fontsize=13, fontweight="bold")
    ax8.set_xlabel("Frekuensi")
    ax8.grid(axis="x", alpha=0.4)


# ── Plot 9: Tren Rata-rata Rating Bulanan ────────────────────────────────────
ax9 = fig.add_subplot(gs[3, :])
df_tren = df.dropna(subset=["tanggal"]).copy()
df_tren["bulan"] = df_tren["tanggal"].dt.to_period("M")
tren = (
    df_tren.groupby(["bulan", "app"])["rating"]
    .mean()
    .unstack()
    .sort_index()
    .tail(24)
)
tren.index = tren.index.astype(str)

for app, color in [("Gojek", "#00aa13"), ("Grab", "#00b14f")]:
    if app in tren.columns:
        ax9.plot(tren.index, tren[app], marker="o", color=color,
                 linewidth=2.5, markersize=5, label=app, alpha=0.9)
        ax9.fill_between(tren.index, tren[app], alpha=0.1, color=color)

ax9.axhline(y=3, color="gray", linestyle="--", alpha=0.5, label="Rating Tengah (3)")
ax9.set_ylim(1, 5.5)
ax9.set_title("Tren Rata-rata Rating Bulanan (24 Bulan Terakhir)", fontsize=14, fontweight="bold")
ax9.set_xlabel("Periode (Bulan)")
ax9.set_ylabel("Rata-rata Rating")
ax9.legend(fontsize=11, facecolor="#16213e", edgecolor="#4ecca3", labelcolor="white")
ax9.grid(alpha=0.4)
tick_step = max(1, len(tren.index) // 12)
ax9.set_xticks(range(0, len(tren.index), tick_step))
ax9.set_xticklabels(
    [tren.index[i] for i in range(0, len(tren.index), tick_step)],
    rotation=30, ha="right", fontsize=9
)

plt.savefig(os.path.join(OUTPUT_DIR, "dashboard_analisis.png"),
            dpi=150, bbox_inches="tight", facecolor="#0d1117")
plt.close()
print("  Dashboard disimpan: output/dashboard_analisis.png")


# ── WordCloud (opsional) ──────────────────────────────────────────────────────
if HAS_WORDCLOUD:
    fig_wc, axes_wc = plt.subplots(1, 2, figsize=(18, 7), facecolor="#0d1117")
    fig_wc.suptitle("WordCloud Ulasan — Gojek vs Grab",
                    fontsize=18, fontweight="bold", color="white")
    for ax, app, bg_color in zip(axes_wc, ["Gojek", "Grab"], ["#0d2d0d", "#0d2d1a"]):
        teks_gabung = " ".join(
            " ".join(tokens) for tokens in df[df["app"] == app]["tokens"]
        )
        wc = WordCloud(
            width=800, height=450, background_color=bg_color,
            colormap="Greens", max_words=120,
            collocations=False,
        ).generate(teks_gabung)
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(app, fontsize=16, fontweight="bold", color="white", pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "wordcloud.png"),
                dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print("  WordCloud disimpan: output/wordcloud.png")


# ─── 8. CETAK INSIGHT LENGKAP ─────────────────────────────────────────────────
# Gunakan rata2 & pct yang sudah dihitung sebelumnya, hindari filter ulang df besar

print("\n" + "=" * 60)
print("  INSIGHT HASIL ANALISIS")
print("=" * 60)

gojek_mean = rata2.loc["Gojek", "Rata-rata"] if "Gojek" in rata2.index else 0
grab_mean  = rata2.loc["Grab",  "Rata-rata"] if "Grab"  in rata2.index else 0
winner_rating = "Gojek" if gojek_mean > grab_mean else "Grab"
selisih = abs(gojek_mean - grab_mean)

print(f"""
[INSIGHT 1 — Perbandingan Rating]
  * Gojek rata-rata rating : {gojek_mean:.2f} / 5
  * Grab  rata-rata rating : {grab_mean:.2f} / 5
  * {winner_rating} unggul dengan selisih {selisih:.2f} poin.
""")

gojek_pct = pct.loc["Gojek"] if "Gojek" in pct.index else pd.Series({"Positif":0,"Netral":0,"Negatif":0})
grab_pct  = pct.loc["Grab"]  if "Grab"  in pct.index else pd.Series({"Positif":0,"Netral":0,"Negatif":0})

print(f"""[INSIGHT 2 — Distribusi Sentimen]
  Gojek  -> Positif: {gojek_pct.get('Positif',0):.1f}% | Netral: {gojek_pct.get('Netral',0):.1f}% | Negatif: {gojek_pct.get('Negatif',0):.1f}%
  Grab   -> Positif: {grab_pct.get('Positif',0):.1f}% | Netral: {grab_pct.get('Netral',0):.1f}% | Negatif: {grab_pct.get('Negatif',0):.1f}%
  * App dengan sentimen positif tertinggi: {'Gojek' if gojek_pct.get('Positif',0) > grab_pct.get('Positif',0) else 'Grab'}
  * App dengan keluhan (negatif) terbanyak: {'Gojek' if gojek_pct.get('Negatif',0) > grab_pct.get('Negatif',0) else 'Grab'}
""")

print("[INSIGHT 3 — Keluhan Dominan (sudah di-stem)]")
for app in ["Gojek", "Grab"]:
    top3 = keluhan_per_app[app]
    keluhan_str = ", ".join([f"'{k}' ({v:,}x)" for k, v in top3]) if top3 else "tidak terdeteksi"
    print(f"  {app}: {keluhan_str}")

n_gojek = summary.loc["Gojek"].sum() if "Gojek" in summary.index else 0
n_grab  = summary.loc["Grab"].sum()  if "Grab"  in summary.index else 0
likes_stats = df[["app","likes"]].groupby("app")["likes"].mean().round(2)

print(f"""
[INSIGHT 4 — Volume & Engagement]
  * Total ulasan Gojek : {n_gojek:,}
  * Total ulasan Grab  : {n_grab:,}
  * Rata-rata likes/ulasan Gojek: {likes_stats.get('Gojek', 0):.2f}
  * Rata-rata likes/ulasan Grab : {likes_stats.get('Grab', 0):.2f}
""")

print("[INSIGHT 5 — Rekomendasi Strategis]")
if gojek_pct.get("Negatif", 0) > grab_pct.get("Negatif", 0):
    print("  * Gojek perlu fokus mengurangi keluhan pengguna.")
else:
    print("  * Grab perlu fokus mengurangi keluhan pengguna.")
print("  * Kedua platform harus memperkuat fitur yang mendapat respons positif.")
print("  * Monitoring sentimen bulanan disarankan untuk deteksi dini isu.")

# Simpan data olahan (hanya kolom ringan)
df[["app","rating","sentimen","jumlah_kata","tanggal","likes"]].to_csv(
    os.path.join(OUTPUT_DIR, "data_bersih.csv"), index=False
)
print(f"\n  Data bersih disimpan: output/data_bersih.csv")
print("\n" + "=" * 60)
print("  SELESAI — semua output tersimpan di folder 'output/'")
print("=" * 60)
