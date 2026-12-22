"""
Streamlit App: Operational Efficiency — Aircraft Turnaround Time Analysis
=========================================================================
Run with:  streamlit run streamlit_app.py
"""

import io
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import sqlite3
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Aircraft Turnaround Analysis",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Theme & Background CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Root font ─────────────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
}

/* ── Deep aviation-sky gradient on the entire app background ─────────── */
.stApp {
    background: linear-gradient(160deg, #0b1120 0%, #0d1e3a 35%, #0a2a52 65%, #0e3060 100%);
    background-attachment: fixed;
}

/* ── Subtle animated cloud/star layer via SVG data URI ───────────────── */
.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    background-image:
        radial-gradient(1px 1px at 10%  15%, rgba(255,255,255,0.55) 0%, transparent 100%),
        radial-gradient(1px 1px at 25%  40%, rgba(255,255,255,0.35) 0%, transparent 100%),
        radial-gradient(1px 1px at 40%  10%, rgba(255,255,255,0.45) 0%, transparent 100%),
        radial-gradient(1px 1px at 55%  70%, rgba(255,255,255,0.30) 0%, transparent 100%),
        radial-gradient(1px 1px at 70%  25%, rgba(255,255,255,0.50) 0%, transparent 100%),
        radial-gradient(1px 1px at 82%  55%, rgba(255,255,255,0.40) 0%, transparent 100%),
        radial-gradient(1px 1px at 90%  80%, rgba(255,255,255,0.30) 0%, transparent 100%),
        radial-gradient(2px 2px at 18%  60%, rgba(255,255,255,0.20) 0%, transparent 100%),
        radial-gradient(2px 2px at 65%  88%, rgba(255,255,255,0.20) 0%, transparent 100%),
        radial-gradient(2px 2px at 95%  12%, rgba(255,255,255,0.25) 0%, transparent 100%);
    pointer-events: none;
    z-index: 0;
}

/* ── Main content area ───────────────────────────────────────────────── */
section[data-testid="stMain"] > div,
.block-container {
    background: transparent !important;
    padding-top: 1.5rem !important;
}

/* ── Sidebar ─────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #060e1e 0%, #091628 60%, #0b1c35 100%) !important;
    border-right: 1px solid rgba(59,130,212,0.3) !important;
}
[data-testid="stSidebar"] * {
    color: #c9d8f0 !important;
}
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stFileUploader label,
[data-testid="stSidebar"] .stMultiSelect label {
    color: #7eb3e8 !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: .04em;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #e8f2ff !important; }
[data-testid="stSidebar"] a  { color: #5ba3f5 !important; }
[data-testid="stSidebar"] hr { border-color: rgba(59,130,212,0.25) !important; }

/* ── Hero banner ─────────────────────────────────────────────────────── */
.hero-banner {
    background: linear-gradient(135deg, rgba(14,48,96,0.85) 0%, rgba(11,30,60,0.9) 100%);
    border: 1px solid rgba(59,130,212,0.4);
    border-radius: 14px;
    padding: 28px 36px 22px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
    box-shadow: 0 8px 32px rgba(0,0,0,0.45);
}
.hero-banner::after {
    content: "✈";
    position: absolute;
    right: 32px; top: 18px;
    font-size: 72px;
    opacity: 0.07;
    pointer-events: none;
}
.hero-banner h1 {
    color: #ffffff !important;
    font-size: 26px !important;
    font-weight: 800 !important;
    margin: 0 0 6px !important;
    line-height: 1.25 !important;
    text-shadow: 0 2px 8px rgba(0,0,0,0.5);
}
.hero-banner p {
    color: #8ab8e8 !important;
    font-size: 13px !important;
    margin: 0 !important;
}
.hero-runway {
    height: 3px;
    background: linear-gradient(90deg, #3b82d4, #5ba3f5, #3b82d4);
    border-radius: 2px;
    margin-top: 18px;
    opacity: 0.7;
}

/* ── Glass cards (wraps sections) ────────────────────────────────────── */
.glass-card {
    background: rgba(13,30,58,0.72);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid rgba(59,130,212,0.25);
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 20px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}

/* ── Metric cards ────────────────────────────────────────────────────── */
[data-testid="metric-container"] {
    background: rgba(11,28,56,0.80) !important;
    border: 1px solid rgba(59,130,212,0.30) !important;
    border-radius: 10px !important;
    padding: 14px 16px !important;
    box-shadow: 0 2px 12px rgba(0,0,0,0.25);
}
[data-testid="metric-container"] label {
    font-size: 11px !important;
    color: #7eb3e8 !important;
    text-transform: uppercase;
    letter-spacing: .04em;
    font-weight: 600 !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 22px !important;
    font-weight: 700 !important;
    color: #e8f4ff !important;
}
[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    color: #5ba3f5 !important;
}

/* ── Section headers ─────────────────────────────────────────────────── */
.section-header {
    border-left: 4px solid #3b82d4;
    padding: 4px 0 4px 12px;
    margin: 8px 0 14px;
    font-weight: 700;
    font-size: 17px;
    color: #e8f4ff;
    background: linear-gradient(90deg, rgba(59,130,212,0.08) 0%, transparent 100%);
    border-radius: 0 6px 6px 0;
}

/* ── Step badge ──────────────────────────────────────────────────────── */
.step-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(135deg, #2563eb, #3b82d4);
    color: white;
    border-radius: 50%;
    width: 24px; height: 24px;
    font-size: 11px; font-weight: 800;
    margin-right: 8px;
    box-shadow: 0 2px 6px rgba(59,130,212,0.5);
    vertical-align: middle;
}

/* ── All headings & text in main area ───────────────────────────────── */
h1, h2, h3, h4, h5, h6 { color: #e8f4ff !important; }
p, li, label, span:not([data-testid]) { color: #c9d8f0; }
.stMarkdown p { color: #c9d8f0 !important; }

/* ── Dividers ────────────────────────────────────────────────────────── */
hr, [data-testid="stDivider"] { border-color: rgba(59,130,212,0.20) !important; }

/* ── Buttons ─────────────────────────────────────────────────────────── */
.stDownloadButton > button, .stButton > button {
    background: linear-gradient(135deg, #1d4ed8, #2563eb) !important;
    color: #ffffff !important;
    border: 1px solid rgba(93,163,245,0.4) !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    letter-spacing: .02em;
    box-shadow: 0 2px 8px rgba(37,99,235,0.4) !important;
    transition: all .2s ease;
}
.stDownloadButton > button:hover, .stButton > button:hover {
    background: linear-gradient(135deg, #2563eb, #3b82f6) !important;
    box-shadow: 0 4px 14px rgba(59,130,212,0.55) !important;
    transform: translateY(-1px);
}

/* ── Tabs ────────────────────────────────────────────────────────────── */
[data-testid="stTabs"] [role="tablist"] {
    background: rgba(11,28,56,0.6);
    border-radius: 10px 10px 0 0;
    border-bottom: 2px solid rgba(59,130,212,0.25);
    gap: 4px;
    padding: 4px 4px 0;
}
[data-testid="stTabs"] [role="tab"] {
    color: #7eb3e8 !important;
    font-weight: 600;
    border-radius: 8px 8px 0 0 !important;
    padding: 8px 18px !important;
    transition: background .15s;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    background: rgba(59,130,212,0.18) !important;
    color: #e8f4ff !important;
    border-bottom: 3px solid #3b82d4 !important;
}
[data-testid="stTabs"] [role="tabpanel"] {
    background: rgba(11,28,56,0.50);
    border: 1px solid rgba(59,130,212,0.18);
    border-radius: 0 0 10px 10px;
    padding: 16px;
}

/* ── Expanders ───────────────────────────────────────────────────────── */
[data-testid="stExpander"] {
    background: rgba(11,28,56,0.65) !important;
    border: 1px solid rgba(59,130,212,0.22) !important;
    border-radius: 8px !important;
    margin-bottom: 8px !important;
}
[data-testid="stExpander"] summary {
    color: #8ab8e8 !important;
    font-weight: 600;
}

/* ── DataFrame / table ───────────────────────────────────────────────── */
[data-testid="stDataFrame"] {
    border: 1px solid rgba(59,130,212,0.25) !important;
    border-radius: 8px !important;
    overflow: hidden;
}

/* ── Selectbox / multiselect / slider ────────────────────────────────── */
[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background: rgba(11,28,56,0.80) !important;
    border-color: rgba(59,130,212,0.35) !important;
    color: #c9d8f0 !important;
    border-radius: 8px !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
    background: #3b82d4 !important;
    border-color: #5ba3f5 !important;
}

/* ── Code blocks ─────────────────────────────────────────────────────── */
.stCode, code, pre {
    background: rgba(6,14,30,0.80) !important;
    border: 1px solid rgba(59,130,212,0.22) !important;
    border-radius: 6px !important;
    color: #a8d4ff !important;
}

/* ── Success / info banners ──────────────────────────────────────────── */
[data-testid="stAlert"] {
    border-radius: 8px !important;
    border-left-width: 4px !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Cached pipeline functions
# ─────────────────────────────────────────────────────────────────────────────

def _hhmm_to_minutes(series: pd.Series) -> pd.Series:
    s = series.fillna(0).astype(int).astype(str).str.zfill(4)
    return s.str[:2].astype(int) * 60 + s.str[2:].astype(int)


@st.cache_data(show_spinner=False)
def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["FlightDate"] = pd.to_datetime(df["FlightDate"], format="%Y-%m-%d")

    numeric_cols = [
        "DepDelay", "DepDelayMinutes", "ArrDelay", "ArrDelayMinutes",
        "TaxiOut", "TaxiIn", "AirTime", "CRSElapsedTime", "ActualElapsedTime",
        "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay",
        "LateAircraftDelay", "WheelsOff", "WheelsOn", "DepTime", "ArrTime", "Distance",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    delay_cols = ["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]
    df[delay_cols] = df[delay_cols].fillna(0)
    df.dropna(subset=["WheelsOff", "WheelsOn", "DepTime", "ArrTime"], inplace=True)

    df["WheelsOff_min"] = _hhmm_to_minutes(df["WheelsOff"])
    df["WheelsOn_min"]  = _hhmm_to_minutes(df["WheelsOn"])
    df["TailProxy"]     = (
        df["Reporting_Airline"].astype(str)
        + "_FLT"
        + df["Flight_Number_Reporting_Airline"].astype(str)
    )

    def _narrative(row):
        parts = []
        for col, label in [
            ("CarrierDelay",       "carrier delay"),
            ("WeatherDelay",       "weather delay"),
            ("NASDelay",           "NAS delay"),
            ("SecurityDelay",      "security delay"),
            ("LateAircraftDelay",  "late aircraft delay"),
            ("DepDelayMinutes",    "departure delay"),
            ("ArrDelayMinutes",    "arrival delay"),
        ]:
            v = row.get(col, 0) or 0
            if v > 0:
                parts.append(f"{label} {v:.0f} min")
        route  = f"route {row.get('Origin','')} to {row.get('Dest','')}"
        base   = f"airline {row.get('Reporting_Airline','')} flight {row.get('Flight_Number_Reporting_Airline','')}"
        extra  = ""
        if (row.get("TaxiOut") or 0) > 20:
            extra += f" long taxi out {row['TaxiOut']:.0f} min"
        if (row.get("TaxiIn") or 0) > 15:
            extra += f" long taxi in {row['TaxiIn']:.0f} min"
        if not parts:
            parts.append("on-time operation")
        return f"{base} {route} {' '.join(parts)}{extra}".strip()

    df["DelayNarrative"] = df.apply(_narrative, axis=1)
    return df


@st.cache_data(show_spinner=False)
def compute_turnaround(_df: pd.DataFrame):
    con = sqlite3.connect(":memory:")
    _df.to_sql("flights", con, if_exists="replace", index=False)

    raw = pd.read_sql("""
        SELECT *,
               LAG(WheelsOn_min) OVER (
                   PARTITION BY TailProxy
                   ORDER BY FlightDate, WheelsOff_min
               ) AS Prev_WheelsOn_min,
               LEAD(WheelsOff_min) OVER (
                   PARTITION BY TailProxy
                   ORDER BY FlightDate, WheelsOff_min
               ) AS Next_WheelsOff_min
        FROM flights
        ORDER BY TailProxy, FlightDate, WheelsOff_min
    """, con)

    raw["GroundTime_min"] = raw["WheelsOff_min"] - raw["Prev_WheelsOn_min"]
    raw.loc[raw["GroundTime_min"] < 0, "GroundTime_min"] += 1440
    turnaround = raw[(raw["GroundTime_min"] > 0) & (raw["GroundTime_min"] <= 240)].copy()

    turnaround.to_sql("turnaround_raw", con, if_exists="replace", index=False)
    summary = pd.read_sql("""
        SELECT
            Reporting_Airline               AS Airline,
            Origin, Dest,
            COUNT(*)                        AS Turnarounds,
            ROUND(AVG(GroundTime_min), 1)   AS Avg_GroundTime_min,
            ROUND(MIN(GroundTime_min), 1)   AS Min_GroundTime_min,
            ROUND(MAX(GroundTime_min), 1)   AS Max_GroundTime_min,
            ROUND(AVG(TaxiOut), 1)          AS Avg_TaxiOut_min,
            ROUND(AVG(TaxiIn), 1)           AS Avg_TaxiIn_min,
            ROUND(AVG(DepDelayMinutes), 1)  AS Avg_DepDelay_min,
            ROUND(AVG(ArrDelayMinutes), 1)  AS Avg_ArrDelay_min,
            ROUND(AVG(CarrierDelay), 1)     AS Avg_CarrierDelay,
            ROUND(AVG(WeatherDelay), 1)     AS Avg_WeatherDelay,
            ROUND(AVG(NASDelay), 1)         AS Avg_NASDelay,
            ROUND(AVG(LateAircraftDelay),1) AS Avg_LateAircraftDelay
        FROM turnaround_raw
        GROUP BY Reporting_Airline, Origin, Dest
        ORDER BY Avg_GroundTime_min DESC
    """, con)
    con.close()

    stats = {
        "total_legs":    len(raw),
        "valid_ta":      len(turnaround),
        "excluded":      int((raw["GroundTime_min"] > 240).sum()),
        "missing_prev":  int(raw["Prev_WheelsOn_min"].isna().sum()),
        "routes":        len(summary),
    }
    return turnaround, summary, stats


@st.cache_data(show_spinner=False)
def build_embeddings(_df: pd.DataFrame):
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=200,
                          sublinear_tf=True, min_df=2, stop_words="english")
    matrix = vec.fit_transform(_df["DelayNarrative"])
    return vec, matrix


@st.cache_data(show_spinner=False)
def run_clustering(_matrix, _df: pd.DataFrame, k_max: int = 8):
    num_features = ["TaxiOut", "TaxiIn", "DepDelayMinutes", "ArrDelayMinutes",
                    "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay",
                    "LateAircraftDelay"]
    num_scaled = StandardScaler().fit_transform(_df[num_features].fillna(0).values)
    combined   = np.hstack([_matrix.toarray(), num_scaled])

    k_range     = range(2, min(k_max + 1, len(_df)))
    inertias    = []
    silhouettes = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbl = km.fit_predict(combined)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(combined, lbl, sample_size=min(500, len(_df))))

    best_k    = list(k_range)[int(np.argmax(silhouettes))]
    km_final  = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    df_out    = _df.copy()
    df_out["Cluster"] = km_final.fit_predict(combined)

    cluster_names = {}
    delay_map = {
        "CarrierDelay": "Carrier", "WeatherDelay": "Weather",
        "NASDelay": "NAS/ATC", "LateAircraftDelay": "Late Aircraft",
        "SecurityDelay": "Security",
    }
    for cid in range(best_k):
        sub = df_out[df_out["Cluster"] == cid]
        totals = {label: sub[col].sum() for col, label in delay_map.items()}
        totals["On-Time"] = float((sub["DepDelayMinutes"] == 0).sum())
        dominant = max(totals, key=totals.get)
        cluster_names[cid] = f"C{cid}: {dominant}"
    df_out["ClusterName"] = df_out["Cluster"].map(cluster_names)

    return df_out, combined, k_range, inertias, silhouettes, best_k, cluster_names


# ─────────────────────────────────────────────────────────────────────────────
# Chart helpers  (return Matplotlib figures — rendered via st.pyplot)
# ─────────────────────────────────────────────────────────────────────────────

# Shared dark-theme style applied to every figure
_BG   = "#0d1e3a"     # figure / axes background  (matches app)
_FG   = "#c9d8f0"     # tick labels, axis labels, titles
_GRID = "#1e3358"     # grid lines
_CLRS = ["#5ba3f5", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6",
          "#f472b6", "#34d399", "#fb923c"]

def _dark_axes(ax):
    """Apply the night-sky dark theme to a single Axes."""
    ax.set_facecolor(_BG)
    ax.tick_params(colors=_FG, labelsize=9)
    ax.xaxis.label.set_color(_FG)
    ax.yaxis.label.set_color(_FG)
    ax.title.set_color(_FG)
    for spine in ax.spines.values():
        spine.set_edgecolor(_GRID)
    ax.grid(color=_GRID, linewidth=0.6)

def _dark_fig(*args, **kwargs):
    """Create a figure with the dark background."""
    fig = plt.figure(*args, **kwargs)
    fig.patch.set_facecolor(_BG)
    return fig


def fig_elbow_silhouette(k_range, inertias, silhouettes, best_k):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=120,
                                    facecolor=_BG)
    klist = list(k_range)

    ax1.plot(klist, inertias, "o-", color=_CLRS[0], linewidth=2.5, markersize=7)
    ax1.axvline(best_k, color="#f87171", linestyle="--", alpha=0.85, label=f"Best k={best_k}")
    ax1.set_title("Elbow Curve — Inertia vs K", fontweight="bold", pad=10)
    ax1.set_xlabel("Number of Clusters (K)"); ax1.set_ylabel("Inertia")
    ax1.legend(labelcolor=_FG, facecolor="#0a1a32", edgecolor=_GRID)
    ax1.grid(axis="y", alpha=0.4); _dark_axes(ax1)

    ax2.plot(klist, silhouettes, "s-", color=_CLRS[4], linewidth=2.5, markersize=7)
    ax2.axvline(best_k, color="#f87171", linestyle="--", alpha=0.85, label=f"Best k={best_k}")
    ax2.set_title("Silhouette Score vs K", fontweight="bold", pad=10)
    ax2.set_xlabel("Number of Clusters (K)"); ax2.set_ylabel("Silhouette Score")
    ax2.legend(labelcolor=_FG, facecolor="#0a1a32", edgecolor=_GRID)
    ax2.grid(axis="y", alpha=0.4); _dark_axes(ax2)

    fig.tight_layout(pad=2)
    return fig


def fig_pca(df, cluster_names):
    palette = _CLRS
    pca     = PCA(n_components=2, random_state=42)
    coords  = pca.fit_transform(
        StandardScaler().fit_transform(
            df[["TaxiOut","TaxiIn","DepDelayMinutes","ArrDelayMinutes",
                "CarrierDelay","WeatherDelay","NASDelay","SecurityDelay",
                "LateAircraftDelay"]].fillna(0).values
        )
    )
    fig = _dark_fig(figsize=(7, 5), dpi=120)
    ax  = fig.add_subplot(111, facecolor=_BG)
    for cid in sorted(df["Cluster"].unique()):
        m = df["Cluster"].values == cid
        ax.scatter(coords[m, 0], coords[m, 1],
                   label=cluster_names.get(cid, f"C{cid}"),
                   color=palette[cid % len(palette)], alpha=0.55, s=6,
                   edgecolors="none")
    ax.set_title("PCA 2-D Projection — Clusters", fontweight="bold", pad=10)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    ax.legend(fontsize=8, markerscale=2, labelcolor=_FG,
              facecolor="#0a1a32", edgecolor=_GRID)
    _dark_axes(ax); ax.grid(alpha=0.25)
    fig.tight_layout(pad=2)
    return fig


def fig_tsne(combined, df_cluster, cluster_names, n_sample=800):
    palette = _CLRS
    idx     = np.random.default_rng(42).choice(len(df_cluster), size=min(n_sample, len(df_cluster)), replace=False)
    tsne    = TSNE(n_components=2, random_state=42,
                   perplexity=min(30, len(idx) - 1),
                   max_iter=1000, init="pca", learning_rate="auto")
    coords  = tsne.fit_transform(combined[idx])
    labels  = df_cluster["Cluster"].values[idx]

    fig = _dark_fig(figsize=(7, 5), dpi=120)
    ax  = fig.add_subplot(111, facecolor=_BG)
    for cid in sorted(np.unique(labels)):
        m = labels == cid
        ax.scatter(coords[m, 0], coords[m, 1],
                   label=cluster_names.get(cid, f"C{cid}"),
                   color=palette[cid % len(palette)], alpha=0.65, s=12,
                   edgecolors="none")
    ax.set_title(f"t-SNE 2-D Projection (n={len(idx)})", fontweight="bold", pad=10)
    ax.set_xlabel("Dim 1"); ax.set_ylabel("Dim 2")
    ax.legend(fontsize=8, markerscale=1.5, labelcolor=_FG,
              facecolor="#0a1a32", edgecolor=_GRID)
    _dark_axes(ax); ax.grid(alpha=0.25)
    fig.tight_layout(pad=2)
    return fig


def fig_ground_time_bar(summary, top_n=15):
    top  = summary.nlargest(top_n, "Avg_GroundTime_min")
    lbls = top["Origin"] + "->" + top["Dest"] + " (" + top["Airline"] + ")"
    fig = _dark_fig(figsize=(7, 5.5), dpi=120)
    ax  = fig.add_subplot(111, facecolor=_BG)
    bars = ax.barh(lbls, top["Avg_GroundTime_min"],
                   color=_CLRS[0], alpha=0.88, height=0.65)
    # Value labels inside bars
    for bar, val in zip(bars, top["Avg_GroundTime_min"]):
        ax.text(val - 3, bar.get_y() + bar.get_height() / 2,
                f"{val:.0f}m", va="center", ha="right",
                color="white", fontsize=8, fontweight="600")
    ax.set_title(f"Top {top_n} Routes by Avg Ground Time (min)", fontweight="bold", pad=10)
    ax.set_xlabel("Minutes"); ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3); _dark_axes(ax)
    fig.tight_layout(pad=2)
    return fig


def fig_delay_composition(df_cluster, cluster_names):
    delay_cols = ["CarrierDelay","WeatherDelay","NASDelay","SecurityDelay","LateAircraftDelay"]
    cluster_delay = df_cluster.groupby("Cluster")[delay_cols].mean()
    cluster_delay.index = [cluster_names.get(i, f"C{i}") for i in cluster_delay.index]
    fig = _dark_fig(figsize=(7, 4.5), dpi=120)
    ax  = fig.add_subplot(111, facecolor=_BG)
    cluster_delay.plot(kind="bar", stacked=True, ax=ax,
                       color=_CLRS[:5], alpha=0.90, width=0.55)
    ax.set_title("Avg Delay Composition by Cluster (min)", fontweight="bold", pad=10)
    ax.set_xlabel(""); ax.set_ylabel("Mean Delay (min)")
    ax.tick_params(axis="x", rotation=20)
    leg = ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left",
                    labelcolor=_FG, facecolor="#0a1a32", edgecolor=_GRID)
    ax.grid(axis="y", alpha=0.3); _dark_axes(ax)
    fig.tight_layout(pad=2)
    return fig


def fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0)
    plt.close(fig)
    return buf


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/3/33/Boeing_787-8_N787BX.jpg/320px-Boeing_787-8_N787BX.jpg",
             width="stretch")
    st.title("✈️ Turnaround Analysis")
    st.caption("Operational Efficiency Pipeline · BTS June 2025")
    st.divider()

    uploaded = st.file_uploader(
        "Upload CSV  (or leave blank to use default)",
        type=["csv"],
        help="Upload flight_delays_2025_06.csv from Kaggle, or any BTS On-Time CSV."
    )

    st.divider()
    st.subheader("Clustering Settings")
    k_max = st.slider("Max clusters to evaluate (K)", min_value=2, max_value=10, value=8)
    top_n_routes = st.slider("Top N routes in ground-time chart", min_value=5, max_value=30, value=15)

    st.divider()
    st.subheader("t-SNE Sample Size")
    tsne_n = st.slider("Points for t-SNE (fewer = faster)", min_value=200, max_value=2000, value=800, step=100)

    st.divider()
    st.markdown("**Dataset source:**")
    st.markdown("[Kaggle — US Flight Delays 2025](https://www.kaggle.com/datasets/a7madmostafa/us-flight-delays-2025-bts-on-time-performance)")


# ─────────────────────────────────────────────────────────────────────────────
# Hero Banner
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
  <h1>✈️ Operational Efficiency: Aircraft Turnaround Time Analysis</h1>
  <p>BTS On-Time Performance &nbsp;·&nbsp; June 2025 &nbsp;·&nbsp; Full Data-Science Pipeline
     &nbsp;|&nbsp; SQL Window Functions &nbsp;·&nbsp; TF-IDF NLP &nbsp;·&nbsp; K-Means Clustering
     &nbsp;·&nbsp; PCA &amp; t-SNE Visualisation</p>
  <div class="hero-runway"></div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 – Load
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<p class="section-header"><span class="step-badge">1</span>Data Loading & Quality</p>', unsafe_allow_html=True)

CSV_FILE = "flight_delays_2025_06.csv"

if uploaded is not None:
    with st.spinner("Loading uploaded file..."):
        raw_df = load_and_clean(uploaded.name if hasattr(uploaded, "name") else "uploaded.csv")
        # re-read from buffer since cache key is path
        uploaded.seek(0)
        raw_bytes = uploaded.read()
        tmp_path  = os.path.join("outputs", "_uploaded_tmp.csv")
        os.makedirs("outputs", exist_ok=True)
        with open(tmp_path, "wb") as f:
            f.write(raw_bytes)
        df = load_and_clean(tmp_path)
else:
    if not os.path.exists(CSV_FILE):
        st.error(f"**{CSV_FILE}** not found in the working directory.  "
                 "Please upload the file via the sidebar or place it in the same folder as this script.")
        st.stop()
    with st.spinner("Loading and cleaning dataset — this may take ~30 s for 600 k rows..."):
        df = load_and_clean(CSV_FILE)

# Stats row
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Raw Rows", f"{len(df):,}")
c2.metric("Columns", df.shape[1])
c3.metric("Airlines", df["Reporting_Airline"].nunique())
c4.metric("Date Range", f"{df['FlightDate'].dt.strftime('%b %d').min()} – {df['FlightDate'].dt.strftime('%b %d').max()}")
c5.metric("Routes", f"{df.groupby(['Origin','Dest']).ngroups:,}")

with st.expander("Preview cleaned data (first 100 rows)"):
    st.dataframe(df.head(100), use_container_width=True, height=300)

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# SQL STEP – Turnaround computation
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<p class="section-header"><span class="step-badge">SQL</span>Ground-Time Computation (Window Functions)</p>', unsafe_allow_html=True)

with st.expander("SQL query used", expanded=False):
    st.code("""
LAG(WheelsOn_min) OVER (
    PARTITION BY TailProxy
    ORDER BY FlightDate, WheelsOff_min
) AS Prev_WheelsOn_min

-- Ground time = current WheelsOff - previous WheelsOn
-- Filter: 0 < GroundTime_min <= 240  (exclude overnight / maintenance)
    """, language="sql")

with st.spinner("Running SQL window-function pipeline..."):
    turnaround, summary, ta_stats = compute_turnaround(df)

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Flight Legs",       f"{ta_stats['total_legs']:,}")
col2.metric("Valid Turnarounds (<=4h)", f"{ta_stats['valid_ta']:,}")
col3.metric("Overnight / Maint Excl.", f"{ta_stats['excluded']:,}")
col4.metric("First-Leg (No Prev.)",    f"{ta_stats['missing_prev']:,}")
col5.metric("Routes in Summary",       f"{ta_stats['routes']:,}")

st.subheader("Turnaround Performance Table")
airline_filter = st.multiselect(
    "Filter by Airline", options=sorted(summary["Airline"].unique()),
    default=sorted(summary["Airline"].unique())[:5]
)
filtered_summary = summary[summary["Airline"].isin(airline_filter)] if airline_filter else summary
st.dataframe(filtered_summary, use_container_width=True, height=320)

dl_csv = filtered_summary.to_csv(index=False).encode("utf-8")
st.download_button("Download Turnaround_Performance.csv", dl_csv,
                   "Turnaround_Performance.csv", "text/csv")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 – NLP
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<p class="section-header"><span class="step-badge">3</span>NLP — TF-IDF Delay Narrative Embeddings</p>', unsafe_allow_html=True)

with st.spinner("Building TF-IDF embeddings..."):
    vectoriser, tfidf_matrix = build_embeddings(df)

st.success(f"TF-IDF matrix: **{tfidf_matrix.shape[0]:,} flights × {tfidf_matrix.shape[1]} terms** "
           f"(unigrams + bigrams, sublinear TF, top-200 vocabulary)")

with st.expander("Sample delay narratives"):
    samples = df[["Reporting_Airline","Origin","Dest","DepDelayMinutes","ArrDelayMinutes","DelayNarrative"]].sample(
        min(20, len(df)), random_state=1)
    st.dataframe(samples, use_container_width=True)

with st.expander("Top TF-IDF vocabulary terms"):
    vocab = sorted(vectoriser.vocabulary_.keys())
    st.write(", ".join(vocab[:80]) + f" … ({len(vocab)} total terms)")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 – Clustering
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<p class="section-header"><span class="step-badge">4</span>K-Means Clustering — Delay Family Segmentation</p>', unsafe_allow_html=True)

with st.spinner(f"Running K-Means (K=2 to {k_max}), selecting best K by silhouette..."):
    df_clustered, combined, k_range, inertias, silhouettes, best_k, cluster_names = run_clustering(
        tfidf_matrix, df, k_max
    )

st.success(f"Best K = **{best_k}** (silhouette = {max(silhouettes):.4f})")

# Elbow + silhouette charts
fig_es = fig_elbow_silhouette(k_range, inertias, silhouettes, best_k)
st.pyplot(fig_es, width="stretch")
plt.close(fig_es)

# Cluster profile table
st.subheader("Cluster Profiles")
num_features = ["TaxiOut","TaxiIn","DepDelayMinutes","ArrDelayMinutes",
                "CarrierDelay","WeatherDelay","NASDelay","SecurityDelay","LateAircraftDelay"]
profile = (
    df_clustered.groupby("Cluster")[num_features + ["DelayNarrative"]]
    .agg({f: "mean" for f in num_features} | {"DelayNarrative": "count"})
    .rename(columns={"DelayNarrative": "FlightCount"})
    .round(2)
)
profile.index = [cluster_names.get(i, f"C{i}") for i in profile.index]
st.dataframe(profile, use_container_width=True)

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 – Visualisation
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<p class="section-header"><span class="step-badge">5</span>PCA & t-SNE Visualisation</p>', unsafe_allow_html=True)

tab_pca, tab_tsne, tab_ground, tab_delay = st.tabs([
    "📊 PCA Scatter", "🔵 t-SNE Scatter", "⏱ Ground Time Routes", "📋 Delay Composition"
])

with tab_pca:
    with st.spinner("Computing PCA projection..."):
        f_pca = fig_pca(df_clustered, cluster_names)
    st.pyplot(f_pca, width="stretch")
    st.download_button("Download PCA chart", fig_to_bytes(f_pca), "pca_scatter.png", "image/png")

with tab_tsne:
    with st.spinner(f"Running t-SNE on {tsne_n} sample points..."):
        f_tsne = fig_tsne(combined, df_clustered, cluster_names, n_sample=tsne_n)
    st.pyplot(f_tsne, width="stretch")
    st.download_button("Download t-SNE chart", fig_to_bytes(f_tsne), "tsne_scatter.png", "image/png")

with tab_ground:
    f_gt = fig_ground_time_bar(summary, top_n=top_n_routes)
    st.pyplot(f_gt, width="stretch")
    st.download_button("Download chart", fig_to_bytes(f_gt), "ground_time_routes.png", "image/png")

with tab_delay:
    f_dc = fig_delay_composition(df_clustered, cluster_names)
    st.pyplot(f_dc, width="stretch")
    st.download_button("Download chart", fig_to_bytes(f_dc), "delay_composition.png", "image/png")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 – Business Insights
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<p class="section-header"><span class="step-badge">6</span>Business Insights & Recommendations</p>', unsafe_allow_html=True)

total_flights   = len(df_clustered)
delayed         = (df_clustered["DepDelayMinutes"] > 0).sum()
delay_rate      = delayed / total_flights * 100
avg_dep_delay   = df_clustered["DepDelayMinutes"].mean()
avg_arr_delay   = df_clustered["ArrDelayMinutes"].mean()
avg_ground_time = turnaround["GroundTime_min"].mean()
median_ground   = turnaround["GroundTime_min"].median()
pct_on_time     = (df_clustered["DepDelayMinutes"] == 0).sum() / total_flights * 100

k1,k2,k3,k4,k5,k6 = st.columns(6)
k1.metric("Total Flights",      f"{total_flights:,}")
k2.metric("On-Time Rate",       f"{pct_on_time:.1f}%")
k3.metric("Delay Rate",         f"{delay_rate:.1f}%")
k4.metric("Avg Dep Delay",      f"{avg_dep_delay:.1f} min")
k5.metric("Avg Ground Time",    f"{avg_ground_time:.1f} min")
k6.metric("Median Ground Time", f"{median_ground:.1f} min")

st.subheader("Cluster Summaries")
for cid, name in cluster_names.items():
    sub = df_clustered[df_clustered["Cluster"] == cid]
    dom_route = sub.groupby(["Origin","Dest"]).size().idxmax()
    with st.container():
        st.markdown(f"**{name}** &nbsp;—&nbsp; {len(sub):,} flights")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Avg Dep Delay",  f"{sub['DepDelayMinutes'].mean():.1f} min")
        c2.metric("Avg Arr Delay",  f"{sub['ArrDelayMinutes'].mean():.1f} min")
        c3.metric("Avg Taxi-Out",   f"{sub['TaxiOut'].mean():.1f} min")
        c4.metric("Top Route",      f"{dom_route[0]}→{dom_route[1]}")
        st.divider()

st.subheader("Business Recommendations")

worst_route = summary.loc[summary["Avg_GroundTime_min"].idxmax()]
best_route  = summary.loc[summary["Avg_GroundTime_min"].idxmin()]

recs = [
    ("Turnaround Optimisation",
     f"Worst route: **{worst_route['Origin']} → {worst_route['Dest']}** "
     f"(avg {worst_route['Avg_GroundTime_min']} min ground time). "
     "Review gate allocation, ground-crew scheduling, and fuelling sequencing for this pairing."),
    ("Late-Aircraft Cascade Mitigation",
     "Cluster C0 shows high Late-Aircraft delay contributions. "
     "Introduce 15–20 min schedule buffers on high-frequency city pairs and "
     "implement dynamic sub-fleet swaps when inbound delays exceed 60 min."),
    ("NAS/ATC Slot Management",
     "NAS delays are partially airline-controllable via Ground Delay Programme participation "
     "and proactive SWIM feed integration in the OCC to pre-position aircraft before ATC restrictions activate."),
    ("Taxi-Time Efficiency Programme",
     "High taxi-out times inflate block times and fuel burn. "
     "Target airport A-CDM integration and single-engine taxi protocols at hub airports."),
    ("Internal Benchmarking",
     f"Best-performing route: **{best_route['Origin']} → {best_route['Dest']}** "
     f"(avg {best_route['Avg_GroundTime_min']} min). "
     "Document and disseminate its ground procedures as an internal benchmark SOP."),
]

for i, (title, body) in enumerate(recs, 1):
    with st.expander(f"{i}. {title}"):
        st.markdown(body)

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Download section
# ─────────────────────────────────────────────────────────────────────────────
st.subheader("📥 Download All Outputs")
dl1, dl2 = st.columns(2)
with dl1:
    st.download_button(
        "Turnaround_Performance.csv",
        summary.to_csv(index=False).encode("utf-8"),
        "Turnaround_Performance.csv", "text/csv",
        use_container_width=True,
    )
    st.download_button(
        "turnaround_raw.csv",
        turnaround.to_csv(index=False).encode("utf-8"),
        "turnaround_raw.csv", "text/csv",
        use_container_width=True,
    )
with dl2:
    st.download_button(
        "flights_clustered.csv",
        df_clustered.to_csv(index=False).encode("utf-8"),
        "flights_clustered.csv", "text/csv",
        use_container_width=True,
    )
    st.download_button(
        "cluster_profile.csv",
        profile.to_csv().encode("utf-8"),
        "cluster_profile.csv", "text/csv",
        use_container_width=True,
    )

st.caption("Made with ❤️ using Streamlit · IBM Bob · BTS On-Time Performance Data")
