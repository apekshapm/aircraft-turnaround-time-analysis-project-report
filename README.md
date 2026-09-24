# ✈️ Operational Efficiency: Aircraft Turnaround Time Analysis

A complete data-engineering and data-science pipeline that ingests a raw BTS flight-delay CSV, computes aircraft ground times using SQL window functions, applies NLP embeddings to delay narratives, clusters flights into operational families with K-Means, and renders a multi-panel analytical dashboard.

---

## Dataset

**Source:** [US Flight Delays 2025 — BTS On-Time Performance](https://www.kaggle.com/datasets/a7madmostafa/us-flight-delays-2025-bts-on-time-performance) (Kaggle)

Download `flight_delays_2025_06.csv` from the link above and place it in the project root directory before running the pipeline.

---

## Project Structure

```
.
├── pipeline.py                   # Main pipeline script (single entry point)
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── flight_delays_2025_06.csv     # Source dataset (BTS – June 2025)
└── outputs/                      # Auto-created on first run
    ├── Turnaround_Performance.csv        # SQL-aggregated summary table
    ├── turnaround_raw.csv                # Row-level ground-time calculations
    ├── flights_clustered.csv             # Full dataset with cluster labels
    └── turnaround_analysis_dashboard.png # 6-panel visualisation
```

---

## Prerequisites

| Requirement | Version |
|---|---|
| Python | ≥ 3.10 |
| pip | ≥ 23 |

All other dependencies are pure Python and are installed via `requirements.txt`.

---

## Setup Instructions

### 1. Clone / download the project

```bash
# If using Git
git clone <repo-url>
cd <project-directory>

# Or simply navigate to the folder containing pipeline.py
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Pipeline

```bash
python pipeline.py
```

The script will:
1. Load `flight_delays_2025_06.csv` from the current working directory.
2. Clean and validate the data.
3. Execute SQL window-function queries (in-memory SQLite) to compute turnaround times.
4. Build TF-IDF embeddings from auto-generated delay narratives.
5. Run K-Means clustering with automatic K selection (silhouette method).
6. Render and save a 6-panel dashboard PNG.
7. Print KPIs and business recommendations to the console.
8. Export three CSV output files to `./outputs/`.

**Expected runtime:** < 60 seconds on a standard laptop.

---

## Pipeline Workflow (6 Steps)

| Step | Description |
|---|---|
| **1 – Load** | Reads `flight_delays_2025_06.csv` with `pandas.read_csv`. Validates shape and date range. |
| **2 – Clean** | Coerces numeric columns, drops rows with missing wheel/time data, builds a `DelayNarrative` text field from numeric delay components. |
| **SQL** | In-memory SQLite: `LAG(WheelsOn)` partitioned by `TailProxy`, ordered by date + `WheelsOff_min`. Ground times > 240 min (overnight/maintenance) excluded. Aggregated into `Turnaround_Performance` table. |
| **3 – NLP** | `TfidfVectorizer` (unigrams + bigrams, top-200 terms, sublinear TF) converts `DelayNarrative` to sparse vectors. |
| **4 – Cluster** | Combined TF-IDF + scaled numeric features fed into `KMeans`. K chosen by highest silhouette score (range 2–8). Clusters labelled by dominant delay type. |
| **5 – Visualise** | PCA (2-D), t-SNE (2-D), elbow curve, silhouette curve, route ground-time bar chart, and stacked delay-composition chart — all in one dashboard PNG. |
| **6 – Insights** | Console KPI summary and five structured business recommendations. Three CSV exports. |

---

## SQL Window-Function Design

```sql
LAG(WheelsOn_min) OVER (
    PARTITION BY TailProxy
    ORDER BY FlightDate, WheelsOff_min
) AS Prev_WheelsOn_min
```

- **PARTITION BY TailProxy** — isolates each aircraft (Airline + FlightNumber proxy).
- **ORDER BY FlightDate, WheelsOff_min** — chronological ordering within each aircraft's schedule.
- **Ground time** = `WheelsOff_min (current flight) − WheelsOn_min (previous flight)`.
- Midnight wrap-around handled by adding 1 440 min when the result is negative.
- **Filter**: `0 < GroundTime_min ≤ 240` removes first flights of a sequence (NULL prev) and overnight/maintenance stays.

---

## Output Files

| File | Contents |
|---|---|
| `Turnaround_Performance.csv` | One row per Airline-Origin-Dest route with mean/min/max ground time and mean delay breakdown. |
| `turnaround_raw.csv` | Every valid turnaround event with computed `GroundTime_min`. |
| `flights_clustered.csv` | All cleaned flights with `Cluster` (integer) and `ClusterName` (text label) columns. |
| `turnaround_analysis_dashboard.png` | Six-panel 18 × 14-inch figure. |

---

## Key Columns in Source CSV

| Column | Description |
|---|---|
| `FlightDate` | Operating date (YYYY-MM-DD) |
| `Reporting_Airline` | Two-letter IATA airline code |
| `Flight_Number_Reporting_Airline` | Numeric flight number |
| `Origin` / `Dest` | IATA airport codes |
| `WheelsOff` / `WheelsOn` | Actual wheel events (HHMM) |
| `DepDelay` / `ArrDelay` | Gate departure / arrival delay (min) |
| `TaxiOut` / `TaxiIn` | Taxi times (min) |
| `CarrierDelay` … `LateAircraftDelay` | BTS delay cause breakdown (min) |

---

## Extending the Pipeline

- **Real tail numbers**: Replace `TailProxy` with the `Tail_Number` column if present in your BTS extract.
- **Transformer embeddings**: Swap `TfidfVectorizer` for `sentence-transformers` (`all-MiniLM-L6-v2`) for richer semantic embeddings — simply add `sentence-transformers` to `requirements.txt` and replace the vectoriser block in `build_tfidf_embeddings()`.
- **Database persistence**: Replace the in-memory SQLite connection with a PostgreSQL or DuckDB URI for production use.
- **Scheduling**: Wrap `main()` in an Airflow `PythonOperator` or Prefect `@task` for daily batch execution.

---

## License

MIT
