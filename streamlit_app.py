"""
Streamlit app: Interactive Nuclear and Particle Physics Explorer

Deploy on Streamlit Community Cloud with this file as the app entry point.
The app uses CERN Open Data direct file URLs for responsive public pages, keeps
an optional cernopendata-client helper for provenance workflows, then visualizes
and models selected datasets with Plotly and scikit-learn.
"""

from __future__ import annotations

import io
import math
import shutil
import subprocess
import tempfile
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import curve_fit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except Exception:
    XGBClassifier = None  # type: ignore[assignment]
    XGBOOST_AVAILABLE = False


# -----------------------------------------------------------------------------
# Global configuration
# -----------------------------------------------------------------------------

APP_TITLE = "Interactive Nuclear and Particle Physics Explorer"
TEXTBOOK_URL = "https://www.wiley.com/en-sg/shop/general-physics/nuclear-and-particle-physics-an-introduction-3rd-edition-p-9781119344612"
CERN_SERVER = "https://opendata.cern.ch"
DIMUON_RECID = 545
HIGGS_ML_RECID = 328
CMS_HBB_RECID = 12102

DIMUON_FALLBACK_URL = "https://opendata.cern.ch/record/545/files/Dimuon_DoubleMu.csv"
HIGGS_ML_FALLBACK_URL = "https://opendata.cern.ch/record/328/files/atlas-higgs-challenge-2014-v2.csv.gz"

# Fast interactive defaults. The original CERN files are still used, but the
# live pages read only the columns and rows needed for the displayed activity.
DIMUON_DEFAULT_ROWS = 20_000
DIMUON_MAX_ROWS = 100_000
HIGGS_DEFAULT_ROWS = 3_000
HIGGS_MAX_ROWS = 6_000
MAX_INTERACTIVE_ML_EVENTS = 4_000

# ML page fast mode. Reading a small byte range from the compressed CERN CSV
# avoids the slow path where pandas may pull most of the 62 MB gzip file before
# it can return the first few rows on Streamlit Community Cloud.
HIGGS_FAST_SOURCE_ROWS = HIGGS_MAX_ROWS
HIGGS_MIN_FAST_ROWS = 1_000
HIGGS_GZIP_INITIAL_BYTES = 1_500_000
HIGGS_GZIP_MAX_BYTES = 12_000_000
HIGGS_PREFIX_TIMEOUT_SECONDS = 35
HIGGS_FAST_CACHE_DIR = Path(tempfile.gettempdir()) / "bbcc_higgs_cache"

HIGGS_FEATURE_COLUMNS = [
    "DER_mass_MMC",
    "DER_mass_transverse_met_lep",
    "DER_mass_vis",
    "DER_pt_h",
    "DER_deltaeta_jet_jet",
    "DER_mass_jet_jet",
    "DER_prodeta_jet_jet",
    "DER_deltar_tau_lep",
    "DER_pt_tot",
    "DER_sum_pt",
    "DER_pt_ratio_lep_tau",
    "DER_met_phi_centrality",
    "DER_lep_eta_centrality",
    "PRI_tau_pt",
    "PRI_tau_eta",
    "PRI_tau_phi",
    "PRI_lep_pt",
    "PRI_lep_eta",
    "PRI_lep_phi",
    "PRI_met",
    "PRI_met_phi",
    "PRI_met_sumet",
    "PRI_jet_num",
    "PRI_jet_leading_pt",
    "PRI_jet_leading_eta",
    "PRI_jet_leading_phi",
    "PRI_jet_subleading_pt",
    "PRI_jet_subleading_eta",
    "PRI_jet_subleading_phi",
    "PRI_jet_all_pt",
]
HIGGS_USE_COLUMNS = [*HIGGS_FEATURE_COLUMNS, "Label", "KaggleSet"]

PLOTLY_CONFIG = {
    "displaylogo": False,
    "scrollZoom": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

st.set_page_config(
    page_title="Nuclear & Particle Physics Explorer",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------


def render_header(title: str, subtitle: str | None = None) -> None:
    st.title(title)
    if subtitle:
        st.markdown(subtitle)


def plotly_chart(fig: go.Figure, stretch: bool = True) -> None:
    width = "stretch" if stretch else "content"
    st.plotly_chart(fig, width=width, config=PLOTLY_CONFIG)


def add_page_footer() -> None:
    st.divider()
    st.caption(
        "Educational dashboard using public CERN Open Data. Results are for learning and outreach; "
        "they are not a substitute for a full experimental analysis."
    )


def cern_client_is_available() -> bool:
    return shutil.which("cernopendata-client") is not None


def run_cern_client(args: List[str], timeout: int = 90) -> str:
    """Run cernopendata-client and return stdout.

    The app prefers the client because it records dataset provenance and keeps the
    data-loading method close to the CERN Open Data workflow. Direct URLs are used
    only as a fallback so the public app remains usable if the command line tool
    has a temporary network or environment issue.
    """
    if not cern_client_is_available():
        raise RuntimeError(
            "cernopendata-client was not found. Check requirements.txt or use the fallback URL."
        )

    command = ["cernopendata-client", *args]
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
        timeout=timeout,
    )
    return completed.stdout


@st.cache_data(show_spinner=False, ttl=24 * 60 * 60)
def get_file_url_from_cern(
    recid: int,
    filename_contains: str,
    fallback_url: str,
) -> Tuple[str, str]:
    """Resolve a CERN Open Data file URL using cernopendata-client.

    Returns
    -------
    (url, source_note)
    """
    try:
        stdout = run_cern_client(
            [
                "get-file-locations",
                "--recid",
                str(recid),
                "--protocol",
                "http",
                "--server",
                CERN_SERVER,
            ]
        )
        urls = [line.strip() for line in stdout.splitlines() if line.strip()]
        match = next(
            (url for url in urls if filename_contains.lower() in url.lower()),
            None,
        )
        if match is None:
            raise RuntimeError(f"No file matching {filename_contains!r} was returned for record {recid}.")
        if match.startswith("http://"):
            match = match.replace("http://", "https://", 1)
        return match, "Resolved with cernopendata-client"
    except Exception as exc:
        return fallback_url, f"Fallback direct CERN URL used because client resolution failed: {exc}"


def safe_markdown_link(label: str, url: str) -> str:
    return f"[{label}]({url})"


# -----------------------------------------------------------------------------
# Physics and plotting helpers
# -----------------------------------------------------------------------------


def breit_wigner_bg(x: np.ndarray, amp: float, mass: float, width: float, a: float, b: float, c: float) -> np.ndarray:
    """Breit-Wigner distribution plus a quadratic background."""
    gamma_half = width / 2.0
    bw = amp * (gamma_half**2) / ((x - mass) ** 2 + gamma_half**2)
    bg = a * x**2 + b * x + c
    return bw + bg


def breit_wigner_peak(x: np.ndarray, amp: float, mass: float, width: float, background: float) -> np.ndarray:
    gamma_half = width / 2.0
    return amp * (gamma_half**2) / ((x - mass) ** 2 + gamma_half**2) + background


@st.cache_data(show_spinner=False, ttl=24 * 60 * 60)
def load_dimuon_data(max_rows: int = DIMUON_DEFAULT_ROWS) -> Tuple[pd.DataFrame, str, str]:
    """Load a compact CMS educational dimuon sample from CERN Open Data record 545.

    The spectrum page needs only the invariant mass and charge columns. Reading
    just those columns from the direct CERN CSV URL is much faster than resolving
    the file through the command line client and parsing the full table.
    """
    url = DIMUON_FALLBACK_URL
    source_note = (
        "Loaded from the direct CERN Open Data CSV URL; only invariant-mass and "
        "charge columns are parsed for faster startup."
    )
    max_rows = int(max_rows)

    try:
        df = pd.read_csv(
            url,
            nrows=max_rows,
            usecols=lambda col: col in {"M", "Q1", "Q2"},
            dtype={"M": "float32", "Q1": "int8", "Q2": "int8"},
        )
    except ValueError:
        # Fallback for mirrors whose dimuon CSV does not expose a precomputed M column.
        needed = {"E1", "E2", "px1", "px2", "py1", "py2", "pz1", "pz2", "Q1", "Q2"}
        df = pd.read_csv(
            url,
            nrows=max_rows,
            usecols=lambda col: col in needed,
            dtype="float32",
        )

    if "M" in df.columns:
        df["mass"] = pd.to_numeric(df["M"], errors="coerce").astype("float32")
    else:
        required = {"E1", "E2", "px1", "px2", "py1", "py2", "pz1", "pz2"}
        if not required.issubset(df.columns):
            raise RuntimeError("The dimuon file did not contain M or the four-vector columns needed to compute it.")
        energy = df["E1"] + df["E2"]
        px = df["px1"] + df["px2"]
        py = df["py1"] + df["py2"]
        pz = df["pz1"] + df["pz2"]
        mass_sq = energy**2 - px**2 - py**2 - pz**2
        df["mass"] = np.sqrt(np.maximum(mass_sq, 0.0)).astype("float32")

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["mass"])
    return df.reset_index(drop=True), source_note, url


def get_opposite_sign_mask(df: pd.DataFrame) -> pd.Series:
    if {"Q1", "Q2"}.issubset(df.columns):
        return df["Q1"] != df["Q2"]
    return pd.Series(True, index=df.index)


def mass_window_for_peak(peak_name: str) -> Tuple[float, float]:
    windows = {
        "J/psi": (2.7, 3.5),
        "psi(2S)": (3.45, 3.95),
        "Upsilon family": (8.5, 11.2),
        "Z boson": (70.0, 110.0),
        "Full educational range": (2.0, 120.0),
    }
    return windows[peak_name]


# -----------------------------------------------------------------------------
# Machine-learning helpers
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class HiggsDatasetBundle:
    X: pd.DataFrame
    y: pd.Series
    raw_shape: Tuple[int, int]
    source_note: str
    url: str
    label_counts: Dict[str, int]


def _download_url_prefix(url: str, n_bytes: int, timeout: int) -> bytes:
    """Download at most n_bytes from a URL, preferring an HTTP Range request.

    Some servers ignore Range and return status 200 with the full object. The
    loop still reads only the prefix and closes the connection, which is the key
    speed improvement for the HiggsML gzip file.
    """
    request = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes=0-{max(0, n_bytes - 1)}",
            "Accept-Encoding": "identity",
            "User-Agent": "bbcc-streamlit-higgs-fast-loader/1.0",
        },
    )
    chunks: List[bytes] = []
    remaining = int(n_bytes)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        while remaining > 0:
            chunk = response.read(min(65_536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
    return b"".join(chunks)


def _gzip_prefix_to_text(compressed_prefix: bytes) -> str:
    """Decompress a possibly incomplete gzip byte prefix into UTF-8 text."""
    if not compressed_prefix:
        raise RuntimeError("The CERN server returned an empty HiggsML byte prefix.")
    decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        decompressed = decompressor.decompress(compressed_prefix)
    except zlib.error as exc:
        raise RuntimeError(f"The HiggsML gzip prefix could not be decompressed: {exc}") from exc
    if not decompressed:
        raise RuntimeError("The HiggsML gzip prefix produced no CSV text.")
    return decompressed.decode("utf-8", errors="ignore")


def _complete_csv_prefix(text: str, target_rows: int) -> Tuple[str, int]:
    """Keep the header plus complete CSV data rows from decompressed text."""
    lines = text.splitlines()
    if text and not text.endswith(("\n", "\r")) and lines:
        # Drop the final partial row, which is expected for a truncated gzip.
        lines = lines[:-1]
    if len(lines) < 2:
        raise RuntimeError("The HiggsML CSV prefix did not contain a header plus data rows.")

    header = lines[0].strip()
    if "Label" not in header:
        raise RuntimeError("The HiggsML CSV header was not found in the downloaded prefix.")

    data_rows = [line for line in lines[1:] if line.strip()]
    selected_rows = data_rows[: int(target_rows)]
    if not selected_rows:
        raise RuntimeError("The HiggsML CSV prefix did not contain usable data rows.")
    csv_text = "\n".join([header, *selected_rows]) + "\n"
    return csv_text, len(selected_rows)


def _parse_higgs_compact_csv(csv_text: str) -> pd.DataFrame:
    """Parse the compact HiggsML CSV text with only columns used by the app."""
    dtype_map: Dict[str, Any] = {col: "float32" for col in HIGGS_FEATURE_COLUMNS}
    dtype_map.update({"Label": "category", "KaggleSet": "category"})
    return pd.read_csv(
        io.StringIO(csv_text),
        usecols=lambda col: col in set(HIGGS_USE_COLUMNS),
        dtype=dtype_map,
        na_values=[-999, -999.0, "-999", "-999.0"],
    )


def _compact_higgs_cache_path(target_rows: int) -> Path:
    return HIGGS_FAST_CACHE_DIR / f"higgsml_compact_{int(target_rows)}.csv"


def _fetch_higgs_compact_csv(url: str, target_rows: int) -> Tuple[str, str]:
    """Fetch a compact CSV sample by decompressing only the start of the gzip.

    The ATLAS HiggsML file is one 62 MB gzip object. For an interactive page we
    do not need the full file, so this function progressively reads only a byte
    prefix until it has enough complete CSV rows.
    """
    requested_bytes = HIGGS_GZIP_INITIAL_BYTES
    best_csv_text: str | None = None
    best_rows = 0
    best_bytes = 0
    last_error: Exception | None = None

    while requested_bytes <= HIGGS_GZIP_MAX_BYTES:
        try:
            compressed = _download_url_prefix(
                url,
                n_bytes=requested_bytes,
                timeout=HIGGS_PREFIX_TIMEOUT_SECONDS,
            )
            csv_text, rows = _complete_csv_prefix(_gzip_prefix_to_text(compressed), target_rows)
            best_csv_text = csv_text
            best_rows = rows
            best_bytes = len(compressed)
            if rows >= target_rows:
                note = (
                    f"Fast CERN prefix loader: read {best_bytes / 1_000_000:.1f} MB "
                    f"from the compressed HiggsML file and cached {rows:,} CSV rows."
                )
                return csv_text, note
        except Exception as exc:
            last_error = exc

        if requested_bytes == HIGGS_GZIP_MAX_BYTES:
            break
        requested_bytes = min(requested_bytes * 2, HIGGS_GZIP_MAX_BYTES)

    if best_csv_text is not None and best_rows >= HIGGS_MIN_FAST_ROWS:
        note = (
            f"Fast CERN prefix loader: read {best_bytes / 1_000_000:.1f} MB "
            f"from the compressed HiggsML file and cached {best_rows:,} CSV rows. "
            f"This was fewer than the requested {target_rows:,} rows, but enough for the live demo."
        )
        return best_csv_text, note

    detail = f" Last error: {last_error}" if last_error is not None else ""
    raise RuntimeError(
        "The fast HiggsML prefix loader could not collect enough complete CSV rows."
        + detail
    )


def _load_higgs_compact_dataframe(url: str, target_rows: int) -> Tuple[pd.DataFrame, str]:
    """Load the compact HiggsML sample from local cache or a CERN gzip prefix."""
    cache_path = _compact_higgs_cache_path(target_rows)
    HIGGS_FAST_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if cache_path.exists() and cache_path.stat().st_size > 0:
        try:
            csv_text = cache_path.read_text(encoding="utf-8")
            df = _parse_higgs_compact_csv(csv_text)
            if len(df) >= HIGGS_MIN_FAST_ROWS:
                return (
                    df,
                    f"Loaded {len(df):,} cached compact HiggsML rows from {cache_path}.",
                )
        except Exception:
            try:
                cache_path.unlink(missing_ok=True)
            except Exception:
                pass

    csv_text, source_note = _fetch_higgs_compact_csv(url, target_rows)
    cache_path.write_text(csv_text, encoding="utf-8")
    return _parse_higgs_compact_csv(csv_text), source_note


@st.cache_data(show_spinner=False, ttl=24 * 60 * 60)
def load_higgs_ml_source_data(target_rows: int = HIGGS_FAST_SOURCE_ROWS) -> HiggsDatasetBundle:
    """Load a compact ATLAS Higgs ML Challenge sample for interactive training.

    This fast path reads only a byte prefix of the compressed CERN file, not the
    whole gzip object. The sample is then cached and reused for all ML-control
    changes, so changing the row slider does not trigger another remote read.
    """
    url = HIGGS_ML_FALLBACK_URL
    df, source_note = _load_higgs_compact_dataframe(url, int(target_rows))
    raw_shape = df.shape

    if "KaggleSet" in df.columns:
        training_df = df[df["KaggleSet"].astype(str).str.lower().eq("t")].copy()
        if len(training_df) >= max(200, int(0.2 * len(df))):
            df = training_df

    if "Label" not in df.columns:
        raise RuntimeError("The Higgs ML file did not contain a Label column.")

    feature_cols = [c for c in HIGGS_FEATURE_COLUMNS if c in df.columns]
    if not feature_cols:
        raise RuntimeError("No DER_ or PRI_ physics feature columns were found in the Higgs ML sample.")

    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).apply(pd.to_numeric, errors="coerce")
    X = X.astype("float32")
    y = df["Label"].astype(str).str.lower().map({"s": 1, "b": 0})
    valid = y.notna()
    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].astype(int).reset_index(drop=True)

    label_counts = {
        "signal": int((y == 1).sum()),
        "background": int((y == 0).sum()),
    }
    return HiggsDatasetBundle(X=X, y=y, raw_shape=raw_shape, source_note=source_note, url=url, label_counts=label_counts)


def load_higgs_ml_data(max_rows: int) -> HiggsDatasetBundle:
    """Compatibility wrapper for the ML training function.

    The remote CERN sample is loaded once at HIGGS_FAST_SOURCE_ROWS. The train
    function applies the user-selected event cap locally without another remote
    download.
    """
    del max_rows
    return load_higgs_ml_source_data(HIGGS_FAST_SOURCE_ROWS)


def build_model(
    model_name: str,
    random_state: int,
    n_estimators: int,
    max_depth: int,
    hidden_units: int,
) -> Pipeline:
    """Create a scikit-learn compatible preprocessing + classifier pipeline."""
    imputer = SimpleImputer(strategy="median")

    if model_name == "Logistic regression":
        classifier = LogisticRegression(
            max_iter=250,
            class_weight="balanced",
            random_state=random_state,
        )
        return Pipeline(
            steps=[
                ("imputer", imputer),
                ("scaler", StandardScaler()),
                ("classifier", classifier),
            ]
        )

    if model_name == "Random forest":
        classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=10,
            max_samples=0.65,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )
        return Pipeline(steps=[("imputer", imputer), ("classifier", classifier)])

    if model_name == "XGBoost":
        if not XGBOOST_AVAILABLE or XGBClassifier is None:
            raise RuntimeError("xgboost is not installed. Choose another model or add xgboost to requirements.txt.")
        classifier = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.10,
            subsample=0.85,
            colsample_bytree=0.80,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            max_bin=64,
            random_state=random_state,
            n_jobs=-1,
        )
        return Pipeline(steps=[("imputer", imputer), ("classifier", classifier)])

    if model_name == "Neural network":
        classifier = MLPClassifier(
            hidden_layer_sizes=(hidden_units, max(4, hidden_units // 2)),
            activation="relu",
            alpha=1e-4,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=50,
            early_stopping=True,
            n_iter_no_change=6,
            random_state=random_state,
        )
        return Pipeline(
            steps=[
                ("imputer", imputer),
                ("scaler", StandardScaler()),
                ("classifier", classifier),
            ]
        )

    raise ValueError(f"Unknown model: {model_name}")


@st.cache_data(show_spinner=False, ttl=60 * 60, max_entries=24)
def train_higgs_classifier(
    model_name: str,
    max_rows: int,
    test_size: float,
    random_state: int,
    n_estimators: int,
    max_depth: int,
    hidden_units: int,
) -> Dict[str, Any]:
    bundle = load_higgs_ml_data(max_rows)
    X, y = bundle.X, bundle.y

    if y.nunique() < 2:
        raise RuntimeError("The selected sample contains only one class. Increase the sample size.")

    n_loaded_events = int(len(X))
    requested_events = min(int(max_rows), HIGGS_MAX_ROWS, n_loaded_events)
    interactive_events = min(requested_events, MAX_INTERACTIVE_ML_EVENTS)
    training_cap_applied = interactive_events < n_loaded_events
    sample_note = None

    if interactive_events < len(X):
        X, _, y, _ = train_test_split(
            X,
            y,
            train_size=interactive_events,
            random_state=random_state,
            stratify=y,
        )
        X = X.reset_index(drop=True)
        y = y.reset_index(drop=True)
        sample_note = (
            f"A stratified sample of {interactive_events:,} events was used for training/testing "
            f"from the cached compact CERN sample of {n_loaded_events:,} events."
        )

    label_counts = {
        "signal": int((y == 1).sum()),
        "background": int((y == 0).sum()),
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    model = build_model(model_name, random_state, n_estimators, max_depth, hidden_units)
    model.fit(X_train, y_train)

    if hasattr(model.named_steps["classifier"], "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    else:
        y_score = model.decision_function(X_test)

    y_pred = (y_score >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_test, y_score)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    auc_value = roc_auc_score(y_test, y_score)

    classifier = model.named_steps["classifier"]
    feature_importance = None
    if hasattr(classifier, "feature_importances_"):
        feature_importance = pd.DataFrame(
            {
                "feature": X.columns,
                "importance": classifier.feature_importances_,
            }
        ).sort_values("importance", ascending=False)
    elif hasattr(classifier, "coef_"):
        coefs = np.ravel(classifier.coef_)
        feature_importance = pd.DataFrame(
            {
                "feature": X.columns,
                "importance": np.abs(coefs),
            }
        ).sort_values("importance", ascending=False)

    return {
        "model_name": model_name,
        "n_loaded_events": n_loaded_events,
        "n_events": int(len(X)),
        "n_features": int(X.shape[1]),
        "label_counts": label_counts,
        "loaded_label_counts": bundle.label_counts,
        "training_cap_applied": training_cap_applied,
        "sample_note": sample_note,
        "source_note": bundle.source_note,
        "url": bundle.url,
        "auc": float(auc_value),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "fpr": fpr,
        "tpr": tpr,
        "confusion_matrix": cm,
        "feature_importance": feature_importance.head(15) if feature_importance is not None else None,
    }


# -----------------------------------------------------------------------------
# Sidebar and page renderers
# -----------------------------------------------------------------------------


def render_sidebar() -> str:
    with st.sidebar:
        st.title("Navigation")
        page = st.radio(
            "Choose a page",
            [
                "Introduction",
                "Fig. 1.9 Breit-Wigner resonance",
                "Fig. 3.22 Quarkonium levels",
                "Fig. 5.31 CMS dimuon spectrum",
                "Higgs ML classifier",
            ],
        )
        st.divider()
        st.markdown("### Data and references")
        st.markdown(f"{safe_markdown_link('CERN Open Data Portal', CERN_SERVER)}")
        st.caption("Tip: use the Plotly toolbar to zoom, pan, autoscale, and save figures.")
    return page


def render_introduction() -> None:
    render_header(
        APP_TITLE,
        "A Streamlit-based companion site for selected plots and ideas from "
        f"{safe_markdown_link('Nuclear and Particle Physics: An Introduction, 3rd edition', TEXTBOOK_URL)} "
        "by B. R. Martin and G. Shaw.",
    )

    st.markdown(
        """
        ### Why this app exists
        Advanced undergraduate nuclear and particle physics textbooks often contain plots that are conceptually rich but static. This app makes selected plots explorable so that learners can change a small number of meaningful parameters, immediately see the effect, and connect the visual pattern to the physics idea.
        """
    )

    st.divider()
    st.subheader("What you can do")
    cards = st.columns(4)
    card_texts = [
        ("Breit-Wigner", "Change mass, width, and background to see how resonance peaks encode lifetime and uncertainty."),
        ("Quarkonium", "Filter charmonium and bottomonium states instead of reading two crowded static panels."),
        ("CMS dimuons", "Load real CMS educational data, select mass windows, switch scales, and fit resonance peaks."),
        ("Higgs ML", "Train a simple classifier, compare ROC/AUC, inspect confusion matrix, and discuss signal vs background."),
    ]
    for col, (title, body) in zip(cards, card_texts):
        with col:
            st.markdown(f"#### {title}")
            st.write(body)


    add_page_footer()


def render_breit_wigner_page() -> None:
    render_header(
        "Fig. 1.9 Breit-Wigner Resonance",
        "Use the controls to connect the peak mass, natural width, and lifetime of an unstable state.",
    )

    graph_col, control_col = st.columns([3, 1])
    with control_col:
        st.markdown("### Controls")
        sim_mass = st.slider("Peak mass M [GeV/c²]", 1.2, 2.4, 1.68, 0.01)
        sim_width = st.slider("Natural width Γ [GeV]", 0.01, 0.30, 0.12, 0.01)
        sim_amp = st.slider("Peak amplitude", 10, 120, 65, 1)
        sim_bg = st.slider("Constant background", 0, 60, 25, 1)

    with graph_col:
        w_vals = np.linspace(1.2, 2.4, 800)
        n_vals = breit_wigner_peak(w_vals, sim_amp, sim_mass, sim_width, sim_bg)
        gamma_half = sim_width / 2.0
        y_half = sim_bg + sim_amp / 2.0

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=w_vals,
                y=n_vals,
                mode="lines",
                name="Breit-Wigner + background",
                hovertemplate="W=%{x:.3f} GeV<br>N(W)=%{y:.2f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[sim_mass - gamma_half, sim_mass + gamma_half],
                y=[y_half, y_half],
                mode="lines+markers",
                name="FWHM = Γ",
                line=dict(dash="dash"),
            )
        )
        fig.add_vline(x=sim_mass, line_dash="dot", annotation_text="M", annotation_position="top")
        fig.add_vline(x=sim_mass - gamma_half, line_dash="dot", annotation_text="M - Γ/2", annotation_position="top")
        fig.add_vline(x=sim_mass + gamma_half, line_dash="dot", annotation_text="M + Γ/2", annotation_position="top")
        fig.update_layout(
            xaxis_title="Centre-of-mass energy W [GeV]",
            yaxis_title="Relative event count N(W)",
            template="plotly_white",
            height=460,
            hovermode="x unified",
            margin=dict(t=40, b=40),
        )
        plotly_chart(fig)

    st.markdown(
        r"""
        ### Interpretation
        A resonance is a short-lived state that appears as a peak in the invariant-mass or cross-section distribution. In the Breit-Wigner form,

        $$N(W)=\frac{N_{\max}(\Gamma/2)^2}{(W-M)^2+(\Gamma/2)^2}+\text{background},$$

        the peak position estimates the mass $M$, and the full width at half maximum estimates the natural width $\Gamma$. A broader peak means a shorter lifetime because $\tau \approx \hbar/\Gamma$.
        """
    )

    hbar_gev_s = 6.582119569e-25
    lifetime = hbar_gev_s / sim_width
    sci_str = f"{lifetime:.2e}"
    base, exp = sci_str.split('e')
    exp = int(exp)
    superscripts = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

    st.metric("Estimated mean lifetime τ", f"{base}·10{str(exp).translate(superscripts)} s")

    add_page_footer()


def render_quarkonium_page() -> None:
    render_header(
        "Fig. 3.22 Energy Levels of Charmonium and Bottomonium",
        "Filter the heavy quark-antiquark spectra to compare their level patterns.",
    )

    # Labels and masses follow the textbook figure. Question marks are kept where
    # the figure marks quantum-number assignments as not yet confirmed.
    states = pd.DataFrame(
        [
            # Charmonium: c cbar
            ("Charmonium", "1S0", "\u03b7<sub>c</sub>(2.98)", "eta_c(2.98)", 2.98),
            ("Charmonium", "3S1", "J/\u03c8(3.10)", "J/psi(3.10)", 3.10),
            ("Charmonium", "1S0", "\u03b7<sub>c</sub>(3.64)", "eta_c(3.64)", 3.64),
            ("Charmonium", "3S1", "\u03c8(3.69)", "psi(3.69)", 3.69),
            ("Charmonium", "1P1", "h<sub>c</sub>(3.53)", "h_c(3.53)", 3.53),
            ("Charmonium", "3P0", "\u03c7<sub>c0</sub>(3.42)", "chi_c0(3.42)", 3.42),
            ("Charmonium", "3P1", "\u03c7<sub>c1</sub>(3.51)", "chi_c1(3.51)", 3.51),
            ("Charmonium", "3P2", "\u03c7<sub>c2</sub>(3.56)", "chi_c2(3.56)", 3.56),
            # Bottomonium: b bbar
            ("Bottomonium", "1S0", "\u03b7<sub>b</sub>(9.40)", "eta_b(9.40)", 9.40),
            ("Bottomonium", "3S1", "\u03a5(9.46)", "Upsilon(9.46)", 9.46),
            ("Bottomonium", "1S0", "\u03b7<sub>b</sub>(10.00)?", "eta_b(10.00)?", 10.00),
            ("Bottomonium", "3S1", "\u03a5(10.02)", "Upsilon(10.02)", 10.02),
            ("Bottomonium", "1P1", "h<sub>b</sub>(9.90)", "h_b(9.90)", 9.90),
            ("Bottomonium", "3P0", "\u03c7<sub>b0</sub>(9.86)", "chi_b0(9.86)", 9.86),
            ("Bottomonium", "3P1", "\u03c7<sub>b1</sub>(9.89)", "chi_b1(9.89)", 9.89),
            ("Bottomonium", "3P2", "\u03c7<sub>b2</sub>(9.91)", "chi_b2(9.91)", 9.91),
            ("Bottomonium", "3S1", "\u03a5(10.36)", "Upsilon(10.36)", 10.36),
            ("Bottomonium", "1P1", "h<sub>b</sub>(10.26)?", "h_b(10.26)?", 10.26),
            ("Bottomonium", "3P0", "\u03c7<sub>b0</sub>(10.23)?", "chi_b0(10.23)?", 10.23),
            ("Bottomonium", "3P1", "\u03c7<sub>b1</sub>(10.26)?", "chi_b1(10.26)?", 10.26),
            ("Bottomonium", "3P2", "\u03c7<sub>b2</sub>(10.27)?", "chi_b2(10.27)?", 10.27),
            ("Bottomonium", "1D2", "\u03a5(10.16)", "Upsilon(10.16)", 10.16),
        ],
        columns=["family", "level", "label_html", "label_plain", "mass"],
    )

    level_mapping = {
        "1S0": (
            1,
            "<sup>1</sup>S<sub>0</sub><br>0<sup>-+</sup>",
            "0<sup>−+</sup> (<sup>1</sup>S<sub>0</sub>)",
        ),
        "3S1": (
            2,
            "<sup>3</sup>S<sub>1</sub><br>1<sup>--</sup>",
            "1<sup>−−</sup> (<sup>3</sup>S<sub>1</sub>)",
        ),
        "1P1": (
            3,
            "<sup>1</sup>P<sub>1</sub><br>1<sup>+-</sup>",
            "1<sup>+−</sup> (<sup>1</sup>P<sub>1</sub>)",
        ),
        "3P0": (
            4,
            "<sup>3</sup>P<sub>0</sub><br>0<sup>++</sup>",
            "0<sup>++</sup> (<sup>3</sup>P<sub>0</sub>)",
        ),
        "3P1": (
            5,
            "<sup>3</sup>P<sub>1</sub><br>1<sup>++</sup>",
            "1<sup>++</sup> (<sup>3</sup>P<sub>1</sub>)",
        ),
        "3P2": (
            6,
            "<sup>3</sup>P<sub>2</sub><br>2<sup>++</sup>",
            "2<sup>++</sup> (<sup>3</sup>P<sub>2</sub>)",
        ),
        "1D2": (
            7,
            "<sup>1</sup>D<sub>2</sub><br>2<sup>--</sup>",
            "2<sup>−−</sup> (<sup>1</sup>D<sub>2</sub>)",
        ),
    }
    states["x"] = states["level"].map(lambda key: level_mapping[key][0])
    states["jpc"] = states["level"].map(lambda key: level_mapping[key][2])

    graph_col, control_col = st.columns([3, 1])
    with control_col:
        st.markdown("### Controls")
        family = st.selectbox(
            "Particle family",
            ["Absolute mass comparison", "Charmonium only", "Bottomonium only"],
            index=0,
        )

    if family == "Charmonium only":
        plot_df = states[states["family"] == "Charmonium"].copy()
        y_range = [2.85, 3.82]
        tick_keys = ["1S0", "3S1", "1P1", "3P0", "3P1", "3P2"]
        thresholds = [("Charm threshold", 3.73)]
    elif family == "Bottomonium only":
        plot_df = states[states["family"] == "Bottomonium"].copy()
        y_range = [9.30, 10.68]
        tick_keys = ["1S0", "3S1", "1P1", "3P0", "3P1", "3P2", "1D2"]
        thresholds = [("Bottom threshold", 10.56)]
    else:
        plot_df = states.copy()
        y_range = [2.75, 10.78]
        tick_keys = ["1S0", "3S1", "1P1", "3P0", "3P1", "3P2", "1D2"]
        thresholds = [("Charm threshold", 3.73), ("Bottom threshold", 10.56)]

    level_color = "#198754"
    label_offset = 0.025 * (y_range[1] - y_range[0])

    with graph_col:
        fig = go.Figure()
        for _, row in plot_df.iterrows():
            fig.add_trace(
                go.Scatter(
                    x=[row["x"] - 0.28, row["x"] + 0.28],
                    y=[row["mass"], row["mass"]],
                    mode="lines",
                    line=dict(width=4, color=level_color),
                    hovertemplate=(
                        f"<b>{row['label_html']}</b><br>"
                        f"Family: {row['family']}<br>"
                        f"Mass: {row['mass']:.2f} GeV/c<sup>2</sup><br>"
                        f"J<sup>PC</sup>: {row['jpc']}<extra></extra>"
                    ),
                    hoverlabel=dict(align="left"),
                    showlegend=False,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[row["x"]],
                    y=[row["mass"] + label_offset],
                    text=[row["label_html"]],
                    mode="text",
                    textfont=dict(size=13),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

        for text_label, threshold_mass in thresholds:
            fig.add_hline(
                y=threshold_mass,
                line_dash="dash",
                line_width=2,
                line_color="rgba(30, 42, 80, 0.85)",
                annotation_text=text_label,
                annotation_position="top left",
            )

        fig.update_layout(
            xaxis=dict(
                tickvals=[level_mapping[key][0] for key in tick_keys],
                ticktext=[level_mapping[key][1] for key in tick_keys],
                title="Spectroscopic state J<sup>PC</sup>",
                range=[0.5, len(tick_keys) + 0.5],
            ),
            yaxis=dict(title="Mass [GeV/c^2]", range=y_range),
            template="plotly_white",
            height=560,
            hovermode="closest",
            margin=dict(t=50, b=60),
        )
        plotly_chart(fig)

    st.markdown(
        r"""
        ### Interpretation
        Charmonium ($c\bar{c}$) and bottomonium ($b\bar{b}$) are heavy quark-antiquark bound states. The particle symbol is followed by its absolute mass in GeV/$c^2$, and a question mark indicates a state whose quantum numbers were not confirmed. The absolute masses are very different, but the level patterns are similar, which supports the idea that both systems are governed by a common strong-interaction potential.
        """
    )

    add_page_footer()


def render_dimuon_page() -> None:
    render_header(
        "Fig. 5.31 CMS Dimuon Invariant-Mass Spectrum",
        "Use CMS Open Data to reproduce the idea of a dilepton mass spectrum and fit selected resonance peaks.",
    )

    control_col, output_col = st.columns([1, 3])
    with control_col:
        st.markdown("### Controls")
        n_rows = st.slider(
            "Events to read from CERN file",
            min_value=20_000,
            max_value=DIMUON_MAX_ROWS,
            value=DIMUON_DEFAULT_ROWS,
            step=10_000,
        )
        focus = st.selectbox(
            "Mass window preset",
            ["Full educational range", "J/psi", "Upsilon family", "Z boson"],
            index=0,
        )
        default_range = mass_window_for_peak(focus)
        mass_range = st.slider(
            "Mass window [GeV/c²]",
            min_value=2.0,
            max_value=120.0,
            value=default_range,
            step=0.1 if default_range[1] < 20 else 0.5,
            key=f"mass_range_{focus}",
        )
        bin_width = st.slider(
            "Bin width [GeV/c²]",
            min_value=0.01,
            max_value=2.0,
            value=0.05 if mass_range[1] <= 12 else 0.50,
            step=0.01,
            key=f"bin_width_{focus}",
        )
        y_scale = st.radio("Y-axis scale", ["Logarithmic", "Linear"], index=0)
        apply_fit = st.checkbox(
            "Fit one peak in this window",
            value=focus != "Full educational range",
            key=f"apply_fit_{focus}",
        )

    with output_col:
        try:
            with st.spinner(f"Loading {n_rows:,} CMS dimuon rows... (It takes about 2 minutes)"):
                df, source_note, url = load_dimuon_data(int(n_rows))
        except Exception as exc:
            st.error("The CMS dimuon dataset could not be loaded.")
            st.exception(exc)
            return

        filtered_df = df
        filtered_mass = filtered_df.loc[
            (filtered_df["mass"] >= mass_range[0]) & (filtered_df["mass"] <= mass_range[1]),
            "mass",
        ].dropna()

        m1, m2 = st.columns(2)
        m1.metric("Events loaded", f"{len(df):,}")
        m2.metric("Events in window", f"{len(filtered_mass):,}")

        bins = np.arange(mass_range[0], mass_range[1] + bin_width, bin_width)
        if len(bins) < 3:
            st.warning("Use a wider mass range or a smaller bin width.")
            return

        counts, edges = np.histogram(filtered_mass, bins=bins)
        centers = (edges[:-1] + edges[1:]) / 2.0

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=centers,
                y=counts,
                width=bin_width,
                name="CMS dimuon events",
                opacity=0.85,
                hovertemplate="Mass=%{x:.3f} GeV/c²<br>Events=%{y}<extra></extra>",
            )
        )

        fit_result_text = None
        if apply_fit and len(centers) > 8 and counts.max() > 0:
            try:
                max_idx = int(np.argmax(counts))
                guess_mass = float(centers[max_idx])
                guess_amp = float(max(counts[max_idx], 1))
                guess_bg = float(max(np.median(counts), 0.0))
                p0 = [guess_amp, guess_mass, max(bin_width * 2.0, 0.02), 0.0, 0.0, guess_bg]
                bounds = (
                    [0.0, mass_range[0], 0.001, -np.inf, -np.inf, -np.inf],
                    [np.inf, mass_range[1], max(0.01, (mass_range[1] - mass_range[0]) / 1.5), np.inf, np.inf, np.inf],
                )
                weights = np.sqrt(np.maximum(counts, 1.0))
                popt, pcov = curve_fit(
                    breit_wigner_bg,
                    centers,
                    counts,
                    p0=p0,
                    sigma=weights,
                    absolute_sigma=False,
                    bounds=bounds,
                    maxfev=10000,
                )
                x_fit = np.linspace(mass_range[0], mass_range[1], 1200)
                y_fit = breit_wigner_bg(x_fit, *popt)
                mass_unc = math.sqrt(abs(pcov[1, 1])) if pcov.shape == (6, 6) else float("nan")
                width_unc = math.sqrt(abs(pcov[2, 2])) if pcov.shape == (6, 6) else float("nan")
                fig.add_trace(
                    go.Scatter(
                        x=x_fit,
                        y=y_fit,
                        mode="lines",
                        name=f"Breit-Wigner fit: M={popt[1]:.3f} GeV, Gamma={popt[2]:.3f} GeV",
                        line=dict(width=3),
                    )
                )
                fit_result_text = (
                    f"Fitted peak mass: **{popt[1]:.4f} +/- {mass_unc:.4f} GeV/c²**; "
                    f"fitted width: **{popt[2]:.4f} +/- {width_unc:.4f} GeV**. "
                    "For broad windows or overlapping peaks, narrow the window before interpreting the fit."
                )
            except Exception as exc:
                st.warning(f"Fit did not converge. Try a narrower window around a single peak. Details: {exc}")

        fig.update_layout(
            title="Dimuon invariant-mass spectrum",
            xaxis_title="Invariant mass M(\u03bc<sup>+</sup>\u03bc<sup>-</sup>) [GeV/c²]",
            yaxis_title=f"Events / {bin_width:.2f} GeV/c²",
            yaxis_type="log" if y_scale == "Logarithmic" else "linear",
            template="plotly_white",
            height=520,
            hovermode="x unified",
            bargap=0.02,
            margin=dict(t=50, b=40),
        )
        plotly_chart(fig)

        if fit_result_text:
            st.success(fit_result_text)

    st.markdown(
        r"""
        ### Interpretation
        Neutral resonances such as the $J/\psi$, $\Upsilon$, and $Z$ boson can decay to oppositely charged muon pairs. The detector measures the daughter muons, and the parent mass is reconstructed from the invariant-mass relation

        $$M = \sqrt{(E_1+E_2)^2-(\vec{p}_1+\vec{p}_2)^2}.$$

        A logarithmic y-axis is useful because the low-mass resonances and the high-mass $Z$ peak occur on very different event-count scales. The fit option uses a Breit-Wigner peak plus a smooth quadratic background, so it is most meaningful when the selected window contains one dominant peak.
        """
    )

    with st.expander("Dataset provenance", expanded=False):
        st.write(f"CERN Open Data record: {DIMUON_RECID}")
        st.write(f"Resolved file URL: {url}")
        st.write(f"Rows requested for this run: {int(n_rows):,}")
        st.write("The record is an education/outreach derived CMS dataset, not a full physics-analysis dataset.")
        st.dataframe(df.head(20), width="stretch")

    add_page_footer()


def render_ml_page() -> None:
    render_header(
        "Higgs-Boson Machine-Learning Classifier",
        "Train a simple supervised model that tries to distinguish signal-like Higgs events from background-like events using CERN Open Data.",
    )

    st.markdown(
        """
        The textbook discusses Higgs production, decay, and discovery in the electroweak-unification chapter. This page extends that physics idea into a modern data-science question: **Can event-level features help a model separate Higgs-like signal from background?**

        For fast public deployment, the live demo reads only a small compressed prefix of the ATLAS Higgs Machine Learning Challenge file, caches that compact sample, and then trains on a user-selected stratified subset. The related CMS Higgs-to-bottom-quark dataset is listed below as an extension, but it is larger and better suited to a notebook or batch workflow rather than an auto-training Streamlit page.
        """
    )

    controls, output = st.columns([1, 3])
    with controls:
        st.markdown("### ML controls")
        model_name = st.selectbox(
            "Classifier",
            ["Logistic regression", "Random forest", "XGBoost", "Neural network"],
            index=1,
        )
        max_rows = st.slider("ML events to train/test", 1_000, HIGGS_MAX_ROWS, HIGGS_DEFAULT_ROWS, 500)
        test_size = st.slider("Test-set fraction", 0.15, 0.40, 0.25, 0.05)
        random_state = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)
        n_estimators = st.slider("Trees / boosting rounds", 10, 60, 25, 5)
        max_depth = st.slider("Tree max depth", 2, 5, 3, 1)
        hidden_units = st.slider("Neural-network hidden units", 8, 64, 24, 8)

    with output:
        if model_name == "XGBoost" and not XGBOOST_AVAILABLE:
            st.error("XGBoost is not available in this environment. Add xgboost to requirements.txt or choose another model.")
            return

        with st.spinner("Loading the cached compact CERN sample and training the classifier..."):
            try:
                results = train_higgs_classifier(
                    model_name=model_name,
                    max_rows=max_rows,
                    test_size=float(test_size),
                    random_state=int(random_state),
                    n_estimators=int(n_estimators),
                    max_depth=int(max_depth),
                    hidden_units=int(hidden_units),
                )
            except Exception as exc:
                st.error("The machine-learning pipeline failed.")
                st.exception(exc)
                return

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("AUC", f"{results['auc']:.3f}")
        c2.metric("Accuracy", f"{results['accuracy']:.3f}")
        c3.metric("Precision", f"{results['precision']:.3f}")
        c4.metric("Recall", f"{results['recall']:.3f}")
        c5.metric("F1", f"{results['f1']:.3f}")
        st.caption(
            f"Compact CERN sample after label filtering: {results['n_loaded_events']:,} events. "
            f"Model train/test sample: {results['n_events']:,} events, {results['n_features']} features. "
            f"Signal: {results['label_counts']['signal']:,}; background: {results['label_counts']['background']:,}."
        )
        if results.get("sample_note"):
            st.caption(results["sample_note"])

        roc_fig = go.Figure()
        roc_fig.add_trace(
            go.Scatter(
                x=results["fpr"],
                y=results["tpr"],
                mode="lines",
                name=f"{results['model_name']} ROC (AUC={results['auc']:.3f})",
            )
        )
        roc_fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random classifier",
                line=dict(dash="dash"),
            )
        )
        roc_fig.update_layout(
            title="Receiver operating characteristic (ROC)",
            xaxis_title="False positive rate: background classified as signal",
            yaxis_title="True positive rate: signal efficiency",
            template="plotly_white",
            height=460,
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1]),
            margin=dict(t=50, b=40),
        )
        plotly_chart(roc_fig)

        left, right = st.columns(2)
        with left:
            cm = results["confusion_matrix"]
            cm_fig = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=["Predicted background", "Predicted signal"],
                    y=["True background", "True signal"],
                    text=cm,
                    texttemplate="%{text}",
                    hovertemplate="%{y}<br>%{x}<br>Events=%{z}<extra></extra>",
                )
            )
            cm_fig.update_layout(title="Confusion matrix at threshold 0.5", height=360, template="plotly_white")
            plotly_chart(cm_fig)

        with right:
            importance = results["feature_importance"]
            if importance is not None and not importance.empty:
                imp_fig = go.Figure(
                    go.Bar(
                        x=importance["importance"][::-1],
                        y=importance["feature"][::-1],
                        orientation="h",
                        hovertemplate="%{y}<br>Importance=%{x:.4f}<extra></extra>",
                    )
                )
                imp_fig.update_layout(title="Top model features", height=360, template="plotly_white")
                plotly_chart(imp_fig)
            else:
                st.info("Feature-importance display is not available for this neural-network model.")

    st.markdown(
        """
        The ROC curve summarizes the trade-off between selecting more Higgs-like signal events and accidentally accepting more background events. AUC near 0.5 means the model is close to random guessing; a higher AUC means the features contain useful separation information.

        This activity is deliberately small and transparent. Logistic regression provides a linear baseline, random forest and XGBoost model nonlinear feature interactions, and the neural network shows how a simple multilayer model can be trained in the same pipeline. In a real high-energy physics analysis, the model would also require careful systematic-uncertainty studies, event weights, independent validation samples, and collaboration-specific analysis choices.
        """
    )

    with st.expander("Dataset provenance and CMS extension", expanded=False):
        st.markdown(
            f"""
            **Live demo dataset**
            - CERN Open Data record: **{HIGGS_ML_RECID}**
            - Resolved file URL: `{results['url']}`
            - Loading note: {results['source_note']}
            - ML page speed note: the remote CERN gzip file is read once through a prefix loader and reused from Streamlit/local cache during widget changes.
            - Labels: `s` for signal and `b` for background.

            **Related CMS ML dataset for a larger project**
            - CERN Open Data record: **{CMS_HBB_RECID}**
            - Topic: Higgs-to-bottom-quark tagging with jet, track, and secondary-vertex features.
            - Why it is not downloaded here by default: the CMS H(bb) ML samples are much larger than a responsive public Streamlit page needs. They are excellent for a notebook-based extension, batch training, or a separate research-oriented app.
            """
        )

    add_page_footer()


# -----------------------------------------------------------------------------
# Main app
# -----------------------------------------------------------------------------


def main() -> None:
    page = render_sidebar()
    if page == "Introduction":
        render_introduction()
    elif page == "Fig. 1.9 Breit-Wigner resonance":
        render_breit_wigner_page()
    elif page == "Fig. 3.22 Quarkonium levels":
        render_quarkonium_page()
    elif page == "Fig. 5.31 CMS dimuon spectrum":
        render_dimuon_page()
    elif page == "Higgs ML classifier":
        render_ml_page()


if __name__ == "__main__":
    main()
