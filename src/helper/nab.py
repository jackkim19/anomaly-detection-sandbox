"""Load the Numenta Anomaly Benchmark (NAB) corpus with its anomaly labels.

Data: the Kaggle mirror ``boltzmannbrain/nab`` (58 univariate series in 7
categories), downloaded once with kagglehub and cached in ~/.cache/kagglehub.

Labels: the Kaggle mirror has none, so they are fetched from the official
repository (github.com/numenta/NAB), pinned to one commit, and cached in
data/nab/labels/ inside this repo.

    from helper import nab

    catalog = nab.list_series()                     # one row per series
    df = nab.load_series("realKnownCause/nyc_taxi") # index: timestamp

Quirks of the raw files that callers should know about:
- Kaggle lists 63 files: 58 series, the README, and macOS junk
  (``__MACOSX/._*.csv``, ``.DS_Store``). Only the 58 are returned here.
- Timestamps are local time. Several files repeat timestamps at daylight
  saving changes, and machine_temperature_system_failure repeats a whole hour
  (rows go backwards in time). ``load_series`` keeps the raw rows by default,
  which is what NAB scores; pass ``dedupe`` to get one row per timestamp.
- realTraffic series are irregularly sampled (about 25-60% of gaps differ from
  the usual step), so resample before using lag-based methods.
"""

from __future__ import annotations

import json
import math
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Literal

import kagglehub
import pandas as pd

KAGGLE_HANDLE = "boltzmannbrain/nab/versions/1"
LABELS_COMMIT = "ea702d75cc2258d9d7dd35ca8e5e2539d71f3140"
LABELS_URL = "https://raw.githubusercontent.com/numenta/NAB/{commit}/labels/{name}"
LABELS_DIR = Path(__file__).resolve().parents[2] / "data" / "nab" / "labels"

# NAB treats the start of each series as a warm-up period that is not scored:
# the first 15% of rows, capped at 750 (nab/util.py getProbationPeriod).
PROBATION_PERCENT = 0.15

CATEGORIES = (
    "artificialNoAnomaly",
    "artificialWithAnomaly",
    "realAdExchange",
    "realAWSCloudwatch",
    "realKnownCause",
    "realTraffic",
    "realTweets",
)

Dedupe = Literal["first", "mean"]


@lru_cache(maxsize=1)
def data_dir() -> Path:
    """Return the local folder of the Kaggle dataset, downloading it on first use."""
    return Path(kagglehub.dataset_download(KAGGLE_HANDLE))


def _read_labels(name: str) -> dict:
    path = LABELS_DIR / LABELS_COMMIT[:7] / name
    if not path.exists():
        url = LABELS_URL.format(commit=LABELS_COMMIT, name=name)
        with urllib.request.urlopen(url, timeout=30) as response:
            payload = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return json.loads(path.read_text())


def _key(raw_key: str) -> str:
    """'realKnownCause/nyc_taxi.csv' -> 'realKnownCause/nyc_taxi'."""
    return raw_key.removesuffix(".csv")


@lru_cache(maxsize=1)
def anomaly_windows() -> dict[str, tuple[tuple[pd.Timestamp, pd.Timestamp], ...]]:
    """Labelled anomaly windows (start, end), inclusive, per series key.

    These are what NAB scores against: each window is centred on a labelled
    anomaly and spans about 10% of the series, split across its windows.
    """
    raw = _read_labels("combined_windows.json")
    return {
        _key(k): tuple((pd.Timestamp(a), pd.Timestamp(b)) for a, b in v)
        for k, v in raw.items()
    }


@lru_cache(maxsize=1)
def anomaly_points() -> dict[str, tuple[pd.Timestamp, ...]]:
    """Labelled anomaly timestamps (the centre of each window), per series key."""
    raw = _read_labels("combined_labels.json")
    return {_key(k): tuple(pd.Timestamp(t) for t in v) for k, v in raw.items()}


def probation_length(n_rows: int) -> int:
    """Number of leading rows NAB leaves unscored for a series of n_rows."""
    return int(min(math.floor(PROBATION_PERCENT * n_rows), PROBATION_PERCENT * 5000))


def _series_paths() -> dict[str, Path]:
    paths = {}
    for path in sorted(data_dir().glob("*/*/*.csv")):
        category = path.parent.name
        # Real files sit at <category>/<category>/<name>.csv; skip macOS junk.
        if category != path.parent.parent.name or path.name.startswith("._"):
            continue
        paths[f"{category}/{path.stem}"] = path
    return paths


def list_series() -> pd.DataFrame:
    """One row per series: key, category, name, label counts and file path."""
    windows = anomaly_windows()
    rows = [
        {
            "key": key,
            "category": key.split("/")[0],
            "name": key.split("/")[1],
            "n_windows": len(windows.get(key, ())),
            "path": path,
        }
        for key, path in _series_paths().items()
    ]
    return pd.DataFrame(rows)


def load_series(key: str, dedupe: Dedupe | None = None) -> pd.DataFrame:
    """Load one series as a DataFrame indexed by timestamp.

    Columns:
        value              the metric
        is_anomaly_window  row falls inside a labelled anomaly window
        is_anomaly_point   row is a labelled anomaly timestamp
        is_probation       row is in NAB's unscored warm-up period

    dedupe:
        None     keep the raw rows in file order (what NAB scores); the index
                 may repeat timestamps and, in one file, go backwards
        "first"  sort by time and keep the first row of each timestamp
        "mean"   sort by time and average the values of each timestamp
    """
    paths = _series_paths()
    if key not in paths:
        raise KeyError(f"Unknown NAB series {key!r}; see list_series()['key']")

    df = pd.read_csv(paths[key], parse_dates=["timestamp"])
    ts = df["timestamp"]

    in_window = pd.Series(False, index=df.index)
    for start, end in anomaly_windows().get(key, ()):
        in_window |= ts.between(start, end)
    df["is_anomaly_window"] = in_window
    df["is_anomaly_point"] = ts.isin(anomaly_points().get(key, ()))
    # Probation is defined on the raw row count, before any deduplication.
    df["is_probation"] = df.index < probation_length(len(df))

    if dedupe == "first":
        df = df.sort_values("timestamp", kind="stable").drop_duplicates("timestamp")
    elif dedupe == "mean":
        df = df.groupby("timestamp", sort=True).agg(
            value=("value", "mean"),
            is_anomaly_window=("is_anomaly_window", "any"),
            is_anomaly_point=("is_anomaly_point", "any"),
            is_probation=("is_probation", "all"),
        ).reset_index()
    elif dedupe is not None:
        raise ValueError(f"dedupe must be None, 'first' or 'mean', not {dedupe!r}")

    return df.set_index("timestamp")


def load_category(category: str, dedupe: Dedupe | None = None) -> pd.DataFrame:
    """Load every series in a category into one long DataFrame with a 'series' column."""
    if category not in CATEGORIES:
        raise KeyError(f"Unknown NAB category {category!r}; expected one of {CATEGORIES}")
    keys = [k for k in _series_paths() if k.startswith(f"{category}/")]
    frames = [load_series(k, dedupe=dedupe).assign(series=k.split("/")[1]) for k in keys]
    return pd.concat(frames)
