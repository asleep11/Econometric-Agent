"""Canonical column schemas, status enums, and CSV I/O helpers.

Every artifact the agent produces is read/written through this module so the
column names and value domains in the design doc stay in one place.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

# --- status domain (§3.4) ---------------------------------------------------
STATUS_PASS = "pass"
STATUS_PARTIAL = "partial"
STATUS_PAUSE = "pause"
STATUS_LABELS = {
    STATUS_PASS: "通过",
    STATUS_PARTIAL: "部分通过",
    STATUS_PAUSE: "暂停",
}

# --- data_request.csv (§3.1) ------------------------------------------------
REQUEST_COLUMNS = [
    "variable", "instrument", "asset_class", "market", "start_date", "end_date",
    "frequency", "unit", "timezone", "price_basis", "available_by", "required",
    "purpose", "missing_handling", "provider_preference",
]

# --- data_manifest.csv (§3.2) ----------------------------------------------
MANIFEST_COLUMNS = [
    "snapshot_id", "variable", "instrument", "provider", "raw_symbol", "endpoint",
    "params", "extension_version", "fetched_at", "available_at_basis",
    "license_scope", "file_checksum", "row_count", "start_date", "end_date",
    "snapshot_path", "status", "notes",
]

# --- specification_ledger.csv (§5) -----------------------------------------
LEDGER_COLUMNS = [
    "run_id", "created_at", "case_id", "model", "model_version", "batch_id", "price_basis",
    "include_intercept", "benchmark", "window",
    "sample_start", "sample_end", "n", "snapshot_id", "se_type", "se_lag", "formula",
    "alpha", "intercept", "intercept_se", "intercept_ci_low", "intercept_ci_high",
    "beta", "beta_se", "beta_ci_low", "beta_ci_high", "r2", "sigma",
    "event_date", "actual_return", "benchmark_return", "benchmark_contribution",
    "intercept_contribution", "unexplained_return", "pred_se", "t_stat",
    "p_value", "residual_percentile", "status", "adopted", "rationale", "notes",
]
LEDGER_STRING_COLUMNS = [
    "run_id", "created_at", "case_id", "model", "model_version", "batch_id", "price_basis",
    "benchmark", "sample_start", "sample_end", "snapshot_id", "se_type", "formula",
    "event_date", "status", "rationale", "notes",
]
LEDGER_NUMERIC_COLUMNS = [
    "window", "n", "se_lag", "alpha", "intercept", "intercept_se", "intercept_ci_low",
    "intercept_ci_high", "beta", "beta_se", "beta_ci_low", "beta_ci_high", "r2",
    "sigma", "actual_return", "benchmark_return", "benchmark_contribution",
    "intercept_contribution", "unexplained_return", "pred_se", "t_stat",
    "p_value", "residual_percentile",
]
LEDGER_BOOL_COLUMNS = ["adopted", "include_intercept"]

# --- exclusions.csv / events_aligned.csv / analysis_sample.parquet ----------
EXCLUSION_COLUMNS = ["start_date", "end_date", "variable", "reason"]
EVENT_COLUMNS = [
    "event_id", "title", "first_public_at", "timezone", "source", "source_url",
    "available_session", "relation",
]
SAMPLE_REQUIRED_COLUMNS = [
    "start_date", "end_date", "stock_return", "market_return", "sample_role", "snapshot_id",
]
SAMPLE_ROLES = ("fit", "event")
BENCHMARK_COLUMNS = {
    "market": "market_return",
    "industry": "industry_return",
    "peer": "peer_return",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_csv(path: Path, df: pd.DataFrame, columns: list[str]) -> None:
    path = Path(path)
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            out[col] = np.nan
    out = out[columns]
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8")


# ---- request ---------------------------------------------------------------
def read_request(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in REQUEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"data_request.csv is missing columns: {missing}")
    df["required"] = df["required"].str.strip().str.lower().isin(["true", "1", "yes", "y"])
    return df


def write_request(path: Path, rows) -> pd.DataFrame:
    df = pd.DataFrame(list(rows))
    _write_csv(Path(path), df, REQUEST_COLUMNS)
    return df


# ---- manifest --------------------------------------------------------------
def read_manifest(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in MANIFEST_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df["row_count"] = pd.to_numeric(df["row_count"], errors="coerce").fillna(0).astype(int)
    return df[MANIFEST_COLUMNS]


def write_manifest(path: Path, df: pd.DataFrame) -> None:
    _write_csv(Path(path), df, MANIFEST_COLUMNS)


def latest_ok_manifest_row(manifest: pd.DataFrame, variable: str,
                           instrument: str | None = None) -> pd.Series | None:
    """Last successful acquisition for a variable (optionally constrained to an exact instrument)."""
    ok = manifest[(manifest["variable"] == variable) & (manifest["status"] == "ok")]
    if instrument is not None and str(instrument).strip():
        target = str(instrument).strip().upper()
        ok = ok[ok["instrument"].astype(str).str.strip().str.upper() == target]
    if ok.empty:
        return None
    return ok.iloc[-1]


# ---- ledger ----------------------------------------------------------------
def read_ledger(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    df = pd.read_csv(path, dtype={c: str for c in LEDGER_STRING_COLUMNS})
    for col in LEDGER_COLUMNS:
        if col not in df.columns:
            df[col] = "" if col in LEDGER_STRING_COLUMNS else np.nan
    for col in LEDGER_STRING_COLUMNS:
        df[col] = df[col].fillna("").astype(str)
    for col in LEDGER_NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in LEDGER_BOOL_COLUMNS:
        df[col] = df[col].map(lambda v: str(v).strip().lower() in ("true", "1", "yes")).astype(bool)
    return df[LEDGER_COLUMNS]

def write_ledger(path: Path, df: pd.DataFrame) -> None:
    _write_csv(Path(path), df, LEDGER_COLUMNS)


def upsert_ledger(path: Path, row: dict) -> pd.DataFrame:
    df = read_ledger(path)
    new = pd.DataFrame([row])
    if not df.empty:
        df = df[df["run_id"] != row["run_id"]].copy()
        if bool(row.get("adopted")):
            df["adopted"] = False
        df = pd.concat([df, new], ignore_index=True)
    else:
        df = new
    for col in LEDGER_STRING_COLUMNS:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    for col in LEDGER_NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in LEDGER_BOOL_COLUMNS:
        df[col] = df[col].map(lambda v: str(v).strip().lower() in ("true", "1", "yes")).astype(bool)
    write_ledger(path, df)
    return df


# ---- misc ------------------------------------------------------------------
def read_exclusions(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=EXCLUSION_COLUMNS)
    return pd.read_csv(path, dtype=str, keep_default_na=False)[EXCLUSION_COLUMNS]


def write_exclusions(path: Path, df: pd.DataFrame) -> None:
    _write_csv(Path(path), df, EXCLUSION_COLUMNS)


def read_events_aligned(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=EVENT_COLUMNS)
    return pd.read_csv(path, dtype=str, keep_default_na=False)[EVENT_COLUMNS]


def write_events_aligned(path: Path, df: pd.DataFrame) -> None:
    _write_csv(Path(path), df, EVENT_COLUMNS)
