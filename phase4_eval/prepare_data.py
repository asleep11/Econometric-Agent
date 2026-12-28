"""Phase 4 Data Preparation Script (Read-only extraction & cleaning into phase4_eval/).

1. Extracts econometrics_benchmark_100_pack.zip -> phase4_eval/benchmark/ (without inspecting test split).
2. Extracts and standardizes raw CSMAR archives -> phase4_eval/data_clean/ with short English names.
3. Merges the 5 daily stock return archives into a deduplicated TRD_Dalyr.parquet and derives TRD_ST_Monthly.parquet.
4. Builds Tier B market monthly return table TRD_Cnmont.parquet / .csv (by single & CSMAR composite Markettype)
   and extracts ff3, panel, panel61.
5. Generates phase4_eval/data_clean/README_schema.txt documenting filenames, columns, time spans, row counts, and units.
"""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import os
PHASE4_DIR = Path(__file__).resolve().parent
BENCHMARK_ZIP = Path(os.environ["ECON_BENCHMARK_ZIP"])
CSMAR_SRC = Path(os.environ["ECON_CSMAR_SRC"])
BENCHMARK_OUT = PHASE4_DIR / "benchmark"
DATA_CLEAN = PHASE4_DIR / "data_clean"

ST_TRDSTA_CODES = {2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 16}

DALYR_COLS = [
    "Stkcd", "Trddt", "Opnprc", "Hiprc", "Loprc", "Clsprc",
    "Dnshrtrd", "Dnvaltrd", "Dsmvosd", "Dsmvtll", "Dretwd", "Dretnd",
    "Adjprcwd", "Adjprcnd", "Markettype", "Capchgdt", "Trdsta",
    "Ahshrtrd_D", "Ahvaltrd_D", "PreClosePrice", "ChangeRatio",
    "LimitDown", "LimitUp", "LimitStatus",
]
DALYR_STR_COLS = {"Stkcd", "Trddt", "Capchgdt"}
DALYR_INT_COLS = {"Markettype", "Trdsta"}


def _find_zip(prefix: str) -> Path:
    hits = sorted(CSMAR_SRC.glob(f"{prefix}*.zip"))
    if not hits:
        raise FileNotFoundError(f"Missing CSMAR archive starting with {prefix!r} in {CSMAR_SRC}")
    return hits[0]


def _calamine_rows(source: Path | bytes):
    from python_calamine import CalamineWorkbook

    if isinstance(source, Path):
        wb = CalamineWorkbook.from_path(str(source))
    else:
        wb = CalamineWorkbook.from_filelike(io.BytesIO(source))
    sh = wb.get_sheet_by_index(0)
    if hasattr(sh, "iter_rows"):
        return sh.iter_rows()
    return iter(sh.to_python())


def _read_csmar_xlsx_df(raw_bytes: bytes) -> pd.DataFrame:
    it = _calamine_rows(raw_bytes)
    header = [str(c).strip() for c in next(it)]
    next(it, None)  # skip Chinese column description row
    next(it, None)  # skip Chinese unit row
    rows = list(it)
    return pd.DataFrame(rows, columns=header)


def step1_extract_benchmark() -> dict:
    print("[1/6] Extracting benchmark archive (read-only, no test inspection)...", flush=True)
    BENCHMARK_OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BENCHMARK_ZIP, "r") as zf:
        zf.extractall(BENCHMARK_OUT)
    q_path = BENCHMARK_OUT / "econometrics_benchmark_100.json"
    r_path = BENCHMARK_OUT / "scoring_rubric.json"
    raw = json.loads(q_path.read_text(encoding="utf-8"))
    n_total = len(raw.get("questions", []))
    n_train = sum(1 for q in raw.get("questions", []) if q.get("split") == "train")
    print(f"  benchmark extracted: total={n_total}, train={n_train}, rubric={r_path.exists()}", flush=True)
    return {"total": n_total, "train": n_train}


def step2_small_tables() -> dict[str, dict]:
    print("[2/6] Cleaning TRD_Co, IAR_Rept, TRD_Nrrate, CME_Mmaineconomicdata, ff3...", flush=True)
    DATA_CLEAN.mkdir(parents=True, exist_ok=True)
    stats: dict[str, dict] = {}

    # 1. TRD_Co
    z_co = _find_zip("公司文件")
    with zipfile.ZipFile(z_co, "r") as zf:
        csv_name = next(n for n in zf.namelist() if n.endswith("TRD_Co.csv"))
        df_co = pd.read_csv(io.BytesIO(zf.read(csv_name)), dtype=str, encoding="utf-8-sig")
    df_co["Stkcd"] = df_co["Stkcd"].astype(str).str.strip().str.zfill(6)
    df_co["Listdt"] = df_co["Listdt"].astype(str).str.strip().str[:10]
    df_co = df_co.sort_values("Stkcd").drop_duplicates("Stkcd", keep="last").reset_index(drop=True)
    df_co.to_parquet(DATA_CLEAN / "TRD_Co.parquet", index=False)
    df_co.to_csv(DATA_CLEAN / "TRD_Co.csv", index=False, encoding="utf-8-sig")
    stats["TRD_Co"] = {
        "rows": len(df_co),
        "cols": list(df_co.columns),
        "span": f"Listdt {df_co['Listdt'].min()} ~ {df_co['Listdt'].max()}",
    }

    # 2. IAR_Rept
    z_iar = _find_zip("年、中、季报基本情况文件")
    with zipfile.ZipFile(z_iar, "r") as zf:
        csv_name = next(n for n in zf.namelist() if n.endswith("IAR_Rept.csv"))
        df_iar = pd.read_csv(io.BytesIO(zf.read(csv_name)), dtype=str, encoding="utf-8-sig")
    df_iar["Stkcd"] = df_iar["Stkcd"].astype(str).str.strip().str.zfill(6)
    df_iar["Reptyp"] = pd.to_numeric(df_iar["Reptyp"], errors="coerce").astype("Int64")
    df_iar["Accper"] = df_iar["Accper"].astype(str).str.strip().str[:10]
    df_iar["Annodt"] = df_iar["Annodt"].astype(str).str.strip().str[:10]
    df_iar = df_iar.sort_values(["Stkcd", "Accper", "Annodt"]).reset_index(drop=True)
    df_iar.to_parquet(DATA_CLEAN / "IAR_Rept.parquet", index=False)
    df_iar.to_csv(DATA_CLEAN / "IAR_Rept.csv", index=False, encoding="utf-8-sig")
    stats["IAR_Rept"] = {
        "rows": len(df_iar),
        "cols": list(df_iar.columns),
        "span": f"Accper {df_iar['Accper'].min()} ~ {df_iar['Accper'].max()}",
    }

    # 3. TRD_Nrrate
    z_rf = _find_zip("无风险利率文件")
    with zipfile.ZipFile(z_rf, "r") as zf:
        x_name = next(n for n in zf.namelist() if n.endswith("TRD_Nrrate.xlsx"))
        df_rf = _read_csmar_xlsx_df(zf.read(x_name))
    df_rf["Nrr1"] = df_rf["Nrr1"].astype(str).str.strip()
    df_rf["Clsdt"] = df_rf["Clsdt"].astype(str).str.strip().str[:10]
    for c in ["Nrrdata", "Nrrdaydt", "Nrrwkdt", "Nrrmtdt"]:
        if c in df_rf.columns:
            df_rf[c] = pd.to_numeric(df_rf[c], errors="coerce").astype("float64")
    df_rf = df_rf.dropna(subset=["Clsdt"]).sort_values(["Nrr1", "Clsdt"]).drop_duplicates(["Nrr1", "Clsdt"]).reset_index(drop=True)
    df_rf.to_parquet(DATA_CLEAN / "TRD_Nrrate.parquet", index=False)
    df_rf.to_csv(DATA_CLEAN / "TRD_Nrrate.csv", index=False, encoding="utf-8-sig")
    stats["TRD_Nrrate"] = {
        "rows": len(df_rf),
        "cols": list(df_rf.columns),
        "span": f"{df_rf['Clsdt'].min()} ~ {df_rf['Clsdt'].max()}",
    }

    # 4. CME_Mmaineconomicdata
    z_cme = _find_zip("主要经济指标环比数据")
    with zipfile.ZipFile(z_cme, "r") as zf:
        x_name = next(n for n in zf.namelist() if n.endswith("CME_Mmaineconomicdata.xlsx"))
        df_cme = _read_csmar_xlsx_df(zf.read(x_name))
    df_cme["Month"] = df_cme["Month"].astype(str).str.strip().str[:7]
    df_cme["Status2"] = df_cme["Status2"].astype(str).str.strip()
    for c in ["Valueaddmom", "Fixassetinvestmom", "Retailsalegrmom"]:
        if c in df_cme.columns:
            df_cme[c] = pd.to_numeric(df_cme[c], errors="coerce").astype("float64")
    df_cme = df_cme.sort_values("Month").reset_index(drop=True)
    df_cme.to_parquet(DATA_CLEAN / "CME_Mmaineconomicdata.parquet", index=False)
    df_cme.to_csv(DATA_CLEAN / "CME_Mmaineconomicdata.csv", index=False, encoding="utf-8-sig")
    stats["CME_Mmaineconomicdata"] = {
        "rows": len(df_cme),
        "cols": list(df_cme.columns),
        "span": f"{df_cme['Month'].min()} ~ {df_cme['Month'].max()}",
    }

    # 5. ff3.zip
    with zipfile.ZipFile(CSMAR_SRC / "ff3.zip", "r") as zf:
        for member in sorted(zf.namelist()):
            if not member.endswith(".csv"):
                continue
            short = Path(member).stem
            df_f = pd.read_csv(io.BytesIO(zf.read(member)))
            df_f.to_csv(DATA_CLEAN / f"{short}.csv", index=False, encoding="utf-8-sig")
            df_f.to_parquet(DATA_CLEAN / f"{short}.parquet", index=False)
            stats[short] = {
                "rows": len(df_f),
                "cols": list(df_f.columns),
                "span": f"{df_f['date'].min()} ~ {df_f['date'].max()}",
            }

    return stats


def step3_monthly_and_cnmont() -> dict[str, dict]:
    print("[3/6] Cleaning TRD_Mnth and building Tier B market return table TRD_Cnmont...", flush=True)
    stats: dict[str, dict] = {}
    z_mn = _find_zip("月个股回报率文件")
    with zipfile.ZipFile(z_mn, "r") as zf:
        x_name = next(n for n in zf.namelist() if n.endswith("TRD_Mnth.xlsx"))
        df_m = _read_csmar_xlsx_df(zf.read(x_name))

    df_m["Stkcd"] = df_m["Stkcd"].astype(str).str.strip().str.zfill(6)
    df_m["Trdmnt"] = df_m["Trdmnt"].astype(str).str.strip().str[:7]
    for sc in ("Opndt", "Clsdt", "Capchgdt"):
        if sc in df_m.columns:
            df_m[sc] = df_m[sc].fillna("").astype(str).str.strip()
    df_m["Markettype"] = pd.to_numeric(df_m["Markettype"], errors="coerce").astype("Int64")
    num_cols = [
        "Mopnprc", "Mclsprc", "Mnshrtrd", "Mnvaltrd", "Msmvosd", "Msmvttl",
        "Ndaytrd", "Mretwd", "Mretnd", "Ahshrtrd_M", "Ahvaltrd_M",
    ]
    for c in num_cols:
        if c in df_m.columns:
            df_m[c] = pd.to_numeric(df_m[c].replace("", None), errors="coerce").astype("float64")
    df_m = (
        df_m.dropna(subset=["Stkcd", "Trdmnt"])
        .sort_values(["Stkcd", "Trdmnt"])
        .drop_duplicates(["Stkcd", "Trdmnt"], keep="last")
        .reset_index(drop=True)
    )
    df_m.to_parquet(DATA_CLEAN / "TRD_Mnth.parquet", index=False)
    stats["TRD_Mnth"] = {
        "rows": len(df_m),
        "cols": list(df_m.columns),
        "span": f"{df_m['Trdmnt'].min()} ~ {df_m['Trdmnt'].max()}",
    }

    # Build Tier B TRD_Cnmont (CSMAR monthly market return table by single & composite Markettype)
    work = df_m[["Stkcd", "Trdmnt", "Markettype", "Mretwd", "Mretnd", "Msmvosd", "Msmvttl"]].copy()
    work["p"] = pd.PeriodIndex(work["Trdmnt"], freq="M")
    lag = work[["Stkcd", "p", "Msmvosd", "Msmvttl"]].rename(
        columns={"Msmvosd": "lag_os", "Msmvttl": "lag_tl"}
    )
    lag["p"] = lag["p"] + 1
    work = work.merge(lag, on=["Stkcd", "p"], how="left")

    market_groups: dict[int, set[int]] = {
        1: {1},
        2: {2},
        4: {4},
        8: {8},
        16: {16},
        32: {32},
        64: {64},
        5: {1, 4},                     # 沪深主板A股
        7: {1, 2, 4},
        15: {1, 2, 4, 8},
        21: {1, 4, 16},                # 沪深A股含创业板
        23: {1, 2, 4, 16},
        31: {1, 2, 4, 8, 16},
        37: {1, 4, 32},                # 沪深A股含科创板
        53: {1, 4, 16, 32},            # 沪深A股含创业板、科创板
        63: {1, 2, 4, 8, 16, 32},
        117: {1, 4, 16, 32, 64},       # 沪深京全部A股
        127: {1, 2, 4, 8, 16, 32, 64}, # 沪深京全部AB股
    }

    def _agg_market(sub: pd.DataFrame, mtype: int) -> pd.DataFrame:
        if sub.empty:
            return pd.DataFrame()
        rows_out = []
        for trdmnt, g in sub.groupby("Trdmnt", sort=True):
            v_wd = g["Mretwd"].notna()
            v_nd = g["Mretnd"].notna()
            if not v_wd.any() and not v_nd.any():
                continue

            def _wavg(ret_col: str, w_col: str) -> float:
                m_ok = g[ret_col].notna() & g[w_col].notna() & (g[w_col] > 0)
                if not m_ok.any():
                    return np.nan
                return float(np.average(g.loc[m_ok, ret_col], weights=g.loc[m_ok, w_col]))

            rows_out.append({
                "Markettype": mtype,
                "Trdmnt": trdmnt,
                "Cmretwdos": _wavg("Mretwd", "lag_os"),
                "Cmretwdeq": float(g.loc[v_wd, "Mretwd"].mean()) if v_wd.any() else np.nan,
                "Cmretwdtl": _wavg("Mretwd", "lag_tl"),
                "Cmretndos": _wavg("Mretnd", "lag_os"),
                "Cmretndeq": float(g.loc[v_nd, "Mretnd"].mean()) if v_nd.any() else np.nan,
                "Cmretndtl": _wavg("Mretnd", "lag_tl"),
                "Cmretwdos_cur": _wavg("Mretwd", "Msmvosd"),
                "Cmnst": int(v_wd.sum()),
            })
        return pd.DataFrame(rows_out)

    cn_parts = []
    for mcode, mset in sorted(market_groups.items()):
        sub = work[work["Markettype"].isin(mset)]
        part = _agg_market(sub, mcode)
        if not part.empty:
            cn_parts.append(part)

    df_cn = pd.concat(cn_parts, ignore_index=True).sort_values(["Markettype", "Trdmnt"]).reset_index(drop=True)
    df_cn.to_parquet(DATA_CLEAN / "TRD_Cnmont.parquet", index=False)
    df_cn.to_csv(DATA_CLEAN / "TRD_Cnmont.csv", index=False, encoding="utf-8-sig")
    stats["TRD_Cnmont"] = {
        "rows": len(df_cn),
        "cols": list(df_cn.columns),
        "span": f"{df_cn['Trdmnt'].min()} ~ {df_cn['Trdmnt'].max()}",
    }
    return stats


def step4_financial_statements() -> dict[str, dict]:
    print("[4/6] Cleaning FS_Comins (income statement) and FS_Combas (balance sheet)...", flush=True)
    stats: dict[str, dict] = {}
    str_meta_cols = {"Stkcd", "ShortName", "Accper", "Typrep", "IfCorrect", "DeclareDate"}

    # 1. FS_Comins from CSV zip
    z_is = _find_zip("利润表")
    tmp_is = DATA_CLEAN / "_tmp_is"
    shutil.rmtree(tmp_is, ignore_errors=True)
    tmp_is.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(z_is, "r") as zf:
        csv_name = next(n for n in zf.namelist() if n.endswith("FS_Comins.csv"))
        zf.extract(csv_name, tmp_is)
    is_csv_path = tmp_is / csv_name

    writer_is = None
    is_rows = 0
    is_min, is_max = "9999-99-99", "0000-00-00"
    is_cols: list[str] = []
    out_is = DATA_CLEAN / "FS_Comins.parquet"
    out_is.unlink(missing_ok=True)
    for chunk in pd.read_csv(is_csv_path, dtype=str, chunksize=60000, encoding="utf-8-sig"):
        if not is_cols:
            is_cols = [str(c).strip() for c in chunk.columns]
        chunk.columns = is_cols
        chunk["Stkcd"] = chunk["Stkcd"].fillna("").astype(str).str.strip().str.zfill(6)
        chunk["Accper"] = chunk["Accper"].fillna("").astype(str).str.strip().str[:10]
        for sc in str_meta_cols:
            if sc in chunk.columns and sc not in ("Stkcd", "Accper"):
                chunk[sc] = chunk[sc].fillna("").astype(str).str.strip()
        for c in is_cols:
            if c not in str_meta_cols:
                chunk[c] = pd.to_numeric(chunk[c], errors="coerce").astype("float64")
        valid_acc = chunk["Accper"][chunk["Accper"] != ""]
        if not valid_acc.empty:
            is_min = min(is_min, str(valid_acc.min()))
            is_max = max(is_max, str(valid_acc.max()))
        tbl = pa.Table.from_pandas(chunk, preserve_index=False)
        if writer_is is None:
            writer_is = pq.ParquetWriter(out_is, tbl.schema, compression="zstd")
        writer_is.write_table(tbl)
        is_rows += len(chunk)
    if writer_is is not None:
        writer_is.close()
    shutil.rmtree(tmp_is, ignore_errors=True)
    stats["FS_Comins"] = {"rows": is_rows, "cols": is_cols, "span": f"{is_min} ~ {is_max}"}
    print(f"  FS_Comins.parquet: {is_rows:,} rows, {len(is_cols)} cols", flush=True)

    # 2. FS_Combas from split 7z inside zip
    z_bs = _find_zip("资产负债表")
    tmp_bs = DATA_CLEAN / "_tmp_bs"
    shutil.rmtree(tmp_bs, ignore_errors=True)
    tmp_bs.mkdir(parents=True, exist_ok=True)
    comb_7z = tmp_bs / "FS_Combas.7z"
    with zipfile.ZipFile(z_bs, "r") as zf, open(comb_7z, "wb") as out_f:
        parts = sorted(n for n in zf.namelist() if ".7z." in n)
        for part in parts:
            with zf.open(part) as src_f:
                shutil.copyfileobj(src_f, out_f, 8 * 1024 * 1024)
    subprocess.run(
        [r"C:\WINDOWS\system32\tar.exe", "-xf", str(comb_7z), "-C", str(tmp_bs)],
        check=True,
    )
    comb_7z.unlink(missing_ok=True)
    bs_xlsx = next(tmp_bs.rglob("FS_Combas.xlsx"))

    it = _calamine_rows(bs_xlsx)
    bs_cols = [str(c).strip() for c in next(it)]
    next(it, None)  # skip Chinese desc
    next(it, None)  # skip Chinese unit

    out_bs = DATA_CLEAN / "FS_Combas.parquet"
    out_bs.unlink(missing_ok=True)
    writer_bs = None
    bs_rows = 0
    bs_min, bs_max = "9999-99-99", "0000-00-00"
    buf: list[list] = []

    def _flush_bs(rows_batch: list[list]) -> None:
        nonlocal writer_bs, bs_rows, bs_min, bs_max
        chunk = pd.DataFrame(rows_batch, columns=bs_cols)
        chunk["Stkcd"] = chunk["Stkcd"].fillna("").astype(str).str.strip().str.zfill(6)
        chunk["Accper"] = chunk["Accper"].fillna("").astype(str).str.strip().str[:10]
        for sc in str_meta_cols:
            if sc in chunk.columns and sc not in ("Stkcd", "Accper"):
                chunk[sc] = chunk[sc].fillna("").astype(str).str.strip()
        for c in bs_cols:
            if c not in str_meta_cols:
                chunk[c] = pd.to_numeric(chunk[c].replace("", None), errors="coerce").astype("float64")
        valid_acc = chunk["Accper"][chunk["Accper"] != ""]
        if not valid_acc.empty:
            bs_min = min(bs_min, str(valid_acc.min()))
            bs_max = max(bs_max, str(valid_acc.max()))
        tbl = pa.Table.from_pandas(chunk, preserve_index=False)
        if writer_bs is None:
            writer_bs = pq.ParquetWriter(out_bs, tbl.schema, compression="zstd")
        writer_bs.write_table(tbl)
        bs_rows += len(chunk)

    for r in it:
        buf.append(r)
        if len(buf) >= 50000:
            _flush_bs(buf)
            buf.clear()
    if buf:
        _flush_bs(buf)
        buf.clear()
    if writer_bs is not None:
        writer_bs.close()
    shutil.rmtree(tmp_bs, ignore_errors=True)
    stats["FS_Combas"] = {"rows": bs_rows, "cols": bs_cols, "span": f"{bs_min} ~ {bs_max}"}
    print(f"  FS_Combas.parquet: {bs_rows:,} rows, {len(bs_cols)} cols", flush=True)
    return stats


def _standardize_dalyr_df(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).strip() for c in df.columns]
    for col in DALYR_COLS:
        if col not in df.columns:
            df[col] = np.nan
    df = df[DALYR_COLS].copy()
    df["Stkcd"] = df["Stkcd"].fillna("").astype(str).str.strip().str.zfill(6)
    df["Trddt"] = df["Trddt"].fillna("").astype(str).str.strip().str[:10]
    df["Capchgdt"] = df["Capchgdt"].fillna("").astype(str).str.strip().str[:10]
    df = df[(df["Stkcd"] != "") & (df["Trddt"].str.len() == 10)]
    for ic in DALYR_INT_COLS:
        df[ic] = pd.to_numeric(df[ic].replace("", None), errors="coerce").astype("Int64")
    for c in DALYR_COLS:
        if c not in DALYR_STR_COLS and c not in DALYR_INT_COLS:
            df[c] = pd.to_numeric(df[c].replace("", None), errors="coerce").astype("float64")
    return df


def step5_daily_and_st() -> dict[str, dict]:
    print("[5/6] Merging 5 daily return archives into TRD_Dalyr.parquet & TRD_ST_Monthly.parquet...", flush=True)
    tmp_d = DATA_CLEAN / "_tmp_dalyr"
    shutil.rmtree(tmp_d, ignore_errors=True)
    tmp_d.mkdir(parents=True, exist_ok=True)

    part_idx = 0
    years_seen: set[str] = set()

    def _partition_by_year(df: pd.DataFrame) -> None:
        nonlocal part_idx
        df = _standardize_dalyr_df(df)
        if df.empty:
            return
        years = df["Trddt"].str[:4]
        for yr, g in df.groupby(years):
            if not yr.isdigit():
                continue
            ydir = tmp_d / yr
            ydir.mkdir(parents=True, exist_ok=True)
            part_idx += 1
            years_seen.add(yr)
            g.to_parquet(ydir / f"p_{part_idx:04d}.parquet", index=False)

    daily_zips = sorted(CSMAR_SRC.glob("日个股回报率文件*.zip"))
    for zpath in daily_zips:
        print(f"  scanning {zpath.name} ...", flush=True)
        with zipfile.ZipFile(zpath, "r") as zf:
            for member in sorted(zf.namelist()):
                if member.endswith(".csv"):
                    with zf.open(member) as f_in:
                        for chunk in pd.read_csv(f_in, dtype=str, chunksize=300000, encoding="utf-8-sig"):
                            _partition_by_year(chunk)
                elif member.endswith(".xlsx"):
                    df_x = _read_csmar_xlsx_df(zf.read(member))
                    _partition_by_year(df_x)
                    del df_x

    out_dalyr = DATA_CLEAN / "TRD_Dalyr.parquet"
    out_dalyr.unlink(missing_ok=True)
    writer = None
    total_rows = 0
    d_min, d_max = "9999-99-99", "0000-00-00"
    st_parts: list[pd.DataFrame] = []

    for yr in sorted(years_seen):
        ydir = tmp_d / yr
        shards = [pd.read_parquet(p) for p in sorted(ydir.glob("*.parquet"))]
        ydf = pd.concat(shards, ignore_index=True)
        del shards
        ydf = (
            ydf.sort_values(["Stkcd", "Trddt"])
            .drop_duplicates(["Stkcd", "Trddt"], keep="last")
            .reset_index(drop=True)
        )
        d_min = min(d_min, str(ydf["Trddt"].min()))
        d_max = max(d_max, str(ydf["Trddt"].max()))
        tbl = pa.Table.from_pandas(ydf, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out_dalyr, tbl.schema, compression="zstd")
        writer.write_table(tbl)
        total_rows += len(ydf)

        # Monthly ST status at month-end trading day
        st_sub = ydf[["Stkcd", "Trddt", "Trdsta", "Markettype"]].copy()
        st_sub["Trdmnt"] = st_sub["Trddt"].str[:7]
        st_agg = (
            st_sub.groupby(["Stkcd", "Trdmnt"], as_index=False)
            .agg(
                last_trddt=("Trddt", "last"),
                Trdsta=("Trdsta", "last"),
                Markettype=("Markettype", "last"),
            )
        )
        st_parts.append(st_agg)
        print(f"    year {yr}: {len(ydf):,} deduplicated daily rows", flush=True)
        del ydf, tbl

    if writer is not None:
        writer.close()
    shutil.rmtree(tmp_d, ignore_errors=True)

    df_st = (
        pd.concat(st_parts, ignore_index=True)
        .sort_values(["Stkcd", "Trdmnt", "last_trddt"])
        .drop_duplicates(["Stkcd", "Trdmnt"], keep="last")
        .reset_index(drop=True)
    )
    df_st["is_st"] = df_st["Trdsta"].isin(ST_TRDSTA_CODES)
    df_st["is_normal"] = df_st["Trdsta"] == 1
    df_st.to_parquet(DATA_CLEAN / "TRD_ST_Monthly.parquet", index=False)

    return {
        "TRD_Dalyr": {"rows": total_rows, "cols": DALYR_COLS, "span": f"{d_min} ~ {d_max}"},
        "TRD_ST_Monthly": {
            "rows": len(df_st),
            "cols": list(df_st.columns),
            "span": f"{df_st['Trdmnt'].min()} ~ {df_st['Trdmnt'].max()}",
        },
    }


def step6_panels_and_schema(stats: dict[str, dict]) -> None:
    print("[6/6] Extracting panel / panel61 and writing README_schema.txt...", flush=True)
    for zname, folder_name in (("panel.zip", "panel"), ("panel61.zip", "panel61")):
        dst_dir = DATA_CLEAN / folder_name
        shutil.rmtree(dst_dir, ignore_errors=True)
        with zipfile.ZipFile(CSMAR_SRC / zname, "r") as zf:
            zf.extractall(DATA_CLEAN)
        pqs = sorted(dst_dir.glob("*.parquet"))
        sample_df = pq.read_table(pqs[0])
        total_p_rows = sum(pq.read_metadata(p).num_rows for p in pqs)
        stats[f"{folder_name}/"] = {
            "rows": total_p_rows,
            "cols": sample_df.column_names,
            "span": f"{pqs[0].stem} ~ {pqs[-1].stem} ({len(pqs)} parquet shards)",
        }

    def _fmt(name: str, unit_note: str, core_cols_note: str) -> str:
        st = stats[name]
        return (
            f"- {name}" + ("" if name.endswith("/") else ".parquet") + "\n"
            f"  行数: {st['rows']:,} | 时间范围: {st['span']}\n"
            f"  核心列 ({len(st['cols'])} 列): {core_cols_note}\n"
            f"  单位与口径: {unit_note}\n"
        )

    readme_lines = [
        "CSMAR 本地清洗数据库 Schema 与单位口径说明 (phase4_eval/data_clean)",
        "=" * 72,
        "",
        "【最重要单位与防错红线（写代码前必读）】",
        "1. 收益率单位（全部为小数 decimal，非百分比）：",
        "   - TRD_Dalyr.Dretwd / Dretnd、TRD_Mnth.Mretwd / Mretnd、TRD_Cnmont.Cmretwdos / Cmretwdeq / Cmretwdtl、",
        "     ff3_factors (rmrf, smb, hml, rf)、capm_market (market_return, rf) 全部已是小数（如 0.05 表示 5%），严禁再除以 100。",
        "2. 无风险利率单位（TRD_Nrrate 为百分比 %，ff3.rf 为小数）：",
        "   - TRD_Nrrate 表中的 Nrrdata(年化%)、Nrrdaydt(日度化%)、Nrrwkdt(周度化%)、Nrrmtdt(月度化%) 单位全部为百分比（%）！",
        "     例如 Nrrmtdt = 0.1241 代表 0.1241% = 0.001241。与小数收益率相减前，必须执行 Nrrmtdt / 100（或 Nrrdaydt / 100）！",
        "   - 注意：ff3_factors.csv / capm_market.csv 中的 rf 列已经除以过 100，本身就是月度小数（如 0.001635），直接相减，切勿二次除以 100！",
        "3. 市值 vs 成交额单位（市值单位是千元，成交额单位是元）：",
        "   - TRD_Mnth 的 Msmvosd(月流通市值)、Msmvttl(月总市值) 单位是【千元 (thousand CNY)】，换算为元必须 × 1000！",
        "   - TRD_Dalyr 的 Dsmvosd(日流通市值)、Dsmvtll(日总市值，注意拼写是双 l 不是双 t！) 单位也是【千元 (thousand CNY)】，换算为元必须 × 1000！",
        "   - 成交金额 Mnvaltrd(月成交额)、Dnvaltrd(日成交额) 单位是【元 (CNY)】；成交量 Mnshrtrd、Dnshrtrd 单位是【股】；收盘价 Mclsprc、Clsprc 单位是【元/股】。",
        "   - 流通股数计算：流通股数(股) = 流通市值(千元) * 1000 / 收盘价(元/股)；账面市值比 BM = 归母股东权益(元) / (总市值(千元) * 1000)。",
        "4. 市场类型编码 Markettype 与交易状态 Trdsta：",
        "   - 单市场编码：1=上证主板A股(不含科创板)，2=上证B股，4=深证主板A股(不含创业板)，8=深证B股，16=创业板，32=科创板，64=北证A股。",
        "   - 常用股票池：沪深主板A股=[1,4]；沪深A股含创业板=[1,4,16]；沪深A股(含创/科)=[1,4,16,32]；沪深京全部A股=[1,4,16,32,64]。",
        "   - TRD_Cnmont 综合市场编码：5=(1+4 沪深主板A)，21=(1+4+16 沪深A含创业板)，53=(1+4+16+32 沪深A含创科)，117=(1+4+16+32+64 沪深京全部A股)。",
        "   - Trdsta 交易状态：1=正常交易；ST/*ST/PT 集合为 {2,3,5,6,8,9,11,12,14,15,16}（其中 2=ST, 3=*ST, 16=PT）。",
        "5. 财务报表合并口径与防前视偏差：",
        "   - FS_Combas 与 FS_Comins 单位均为【元 (CNY)】，含 Typrep='A'(合并报表) 与 'B'(母公司报表)；实证默认筛选 Typrep == 'A'。",
        "   - FS_Comins(利润表)各科目为年初至今累计值(YTD)，计算单季或 TTM 时需对同年度中期报表做差分。",
        "   - 与行情对齐时必须用 IAR_Rept 的实际公告日 Annodt <= t月末（或法定披露截止日：一季报4月末、中报8月末、三季报10月末、年报次年4月末），严禁直接按 Accper 当月对齐。",
        "",
        "【数据表清单】",
        _fmt(
            "TRD_Dalyr",
            "价格=元/股；Dnshrtrd=股；Dnvaltrd=元；Dsmvosd/Dsmvtll=千元(×1000为元)；Dretwd/Dretnd=小数。",
            "Stkcd(6位代码), Trddt(YYYY-MM-DD), Opnprc, Hiprc, Loprc, Clsprc, Dnshrtrd, Dnvaltrd, Dsmvosd(流通市值千元), Dsmvtll(总市值千元,双l), Dretwd(含红利再投资日收益), Dretnd, Adjprcwd, Adjprcnd, Markettype, Trdsta, PreClosePrice, ChangeRatio, LimitDown, LimitUp, LimitStatus",
        ),
        _fmt(
            "TRD_Mnth",
            "价格=元/股；Mnshrtrd=股；Mnvaltrd=元；Msmvosd/Msmvttl=千元(×1000为元)；Mretwd/Mretnd=小数。",
            "Stkcd(6位代码), Trdmnt(YYYY-MM), Opndt, Mopnprc, Clsdt, Mclsprc, Mnshrtrd, Mnvaltrd, Msmvosd(月流通市值千元), Msmvttl(月总市值千元,双t), Ndaytrd(月交易天数), Mretwd(含红利月收益), Mretnd, Markettype",
        ),
        _fmt(
            "TRD_Cnmont",
            "同时提供 .parquet 与 .csv；全部回报率列均为小数(decimal)。Cmretwdos 按上月末(t-1日历月)流通市值加权，Cmretwdtl 按上月末总市值加权，Cmretwdeq 为等权。",
            "Markettype(含单市场1/4/16/32/64及合成市场5/21/37/53/117/127), Trdmnt(YYYY-MM), Cmretwdos, Cmretwdeq, Cmretwdtl, Cmretndos, Cmretndeq, Cmretndtl, Cmretwdos_cur(当月流通市值加权对照), Cmnst(成分股数)",
        ),
        _fmt(
            "TRD_ST_Monthly",
            "由 TRD_Dalyr 按每只股票每月最后一个交易日聚合生成的月度交易状态/ST标记衍生表。",
            "Stkcd, Trdmnt(YYYY-MM), last_trddt, Trdsta, Markettype, is_st(bool), is_normal(bool, Trdsta==1)",
        ),
        _fmt(
            "TRD_Co",
            "同时提供 .parquet 与 .csv；Nnindcd 首字母 'J' 为金融业（如 J66/J67/J68/J69）。",
            "Stkcd(6位代码), Stknme(最新简称), Listdt(上市日期 YYYY-MM-DD), Nnindcd(证监会2012行业代码)",
        ),
        _fmt(
            "TRD_Nrrate",
            "同时提供 .parquet 与 .csv；Nrrdata/Nrrdaydt/Nrrwkdt/Nrrmtdt 全部为【百分比(%)】，使用时必须除以 100！Nrr1='NRI01' 为一年期定存基准。",
            "Nrr1, Clsdt(YYYY-MM-DD), Nrrdata(年化%), Nrrdaydt(日度化%), Nrrwkdt(周度化%), Nrrmtdt(月度化%)",
        ),
        _fmt(
            "IAR_Rept",
            "同时提供 .parquet 与 .csv；Reptyp: 1=一季报, 2=中报, 3=三季报, 4=年报。",
            "Stkcd, Stknme, Reptyp, Accper(会计期 YYYY-MM-DD), Annodt(实际公告披露日 YYYY-MM-DD)",
        ),
        _fmt(
            "FS_Combas",
            "金额单位全部为【元(CNY)】；实证默认取 Typrep=='A'(合并报表) 且标准季末 Accper(03-31/06-30/09-30/12-31)。",
            "Stkcd, ShortName, Accper, Typrep, A001000000(资产总计), A001100000(流动资产合计), A001101000(货币资金), A001111000(应收账款净额), A001123000(存货净额), A001212000(固定资产净额), A001218000(无形资产), A002000000(负债合计), A002100000(流动负债合计), A003100000(归属于母公司所有者权益合计), A003000000(所有者权益合计) 等全部资产负债表科目",
        ),
        _fmt(
            "FS_Comins",
            "金额单位全部为【元(CNY)】，年初至今累计口径；实证默认取 Typrep=='A'(合并报表)。",
            "Stkcd, ShortName, Accper, Typrep, B001100000(营业总收入), B001101000(营业收入), B001200000(营业总成本), B001201000(营业成本), B001209000(销售费用), B001210000(管理费用), B001216000(研发费用), B001211000(财务费用), B001300000(营业利润), B001000000(利润总额), B002000000(净利润), B002000101(归属于母公司所有者的净利润) 等全部利润表科目",
        ),
        _fmt(
            "ff3_factors",
            "同时提供 .csv 与 .parquet；rmrf, smb, hml, rf 全部已是月度【小数(decimal)】，严禁再除以 100！date 为月末日期 YYYY-MM-DD（可用 str[:7] 转 YYYY-MM）。",
            "date, rmrf, smb, hml, rf",
        ),
        _fmt(
            "capm_market",
            "同时提供 .csv 与 .parquet；market_return 与 rf 全部已是月度【小数(decimal)】。",
            "date, market_return, rf, n_mkt",
        ),
        _fmt(
            "ff3_six_portfolios",
            "同时提供 .csv 与 .parquet；2x3 规模-账面市值比六组合月度小数收益率与成分股数。",
            "date, ret_SL, ret_SM, ret_SH, ret_BL, ret_BM, ret_BH, n_SL, n_SM, n_SH, n_BL, n_BM, n_BH",
        ),
        _fmt(
            "CME_Mmaineconomicdata",
            "同时提供 .parquet 与 .csv；宏观经济指标月度环比增速，单位为百分比(%)。",
            "Month(YYYY-MM), Status2, Valueaddmom(工业增加值环比%), Fixassetinvestmom(固定资产投资环比%), Retailsalegrmom(社零环比%)",
        ),
        _fmt(
            "panel/",
            "预置横截面标准化特征月度面板子目录（45列，特征已按月截面 1%/99% 缩尾并 z-score 标准化，y 为下月超额收益，y_raw 为下月原始收益，小数）。",
            "Stkcd, date(YYYY-MM), y, y_raw, ret, mv_float(元), Markettype, size..ep_dummy_negbe",
        ),
        _fmt(
            "panel61/",
            "预置扩展61特征横截面标准化月度面板子目录（68列，含盈利/成长/应计/现金流特征，截面 z-score 后）。",
            "Stkcd, date(YYYY-MM), y, y_raw, ret, mv_float(元), Markettype, size..nincr",
        ),
    ]

    readme_path = DATA_CLEAN / "README_schema.txt"
    readme_path.write_text("\n".join(readme_lines), encoding="utf-8")
    print(f"  wrote {readme_path} ({readme_path.stat().st_size} bytes)", flush=True)


def main() -> None:
    t0 = time.time()
    step1_extract_benchmark()
    all_stats: dict[str, dict] = {}
    all_stats.update(step2_small_tables())
    all_stats.update(step3_monthly_and_cnmont())
    all_stats.update(step4_financial_statements())
    all_stats.update(step5_daily_and_st())
    step6_panels_and_schema(all_stats)
    print(f"ALL DATA PREPARED SUCCESSFULLY in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
