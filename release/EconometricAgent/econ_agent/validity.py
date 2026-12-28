"""Single source of truth for case deliverable validity across server, orchestrator, and packaging."""
from __future__ import annotations

from typing import Any

import pandas as pd

from . import schemas
from .case import Case


def inspect_case_validity(case: Case) -> dict[str, Any]:
    """Check whether current case artifacts match `case_config.json` & `data_request.csv` and pass gates."""
    reasons: list[str] = []
    if not case.config_path.exists():
        return {
            "deliverable_valid": False,
            "data_valid": False,
            "review_blocking": False,
            "status": "missing",
            "status_label": "未初始化",
            "reasons": ["missing_case_config"],
            "adopted_row": None,
            "batch_id": "",
            "composite_snapshot_id": "",
        }

    cfg = case.load_config()
    case_id = str(cfg.get("case_id") or case.root.name)
    T = str(cfg.get("event_date") or "")
    basis = str(cfg.get("price_basis") or "price_return")

    st = case.read_json(case.data_status_path) if case.data_status_path.exists() else {}
    status_code = str(st.get("status") or "missing")
    status_label = str(st.get("status_label") or "未检查")
    st_snap = str(st.get("composite_snapshot_id") or "")

    if not st:
        reasons.append("missing_data_status")
    else:
        if status_code == schemas.STATUS_PAUSE:
            reasons.extend(str(r) for r in (st.get("reasons") or ["data_status_pause"]))
        if str(st.get("event_date") or "") != T:
            reasons.append(f"stale_data_status_date: {st.get('event_date')} != {T}")

    summary = case.read_json(case.integration_summary_path) if case.integration_summary_path.exists() else {}
    sum_snap = str(summary.get("composite_snapshot_id") or "")
    if not summary:
        reasons.append("missing_integration_summary")
    else:
        if str(summary.get("event_date") or "") != T:
            reasons.append(f"stale_integration_date: {summary.get('event_date')} != {T}")
        if str(summary.get("price_basis") or basis) != basis:
            reasons.append(f"stale_integration_basis: {summary.get('price_basis')} != {basis}")
        if st_snap and sum_snap and st_snap != sum_snap:
            reasons.append(f"snapshot_mismatch: status={st_snap} != summary={sum_snap}")

    # Verify required instruments in data_request.csv match manifest latest ok rows
    if case.request_path.exists():
        req_df = schemas.read_request(case.request_path)
        manifest = schemas.read_manifest(case.manifest_path)
        for _, rr in req_df.iterrows():
            if not bool(rr["required"]):
                continue
            var = str(rr["variable"])
            inst = str(rr["instrument"]).strip()
            mrow = schemas.latest_ok_manifest_row(manifest, var, instrument=inst)
            if mrow is None:
                reasons.append(f"missing_required_instrument:{var}:{inst}")

    data_valid = len(reasons) == 0

    adopted_row: dict[str, Any] | None = None
    batch_id = ""
    if case.ledger_path.exists():
        ldg = schemas.read_ledger(case.ledger_path)
        if not ldg.empty:
            mask = (
                ldg["adopted"]
                & (ldg["status"] == "ok")
                & (ldg["case_id"].astype(str) == case_id)
                & (ldg["event_date"].astype(str) == T)
            )
            if sum_snap:
                mask = mask & (ldg["snapshot_id"].astype(str) == sum_snap)
            if "price_basis" in ldg.columns:
                pb = ldg["price_basis"].astype(str)
                mask = mask & ((pb == basis) | (pb == ""))
            sub = ldg[mask]
            if not sub.empty:
                last = sub.iloc[-1]
                adopted_row = {k: (None if pd.isna(v) else v) for k, v in last.to_dict().items()}
                bid = str(last.get("batch_id", "")).strip()
                batch_id = bid if bid else str(last["run_id"])
            else:
                reasons.append(f"no_matching_adopted_run: case={case_id}, event_date={T}, basis={basis}")
    else:
        reasons.append("missing_specification_ledger")

    # Check auto_review blocking state for current batch
    review_blocking = False
    if case.auto_review_path.exists():
        ar = case.read_json(case.auto_review_path)
        ar_date = str(ar.get("event_date") or "")
        ar_bid = str(ar.get("batch_id") or "")
        # Only apply review blocking if it matches current event/batch (or legacy review without tags)
        date_ok = (not ar_date) or (ar_date == T)
        bid_ok = (not ar_bid) or (not batch_id) or (ar_bid == batch_id)
        if date_ok and bid_ok and int(ar.get("total_blocking") or 0) > 0:
            review_blocking = True
            reasons.append(f"review_blocking: {ar['total_blocking']} blocking finding(s)")

    return {
        "deliverable_valid": (len(reasons) == 0) and (adopted_row is not None) and (not review_blocking),
        "data_valid": data_valid,
        "review_blocking": review_blocking,
        "status": status_code,
        "status_label": status_label,
        "reasons": reasons,
        "adopted_row": adopted_row,
        "batch_id": batch_id,
        "composite_snapshot_id": sum_snap or st_snap,
    }
