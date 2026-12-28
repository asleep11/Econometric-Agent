"""Case directory layout, config defaults, and progress/checkpoint helpers."""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_CONFIG: dict = {
    "case_id": None,
    "event_date": None,
    "main_window": 120,
    "sensitivity_windows": [60, 250],
    "se_type": "hac",
    "hac_maxlags": None,
    "alpha_level": 0.05,
    "price_basis": "price_return",
    "timezone": "Asia/Shanghai",
    "open_time": "09:30",
    "close_time": "15:00",
    "min_coverage_ratio": 0.5,
    "numeric_tolerance": 1e-9,
    "max_history_extensions": 3,
    "history_extension_days": 60,
    "stock_name": "个股",
    "market_name": "市场指数",
    "industry_name": "行业指数",
    "display_name": None,
}

STAGE_ORDER = ["fetch", "integrate", "validate", "estimate", "robustness", "plot", "report"]


class Case:
    """Paths and config for one research case (`cases/<case_id>/`)."""

    def __init__(self, root):
        self.root = Path(root).resolve()

    # ---- paths ----
    @property
    def config_path(self) -> Path: return self.root / "case_config.json"
    @property
    def request_path(self) -> Path: return self.root / "data_request.csv"
    @property
    def manifest_path(self) -> Path: return self.root / "data_manifest.csv"
    @property
    def sample_path(self) -> Path: return self.root / "analysis_sample.parquet"
    @property
    def exclusions_path(self) -> Path: return self.root / "exclusions.csv"
    @property
    def data_checks_path(self) -> Path: return self.root / "data_checks.md"
    @property
    def data_status_path(self) -> Path: return self.root / "data_status.json"
    @property
    def integration_summary_path(self) -> Path: return self.root / "integration_summary.json"
    @property
    def snapshot_set_path(self) -> Path: return self.root / "snapshot_set.json"
    @property
    def ledger_path(self) -> Path: return self.root / "specification_ledger.csv"
    @property
    def sensitivity_path(self) -> Path: return self.root / "sensitivity.md"
    @property
    def events_input_path(self) -> Path: return self.root / "inputs" / "events.csv"
    @property
    def events_aligned_path(self) -> Path: return self.root / "events_aligned.csv"
    @property
    def runs_dir(self) -> Path: return self.root / "runs"
    @property
    def figures_dir(self) -> Path: return self.root / "figures"
    @property
    def report_path(self) -> Path: return self.root / "report.md"
    @property
    def readme_path(self) -> Path: return self.root / "README.md"
    @property
    def review_report_path(self) -> Path: return self.root / "review_report.md"
    @property
    def auto_review_path(self) -> Path: return self.root / "auto_review.json"
    @property
    def news_manifest_path(self) -> Path: return self.root / "news_manifest.json"
    @property
    def extended_dir(self) -> Path: return self.root / "extended"
    @property
    def research_spec_path(self) -> Path: return self.root / "research_spec.md"
    @property
    def identification_path(self) -> Path: return self.root / "identification.md"
    @property
    def checkpoint_path(self) -> Path: return self.root / "checkpoint.md"
    @property
    def progress_path(self) -> Path: return self.root / "progress.json"

    @property
    def snapshots_dir(self) -> Path:
        cfg = self.load_config()
        if cfg.get("snapshots_dir"):
            p = Path(cfg["snapshots_dir"])
            return p if p.is_absolute() else (self.root / p).resolve()
        if self.root.parent.name == "cases":
            return self.root.parent.parent / "snapshots"
        return self.root / "snapshots"

    # ---- config ----
    def load_config(self) -> dict:
        cfg = dict(DEFAULT_CONFIG)
        if self.config_path.exists():
            cfg.update(json.loads(self.config_path.read_text(encoding="utf-8")))
        if not cfg.get("case_id"):
            cfg["case_id"] = self.root.name
        if not cfg.get("display_name"):
            cfg["display_name"] = cfg["case_id"]
        return cfg

    def save_config(self, cfg: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- artifacts ----
    def write_json(self, path: Path, obj) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def read_json(self, path: Path):
        return json.loads(Path(path).read_text(encoding="utf-8"))

    # ---- progress / checkpoint ----
    def mark_stage(self, stage: str, next_command: str = "", pending: list[str] | None = None) -> None:
        done: list[str] = []
        if self.progress_path.exists():
            try:
                done = json.loads(self.progress_path.read_text(encoding="utf-8")).get("completed", [])
            except Exception:
                done = []
        if stage not in done:
            done.append(stage)
        self.write_json(self.progress_path, {
            "completed": done, "updated_at": _utc_now(), "next_command": next_command,
            "pending_assumptions": pending or [],
        })
        self.write_checkpoint(done, pending or [], next_command)

    def write_checkpoint(self, completed: list[str], pending: list[str], next_command: str) -> None:
        cfg = self.load_config()
        lines = [
            f"# Checkpoint — {cfg['case_id']}",
            "",
            f"- 更新时间：{_utc_now()}",
            f"- 事件日 T：{cfg.get('event_date')}",
            "",
            "## 已完成步骤",
        ]
        lines += [f"- [x] {s}" for s in completed] or ["- （无）"]
        remaining = [s for s in STAGE_ORDER if s not in completed]
        lines += ["", "## 待执行步骤"] + ([f"- [ ] {s}" for s in remaining] or ["- （全部完成）"])
        lines += ["", "## 待核实假设"] + ([f"- {p}" for p in pending] or ["- （无）"])
        lines += ["", "## 关键文件",
                  "- `data_request.csv` / `data_manifest.csv` / `analysis_sample.parquet`",
                  "- `data_checks.md` / `data_status.json` / `specification_ledger.csv`",
                  "- `sensitivity.md` / `figures/` / `report.md`",
                  "", "## 下一条执行命令", "", "```", next_command or "（无）", "```", ""]
        self.checkpoint_path.write_text("\n".join(lines), encoding="utf-8")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def runtime_info() -> dict:
    return {"python": platform.python_version(), "platform": platform.platform()}
