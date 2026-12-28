"""Reproducibility / replication package builder (.zip)."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import zipfile
from pathlib import Path

from . import __version__, schemas
from .case import Case
from .estimate import PipelinePaused
from .validity import inspect_case_validity


def _collect_env() -> dict:
    pkgs = {}
    for name in ("numpy", "pandas", "scipy", "statsmodels", "matplotlib", "pyarrow",
                 "starlette", "uvicorn", "httpx", "yfinance", "openbb", "akshare"):
        try:
            pkgs[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pkgs[name] = None
    return {
        "econ_agent": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": pkgs,
    }


def build_replication_package(case: Case, output_zip: Path | None = None,
                              *, allow_invalid: bool = False) -> Path:
    """Bundle case artifacts, engine source, immutable snapshots, env info, and SHA-256 manifest."""
    if not allow_invalid:
        v = inspect_case_validity(case)
        if not v["deliverable_valid"]:
            raise PipelinePaused(
                "replication package refused (case paused, stale, or review blocked): "
                + "; ".join(v["reasons"])
            )
    cfg = case.load_config()
    case_id = str(cfg.get("case_id") or case.root.name)
    out = Path(output_zip) if output_zip else (case.root / f"{case_id}_replication.zip")
    out.parent.mkdir(parents=True, exist_ok=True)

    checksums: dict[str, str] = {}
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        prefix = f"cases/{case_id}"
        for p in sorted(case.root.rglob("*")):
            if not p.is_file():
                continue
            if p.resolve() == out.resolve() or p.suffix == ".zip":
                continue
            rel = p.relative_to(case.root).as_posix()
            arcname = f"{prefix}/{rel}"
            raw = p.read_bytes()
            zf.writestr(arcname, raw)
            checksums[arcname] = hashlib.sha256(raw).hexdigest()

        # Bundle engine source so the downloaded replication package is self-contained
        eng_root = Path(__file__).resolve().parent
        proj_root = eng_root.parent
        for p in sorted(eng_root.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
                continue
            arcname = f"econ_agent/{p.relative_to(eng_root).as_posix()}"
            raw = p.read_bytes()
            zf.writestr(arcname, raw)
            checksums[arcname] = hashlib.sha256(raw).hexdigest()
        for meta_name in ("pyproject.toml", "requirements.txt"):
            mp = proj_root / meta_name
            if mp.exists():
                raw = mp.read_bytes()
                zf.writestr(meta_name, raw)
                checksums[meta_name] = hashlib.sha256(raw).hexdigest()

        # Referenced snapshots
        snap_ids: set[str] = set()
        if case.manifest_path.exists():
            m = schemas.read_manifest(case.manifest_path)
            for sid in m.loc[m["status"] == "ok", "snapshot_id"]:
                if sid:
                    snap_ids.add(str(sid))
        for sid in sorted(snap_ids):
            sdir = case.snapshots_dir / sid
            if not sdir.exists():
                continue
            for p in sorted(sdir.rglob("*")):
                if not p.is_file():
                    continue
                arcname = f"snapshots/{sid}/{p.relative_to(sdir).as_posix()}"
                raw = p.read_bytes()
                zf.writestr(arcname, raw)
                checksums[arcname] = hashlib.sha256(raw).hexdigest()

        env_bytes = json.dumps(_collect_env(), ensure_ascii=False, indent=2).encode("utf-8")
        zf.writestr("environment.json", env_bytes)
        checksums["environment.json"] = hashlib.sha256(env_bytes).hexdigest()

        repro_readme = (
            f"# {case_id} 复现包\n\n"
            "解压后在含本目录的工程根运行：\n\n"
            f"```powershell\n"
            f"python -m econ_agent run-all --offline --case cases/{case_id}\n"
            f"python -m econ_agent review --case cases/{case_id}\n"
            f"```\n"
        ).encode("utf-8")
        zf.writestr("REPRODUCE.md", repro_readme)
        checksums["REPRODUCE.md"] = hashlib.sha256(repro_readme).hexdigest()

        manifest_txt = "\n".join(f"{h}  {k}" for k, h in sorted(checksums.items())) + "\n"
        zf.writestr("checksums.sha256", manifest_txt.encode("utf-8"))

    return out
