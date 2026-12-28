"""Offline launcher for the official Econometric Agent classroom source bundle."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "Econometric-Agent-v0.13.0.zip"
EXPECTED = "07a0db67dac8c0bc309e5503313bff13303ff8d04ce2ee8511b1887346fc51e4"
TARGET = ROOT / "Econometric-Agent-v0.13.0"


def prepare():
    if (ROOT/"tools/offline_demo.py").is_file():
        return ROOT
    if TARGET.exists():
        if (TARGET/"tools/offline_demo.py").is_file():
            return TARGET
        raise SystemExit(f"请使用空目录，已有同名路径且不包含示例，未覆盖 {TARGET}")
    if not ARCHIVE.is_file():
        raise SystemExit(f"请将 {ARCHIVE.name} 与 quickstart.py 放在同一目录。")
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()!=EXPECTED:
        raise SystemExit("压缩包校验失败。请重新下载仓库中原始的 v0.13.0 ZIP。")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tmpdir = Path(tmp)
        with zipfile.ZipFile(ARCHIVE) as z:
            for item in z.infolist():
                if not (tmpdir/item.filename).resolve().is_relative_to(tmpdir.resolve()):
                    raise SystemExit("文件路径越界。")
            z.extractall(tmpdir)
        if not (tmpdir/"tools/offline_demo.py").is_file():
            raise SystemExit("项目包不完整。")
        tmpdir.rename(TARGET)
    return TARGET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web", action="store_true", help="Windows: run the project's web launcher after the demo")
    parser.add_argument("--iv", action="store_true", help="Include the IV example (requires NumPy, pandas, SciPy)")
    args = parser.parse_args()
    project = prepare()
    cmd = [sys.executable, "-B", "tools/offline_demo.py"]
    if args.iv:
        cmd.append("--iv")
    subprocess.run(cmd, cwd=project, check=True)
    app = project/"release/EconometricAgent"
    print("\nProject:", project, "\nWeb UI:", app/"start_web.bat")
    if args.web:
        if os.name != "nt":
            raise SystemExit("请参照 USER_GUIDE.md 的 macOS / Linux 命令启动。")
        subprocess.run(["cmd.exe", "/d", "/c", "start_web.bat"], cwd=app, check=True)


if __name__=="__main__":
    main()
