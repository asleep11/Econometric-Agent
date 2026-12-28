"""Compile native Windows Desktop GUI .exe (WinForms + WebView2) and single-file self-extracting .exe."""
from __future__ import annotations

import hashlib
import shutil
import struct
import subprocess
import time
import zipfile
from pathlib import Path
from PIL import Image, ImageDraw

WORKSPACE = Path(__file__).resolve().parents[1]
TOOLS_DIR = WORKSPACE / "packaging_tools"
WV2_DIR = TOOLS_DIR / "webview2_sdk"
RELEASE_DIR = WORKSPACE / "release"
APP_DIR = RELEASE_DIR / "EconometricAgent"
CSC = Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe")


def make_icon(ico_path: Path) -> None:
    """Create a multi-size Windows .ico with econometric chart + OLS trendline."""
    base = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    draw = ImageDraw.Draw(base)

    draw.rounded_rectangle([12, 12, 244, 244], radius=48, fill=(17, 29, 53, 255), outline=(56, 118, 208, 255), width=6)
    for y in (72, 116, 160, 204):
        draw.line([(40, y), (216, y)], fill=(38, 58, 94, 255), width=2)

    bars = [
        (52, 156, 78, 204, (45, 149, 150, 255)),
        (92, 124, 118, 204, (56, 173, 169, 255)),
        (132, 140, 158, 204, (72, 191, 227, 255)),
        (172, 86, 198, 204, (100, 223, 223, 255)),
    ]
    for x0, y0, x1, y1, col in bars:
        draw.rounded_rectangle([x0, y0, x1, y1], radius=6, fill=col)

    pts = [(48, 174), (105, 138), (145, 115), (206, 68)]
    draw.line(pts, fill=(255, 196, 61, 255), width=10)
    for px, py in pts:
        draw.ellipse([px - 9, py - 9, px + 9, py + 9], fill=(255, 224, 130, 255), outline=(17, 29, 53, 255), width=3)

    base.save(ico_path, format="ICO", sizes=[(256, 256), (64, 64), (48, 48), (32, 32), (16, 16)])
    print(f"[icon] Generated {ico_path}")


def run_csc(args: list[str]) -> None:
    cmd = [str(CSC), "/nologo", *args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"csc.exe failed ({res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")


def main() -> None:
    t0 = time.time()
    if not (APP_DIR / "_runtime/python/Scripts/monty.exe").is_file():
        raise RuntimeError("Prepare the portable runtime with Monty before packaging.")
    if any((APP_DIR / d).exists() for d in ("hub_runs",".research","data_clean","phase4_eval",".env","cases","snapshots",".venv")):
        raise RuntimeError("Build in a clean staging tree without local data.")
    ico_path = TOOLS_DIR / "app.ico"
    make_icon(ico_path)

    # Clean any temporary WebView2 profile inside APP_DIR before packaging (ignore if currently open)
    for stale_bak in APP_DIR.glob("*.running.bak"):
        try:
            stale_bak.unlink()
        except OSError:
            pass

    # Copy WebView2 SDK DLLs into APP_DIR next to EconometricAgent.exe (skip if already identical)
    for dll_name in ("Microsoft.Web.WebView2.Core.dll", "Microsoft.Web.WebView2.WinForms.dll", "WebView2Loader.dll"):
        src_dll = WV2_DIR / dll_name
        if not src_dll.exists():
            raise FileNotFoundError(f"Missing WebView2 DLL: {src_dll}")
        dst_dll = APP_DIR / dll_name
        if not dst_dll.exists() or dst_dll.stat().st_size != src_dll.stat().st_size:
            shutil.copy2(src_dll, dst_dll)

    # 0. Compile standalone Uninstaller: release/EconometricAgent/Uninstall.exe
    uninst_exe = APP_DIR / "Uninstall.exe"
    print(f"[0/4] Compiling Uninstaller -> {uninst_exe}")
    run_csc([
        "/target:winexe",
        "/platform:x64",
        "/optimize+",
        f"/win32icon:{ico_path}",
        f"/out:{uninst_exe}",
        "/r:System.dll",
        "/r:System.Drawing.dll",
        "/r:System.Windows.Forms.dll",
        str(TOOLS_DIR / "Uninstaller.cs"),
    ])

    # 1. Compile native Desktop GUI application (/target:winexe -> NO black console window, NO external browser!)
    inner_exe = APP_DIR / "EconometricAgent.exe"
    temp_inner_exe = TOOLS_DIR / "EconometricAgent_built.exe"
    print(f"[1/4] Compiling native Desktop Window app -> {inner_exe}")
    run_csc([
        "/target:winexe",
        "/platform:x64",
        "/optimize+",
        f"/win32icon:{ico_path}",
        f"/out:{temp_inner_exe}",
        "/r:System.dll",
        "/r:System.Drawing.dll",
        "/r:System.Windows.Forms.dll",
        f"/r:{WV2_DIR / 'Microsoft.Web.WebView2.Core.dll'}",
        f"/r:{WV2_DIR / 'Microsoft.Web.WebView2.WinForms.dll'}",
        str(TOOLS_DIR / "EconometricAgentLauncher.cs"),
    ])
    try:
        shutil.copy2(temp_inner_exe, inner_exe)
    except PermissionError:
        # Running .exe on Windows NTFS can be renamed in place without closing user's active window
        bak = APP_DIR / f".EconometricAgent.{int(time.time())}.running.bak"
        inner_exe.rename(bak)
        shutil.copy2(temp_inner_exe, inner_exe)
    temp_inner_exe.unlink(missing_ok=True)

    # 2. Compile single-file GUI bootstrapper stub
    stub_exe = TOOLS_DIR / "bootstrapper_stub.exe"
    print(f"[2/4] Compiling single-file GUI bootstrapper stub -> {stub_exe}")
    run_csc([
        "/target:winexe",
        "/platform:x64",
        "/optimize+",
        f"/win32icon:{ico_path}",
        f"/out:{stub_exe}",
        "/r:System.dll",
        "/r:System.Drawing.dll",
        "/r:System.Windows.Forms.dll",
        "/r:System.IO.Compression.dll",
        str(TOOLS_DIR / "SingleFileBootstrapper.cs"),
    ])

    # 3. Create compressed payload archive of release/EconometricAgent
    payload_zip = TOOLS_DIR / "payload_0.13.0.zip"
    if payload_zip.exists():
        payload_zip.unlink()
    print(f"[3/4] Compressing desktop app payload -> {payload_zip} ...")
    all_files = sorted(
        p for p in APP_DIR.rglob("*")
        if p.is_file() and not set(p.parts).intersection({".webview_data","__pycache__",".pytest_cache",".git"}) and not p.name.startswith(".env") and not p.name.endswith(".running.bak")
    )
    with zipfile.ZipFile(payload_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as zf:
        for idx, fpath in enumerate(all_files, 1):
            arcname = fpath.relative_to(APP_DIR).as_posix()
            zf.write(fpath, arcname)
            if idx % 3000 == 0 or idx == len(all_files):
                print(f"  packed {idx}/{len(all_files)} files...", flush=True)

    h = hashlib.sha256()
    with payload_zip.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    build_id = ("0130_" + h.hexdigest()[:11]).encode("ascii")
    assert len(build_id) == 16

    # 4. Assemble single-file desktop executable: EconometricAgent_v0.13.0.exe
    single_exe = RELEASE_DIR / "EconometricAgent_v0.13.0.exe"
    if single_exe.exists():
        single_exe.unlink()
    print(f"[4/4] Building single-file desktop executable -> {single_exe}")

    stub_bytes = stub_exe.read_bytes()
    zip_offset = len(stub_bytes)
    zip_length = payload_zip.stat().st_size

    with single_exe.open("wb") as out_f:
        out_f.write(stub_bytes)
        with payload_zip.open("rb") as zf_in:
            shutil.copyfileobj(zf_in, out_f, length=4 * 1024 * 1024)
        trailer = build_id + struct.pack("<qq", zip_offset, zip_length) + b"ECAG0130"
        assert len(trailer) == 40
        out_f.write(trailer)

    payload_zip.unlink(missing_ok=True)
    stub_exe.unlink(missing_ok=True)

    mb = single_exe.stat().st_size / (1024 * 1024)
    dt = time.time() - t0
    print(f"SUCCESS in {dt:.1f}s!")
    print(f"  1) Single-file Desktop EXE : {single_exe} ({mb:.2f} MB)  [build_id={build_id.decode('ascii')}]")
    print(f"  2) Desktop App Folder EXE  : {inner_exe}")


if __name__ == "__main__":
    main()
