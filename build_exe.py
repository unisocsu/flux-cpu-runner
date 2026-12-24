#!/usr/bin/env python3
"""
flux-cpu-runner / build_exe.py

Builds FluxCpuRunner.exe: a single Windows executable that bundles
  - gui.py (the tkinter front-end) plus run.py / download_models.py (reused
    as plain imports) as the application code, and
  - whatever stable-diffusion.cpp CPU engine files are already sitting in
    bin/ (sd-cli.exe or sd.exe, stable-diffusion.dll, ...)
as PyInstaller "added binaries". That means bin/*.exe/*.dll ship INSIDE the
.exe and are unpacked next to it at startup -- the end user never needs
Python, pip, or a separate engine download: just the one .exe, then pick a
model .gguf file and generate.

Usage (on Windows, with Python + pip available):
    pip install pyinstaller
    python download_models.py --skip-models   # fetches bin/ if not already present
    python build_exe.py
Output:
    dist/FluxCpuRunner.exe

(See .github/workflows/build-windows-exe.yml for a CI job that does exactly
this on a windows-latest GitHub Actions runner and attaches the result to a
GitHub Release automatically -- no local Windows machine required to obtain
a built .exe.)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BIN_DIR = ROOT / "bin"


def main() -> int:
    engine_files = [p for p in BIN_DIR.glob("*") if p.is_file() and p.name != ".gitkeep"]
    if not engine_files:
        print(
            "No engine files found in bin/. Run "
            "`python download_models.py --skip-models` first "
            "(this fetches sd-cli.exe/sd.exe + stable-diffusion.dll only, "
            "not the multi-GB model weights).",
            file=sys.stderr,
        )
        return 1

    print("Bundling engine files found in bin/:")
    for f in engine_files:
        print(f"  - {f.name} ({f.stat().st_size / (1024*1024):,.1f} MB)")

    # PyInstaller's --add-binary SRC<sep>DEST places SRC inside the bundle
    # at DEST (a folder path relative to the bundle root), unpacked at
    # runtime under sys._MEIPASS/DEST. We put everything under a "bin"
    # subfolder, matching how run.py resolves DEFAULT_BIN_DIR when frozen.
    sep = ";" if sys.platform.startswith("win") else ":"
    add_binary_args: list[str] = []
    for f in engine_files:
        add_binary_args += ["--add-binary", f"{f}{sep}bin"]

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--onefile",
        "--name", "FluxCpuRunner",
        "--windowed",
        "--noconfirm",
        *add_binary_args,
        str(ROOT / "gui.py"),
    ]
    print("\nRunning:", " ".join(cmd))
    returncode = subprocess.call(cmd, cwd=ROOT)
    if returncode == 0:
        print(f"\nBuilt: {ROOT / 'dist' / 'FluxCpuRunner.exe'}")
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
