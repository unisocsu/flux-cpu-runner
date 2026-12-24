#!/usr/bin/env python3
"""
flux-cpu-runner / download_models.py

Fetches:
  1. The latest CPU-only Windows build of stable-diffusion.cpp
     (resolved dynamically from the GitHub "latest release" API, since the
     asset filename embeds a changing commit hash) -> bin/
  2. The FLUX.1 Schnell Q4_K_S model files (diffusion model, clip_l, t5xxl,
     vae) from Hugging Face -> models/

Stdlib only: urllib.request, zipfile, json. No `requests`, no `huggingface_hub`.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BIN_DIR = ROOT / "bin"
MODELS_DIR = ROOT / "models"

GITHUB_LATEST_RELEASE_API = (
    "https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest"
)
# Matches the CPU-only Windows x64 build, e.g.
# "sd-master-f02e588-bin-win-cpu-x64.zip". Avoids the cuda/rocm/vulkan builds.
CPU_ASSET_PATTERN = re.compile(r".*-bin-win-cpu-x64\.zip$", re.IGNORECASE)

# (destination filename in models/, source URL)
MODEL_FILES = [
    (
        "flux1-schnell-q4_k_s.gguf",
        "https://huggingface.co/city96/FLUX.1-schnell-gguf/resolve/main/flux1-schnell-Q4_K_S.gguf",
    ),
    (
        "clip_l.safetensors",
        "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors",
    ),
    (
        "t5xxl_q4_k_s.gguf",
        "https://huggingface.co/city96/t5-v1_1-xxl-encoder-gguf/resolve/main/t5-v1_1-xxl-encoder-Q4_K_S.gguf",
    ),
    (
        "ae.safetensors",
        "https://huggingface.co/black-forest-labs/FLUX.1-schnell/resolve/main/ae.safetensors",
    ),
]

USER_AGENT = "flux-cpu-runner/1.0 (+https://github.com/unisocsu/flux-cpu-runner)"


def _progress_hook(block_num: int, block_size: int, total_size: int) -> None:
    if total_size <= 0:
        return
    downloaded = block_num * block_size
    pct = min(100, downloaded * 100 // total_size)
    mb_done = downloaded / (1024 * 1024)
    mb_total = total_size / (1024 * 1024)
    print(f"\r    {pct:3d}%  ({mb_done:,.0f} / {mb_total:,.0f} MB)", end="", flush=True)


def download_file(url: str, dest: Path, force: bool = False) -> None:
    if dest.exists() and not force:
        print(f"[skip] {dest.name} already exists ({dest.stat().st_size / (1024*1024):,.0f} MB)")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    print(f"[fetch] {dest.name}\n    from {url}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request) as response:
            total_size = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            block_size = 1024 * 1024
            with open(tmp_path, "wb") as f:
                while True:
                    chunk = response.read(block_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size:
                        pct = min(100, downloaded * 100 // total_size)
                        mb_done = downloaded / (1024 * 1024)
                        mb_total = total_size / (1024 * 1024)
                        print(f"\r    {pct:3d}%  ({mb_done:,.0f} / {mb_total:,.0f} MB)", end="", flush=True)
            print()
    except urllib.error.HTTPError as exc:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"HTTP {exc.code} fetching {url}") from exc
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    tmp_path.replace(dest)
    print(f"    saved -> {dest}")


def resolve_latest_cpu_asset() -> str:
    """Return the download URL of the latest *-bin-win-cpu-x64.zip asset."""
    request = urllib.request.Request(
        GITHUB_LATEST_RELEASE_API, headers={"User-Agent": USER_AGENT}
    )
    with urllib.request.urlopen(request) as response:
        release = json.loads(response.read().decode("utf-8"))

    for asset in release.get("assets", []):
        name = asset.get("name", "")
        if CPU_ASSET_PATTERN.match(name):
            return asset["browser_download_url"]

    raise RuntimeError(
        "Could not find a '*-bin-win-cpu-x64.zip' asset in the latest "
        "leejet/stable-diffusion.cpp release. The asset naming scheme may "
        "have changed -- check https://github.com/leejet/stable-diffusion.cpp/releases "
        "and download the CPU-only Windows x64 build manually into bin/."
    )


def download_and_extract_binary(force: bool = False) -> None:
    existing = list(BIN_DIR.glob("sd*.exe"))
    if existing and not force:
        names = ", ".join(p.name for p in existing)
        print(f"[skip] sd.cpp binary already present in bin/ ({names})")
        return

    url = resolve_latest_cpu_asset()
    zip_path = ROOT / "_sd_cpu_build.zip"
    download_file(url, zip_path, force=True)

    print(f"[extract] {zip_path.name} -> bin/")
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            # Release zips are generally flat, but handle an enclosing folder
            # just in case; flatten everything directly into bin/.
            target_name = Path(member).name
            if not target_name:
                continue
            with zf.open(member) as src, open(BIN_DIR / target_name, "wb") as dst:
                shutil.copyfileobj(src, dst)

    zip_path.unlink(missing_ok=True)

    found = list(BIN_DIR.glob("sd*.exe"))
    if not found:
        print(
            "warning: extracted the release zip but found no sd*.exe inside bin/; "
            "check bin/ contents manually.",
            file=sys.stderr,
        )
    else:
        print(f"[ok] installed: {', '.join(p.name for p in found)}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download the stable-diffusion.cpp CPU build and the "
        "FLUX.1 Schnell Q4_K_S model files for flux-cpu-runner."
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-download everything even if files already exist.",
    )
    parser.add_argument(
        "--skip-binary", action="store_true",
        help="Skip downloading the stable-diffusion.cpp binary (bin/).",
    )
    parser.add_argument(
        "--skip-models", action="store_true",
        help="Skip downloading the FLUX model files (models/).",
    )
    args = parser.parse_args()

    if not args.skip_binary:
        print("== stable-diffusion.cpp CPU binary ==")
        try:
            download_and_extract_binary(force=args.force)
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print()

    if not args.skip_models:
        print("== FLUX.1 Schnell Q4_K_S model files ==")
        for filename, url in MODEL_FILES:
            dest = MODELS_DIR / filename
            try:
                download_file(url, dest, force=args.force)
            except Exception as exc:
                print(f"error downloading {filename}: {exc}", file=sys.stderr)
                return 1
        print()

    print("All done. Try:  python run.py -p \"a lovely cat holding a sign says 'hi'\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
