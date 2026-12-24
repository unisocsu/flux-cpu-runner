#!/usr/bin/env python3
"""
flux-cpu-runner / run.py

Thin wrapper around a stable-diffusion.cpp CPU build (`sd-cli.exe` or the
legacy `sd.exe`) that builds the right command line for FLUX.1 Schnell
(GGUF, Q4_K_S) text-to-image generation on a CPU-only Windows machine,
and also supports pointing it at a plain single-file checkpoint (e.g. an
SD1.5-LCM model) for lower-RAM machines.

Everything here is Python standard library only — see requirements.txt.
"""

from __future__ import annotations

import argparse
import datetime
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# When this file is bundled by PyInstaller (see build_exe.py / gui.py), the
# engine binaries (bin/sd-cli.exe, stable-diffusion.dll, ...) are unpacked
# into a temporary folder at sys._MEIPASS -- that's where we must look for
# them. models/ and output/ must NOT live there: _MEIPASS is wiped after
# each run, so they default to the folder the .exe itself lives in instead,
# which is stable across runs.
if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    _BUNDLE_DIR = Path(sys._MEIPASS)          # read-only, per-run temp copy
    _APP_DIR = Path(sys.executable).resolve().parent  # next to the .exe
else:
    _BUNDLE_DIR = ROOT
    _APP_DIR = ROOT

DEFAULT_BIN_DIR = _BUNDLE_DIR / "bin"
DEFAULT_MODELS_DIR = _APP_DIR / "models"
DEFAULT_OUTPUT_DIR = _APP_DIR / "output"

# Default FLUX.1 Schnell model filenames (see download_models.py)
FLUX_DIFFUSION_MODEL = "flux1-schnell-q4_k_s.gguf"
FLUX_CLIP_L = "clip_l.safetensors"
FLUX_T5XXL = "t5xxl_q4_k_s.gguf"
FLUX_VAE = "ae.safetensors"

# sd.cpp's own binary name changed from `sd.exe` to `sd-cli.exe` + a
# separate `stable-diffusion.dll` partway through its release history.
# We support either, preferring the newer name if both are present.
CANDIDATE_BIN_NAMES = ["sd-cli.exe", "sd.exe"]


def slugify(prompt: str, max_len: int = 40) -> str:
    """Turn a prompt into a short, filesystem-safe slug for the filename."""
    slug = re.sub(r"[^\w\s-]", "", prompt, flags=re.UNICODE).strip().lower()
    slug = re.sub(r"[\s_]+", "-", slug)
    return slug[:max_len].strip("-") or "image"


def find_sd_binary(bin_dir: Path) -> Path:
    for name in CANDIDATE_BIN_NAMES:
        candidate = bin_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No stable-diffusion.cpp binary found in {bin_dir} "
        f"(looked for: {', '.join(CANDIDATE_BIN_NAMES)}). "
        "Run `python download_models.py` first, or pass --bin-dir."
    )


def build_command(args: argparse.Namespace, sd_binary: Path, output_path: Path) -> list[str]:
    cmd: list[str] = [str(sd_binary)]

    if args.model:
        # Single-file checkpoint path (e.g. SD1.5-LCM on a low-RAM machine).
        cmd += ["-m", str(Path(args.model).resolve())]
    else:
        # Standard FLUX.1 Schnell quad: diffusion model + clip_l + t5xxl + vae.
        models_dir = Path(args.models_dir)
        diffusion_model = models_dir / FLUX_DIFFUSION_MODEL
        clip_l = models_dir / FLUX_CLIP_L
        t5xxl = models_dir / FLUX_T5XXL
        vae = models_dir / FLUX_VAE

        missing = [p for p in (diffusion_model, clip_l, t5xxl, vae) if not p.exists()]
        if missing and not args.dry_run:
            names = ", ".join(p.name for p in missing)
            raise FileNotFoundError(
                f"Missing model file(s) in {models_dir}: {names}. "
                "Run `python download_models.py` first."
            )

        cmd += [
            "--diffusion-model", str(diffusion_model),
            "--clip_l", str(clip_l),
            "--t5xxl", str(t5xxl),
            "--vae", str(vae),
        ]
        if args.clip_on_cpu:
            cmd += ["--clip-on-cpu"]

    cmd += [
        "-p", args.prompt,
        "--cfg-scale", str(args.cfg_scale),
        "--sampling-method", args.sampler,
        "--steps", str(args.steps),
        "-W", str(args.width),
        "-H", str(args.height),
        "-o", str(output_path),
        "-v",
    ]

    if args.seed is not None:
        cmd += ["--seed", str(args.seed)]
    if args.threads is not None:
        cmd += ["-t", str(args.threads)]

    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate an image with FLUX.1 Schnell (CPU, GGUF Q4_K_S) "
        "via a local stable-diffusion.cpp build.",
    )
    parser.add_argument("-p", "--prompt", required=True, help="Text prompt.")
    parser.add_argument(
        "-o", "--out-dir", default=str(DEFAULT_OUTPUT_DIR),
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--steps", type=int, default=4, help="Sampling steps (default: 4).")
    parser.add_argument("--cfg-scale", type=float, default=1.0, help="CFG scale (default: 1.0).")
    parser.add_argument("--sampler", default="euler", help="Sampling method (default: euler).")
    parser.add_argument("--width", type=int, default=1024, help="Image width (default: 1024).")
    parser.add_argument("--height", type=int, default=1024, help="Image height (default: 1024).")
    parser.add_argument(
        "--fast", action="store_true",
        help="Shortcut for --width 512 --height 512 (quick test renders).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Seed (default: random).")
    parser.add_argument(
        "--threads", type=int, default=None,
        help="CPU threads for sd-cli.exe (default: let it auto-detect).",
    )
    parser.add_argument(
        "--clip-on-cpu", dest="clip_on_cpu", action="store_true", default=True,
        help="Keep clip/t5 weights explicitly off any GPU path (default: on).",
    )
    parser.add_argument(
        "--no-clip-on-cpu", dest="clip_on_cpu", action="store_false",
        help="Disable the --clip-on-cpu flag passed to sd-cli.exe.",
    )
    parser.add_argument(
        "--model", default=None,
        help="Use a single-file checkpoint (e.g. an SD1.5-LCM model) instead "
        "of the FLUX.1 Schnell quad of model files.",
    )
    parser.add_argument(
        "--models-dir", default=str(DEFAULT_MODELS_DIR),
        help=f"Directory holding the FLUX model files (default: {DEFAULT_MODELS_DIR}).",
    )
    parser.add_argument(
        "--bin-dir", default=str(DEFAULT_BIN_DIR),
        help=f"Directory holding sd-cli.exe/sd.exe (default: {DEFAULT_BIN_DIR}).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print the command that would be run, without running it.",
    )

    args = parser.parse_args()

    if args.fast:
        args.width = 512
        args.height = 512

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{slugify(args.prompt)}.png"
    output_path = out_dir / filename

    try:
        sd_binary = find_sd_binary(Path(args.bin_dir))
    except FileNotFoundError as exc:
        if args.dry_run:
            sd_binary = Path(args.bin_dir) / "sd-cli.exe"
        else:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    try:
        cmd = build_command(args, sd_binary, output_path)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(" ".join(f'"{c}"' if " " in c else c for c in cmd))
        return 0

    print(f"-> running sd-cli.exe, output will be saved to: {output_path}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"sd-cli.exe exited with code {result.returncode}", file=sys.stderr)
        return result.returncode

    if output_path.exists():
        print(f"done: {output_path}")
    else:
        print(
            "warning: sd-cli.exe reported success but the expected output "
            f"file was not found at {output_path}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
