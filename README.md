# flux-cpu-runner

A thin, CPU-only wrapper around [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
for running **FLUX.1 Schnell (GGUF, Q4_K_S)** on Windows machines **with no
dedicated GPU** — just an Intel CPU and RAM.

Tuned for:
- **Primary target:** Intel 13th-gen CPU, 32 GB RAM (no dGPU, iGPU only).
- **Secondary target (optional):** Intel Core i5-10210U, 8 GB RAM — for this
  machine you'll want a lighter model (e.g. SD 1.5 LCM) rather than full FLUX;
  see [Low-RAM machines](#low-ram-machines-i5-10210u--8-gb) below.

## Why Python, not Rust

This tool is a **process wrapper**: its job is to resolve paths, build a
command line, launch `sd-cli.exe`/`sd.exe`, stream its stdout, and name the
output file. It never touches tensors itself — `stable-diffusion.cpp` (a
native, pre-built binary) does all the actual numeric work in C++, so a
compiled host language buys you nothing here. Python wins on every axis that
matters for this job:

- **Less code for the same result.** `subprocess`, `argparse`, `urllib`,
  `zipfile` are all stdlib — no build step, no `cargo build --release`.
- **Easier to tweak.** You'll want to adjust flags, add a `--sampler`, change
  the output naming scheme, etc. Editing a `.py` file and re-running it is a
  10-second loop; a Rust edit is a 10-second loop *plus* a compile.
- **Cross-run cost is identical.** Since the heavy lifting happens inside
  `sd-cli.exe`, the wrapper's own startup time (tens of milliseconds either
  way) is noise next to a multi-second-to-multi-minute image generation.
- **Distribution is still easy.** This repo ships a `gui.py` + `build_exe.py`
  that package a single `FluxCpuRunner.exe` with the engine bundled inside
  (see [Packaged `FluxCpuRunner.exe`](#packaged-fluxcpurunnerexe-no-python-required-gui-engine-bundled)),
  so "no Python required" doesn't cost anything either.

Rust would be the right call if this wrapper were doing CPU-bound work itself
(image post-processing, a custom sampler, etc.) — it isn't, so it isn't.

## Requirements

- Windows 10/11, x64.
- Python 3.9+ (only for running `run.py` / `download_models.py` — not needed
  if you later package a standalone `.exe`).
- ~16 GB free disk space for the model files below.
- No GPU driver, no CUDA, no Vulkan — the CPU-only build of
  `stable-diffusion.cpp` is used.

Prefer a GUI with the engine already bundled in, no Python install needed?
Jump to [Packaged `FluxCpuRunner.exe`](#packaged-fluxcpurunnerexe-no-python-required-gui-engine-bundled).

## Quick start

```powershell
git clone https://github.com/unisocsu/flux-cpu-runner.git
cd flux-cpu-runner

# 1. Download the sd.cpp CPU binary + the FLUX model files
python download_models.py

# 2. Generate an image
python run.py -p "a lone lighthouse on a cliff at sunset, oil painting"
```

The image is written to `output\` with a timestamped filename, e.g.
`output\20261224_193012_a-lone-lighthouse.png`.

## What `download_models.py` fetches

| File | Goes to | Source | Size |
|---|---|---|---|
| `sd-cli.exe` (or legacy `sd.exe`) + `stable-diffusion.dll` | `bin\` | [leejet/stable-diffusion.cpp releases](https://github.com/leejet/stable-diffusion.cpp/releases) — latest `*-bin-win-cpu-x64.zip` asset | ~20 MB |
| `flux1-schnell-Q4_K_S.gguf` | `models\` | [city96/FLUX.1-schnell-gguf](https://huggingface.co/city96/FLUX.1-schnell-gguf) | ~6.8 GB |
| `clip_l.safetensors` | `models\` | [comfyanonymous/flux_text_encoders](https://huggingface.co/comfyanonymous/flux_text_encoders) | ~246 MB |
| `t5xxl_q4_k_s.gguf` | `models\` | [city96/t5-v1_1-xxl-encoder-gguf](https://huggingface.co/city96/t5-v1_1-xxl-encoder-gguf) (renamed from `t5-v1_1-xxl-encoder-Q4_K_S.gguf`) | ~2.7 GB |
| `ae.safetensors` | `models\` | [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) | ~335 MB |

All downloads are plain HTTPS GETs with resume-on-rerun (a partially
downloaded file is detected by its `.part` suffix and re-fetched — this
script does not attempt HTTP range resume, to keep it dependency-free).

Run with `--skip-existing` (default) to avoid re-downloading files that are
already present, or `--force` to re-fetch everything.

The CPU-build asset name on the releases page changes with every build
(e.g. `sd-master-f02e588-bin-win-cpu-x64.zip`), so the script always resolves
`.../releases/latest` via the GitHub API and pattern-matches the asset name
ending in `-bin-win-cpu-x64.zip`, rather than hardcoding a URL or version.

## `run.py` usage

```
python run.py -p "your prompt here" [options]

  -p, --prompt TEXT        Required. The text prompt.
  -o, --out-dir PATH        Output directory (default: output\)
  --steps INT               Sampling steps (default: 4 — FLUX Schnell is
                             distilled for very few steps; more steps will
                             not reliably improve quality and just cost time)
  --cfg-scale FLOAT         CFG scale (default: 1.0 — FLUX Schnell ignores
                             CFG guidance above 1.0 by design)
  --sampler NAME             Sampling method (default: euler)
  --width INT / --height INT Resolution (default: 1024x1024).
                             Pass --fast for a 512x512 shortcut for quick
                             iteration on a prompt.
  --fast                     Shortcut for --width 512 --height 512
  --seed INT                 Seed (default: random each run)
  --threads INT               CPU threads for sd-cli.exe (default: let
                             sd-cli.exe auto-detect, i.e. physical cores)
  --clip-on-cpu / --no-clip-on-cpu
                             Keep CLIP/T5 weights off the (non-existent)
                             GPU path explicitly (default: on — harmless
                             and slightly safer on iGPU-only machines)
  --models-dir / --bin-dir   Override default models\ / bin\ locations
  --dry-run                  Print the sd-cli.exe command without running it
```

Example — faster, smaller test render:

```powershell
python run.py -p "a red bicycle leaning on a brick wall" --fast --seed 42
```

### Defaults rationale (FLUX.1 Schnell specifics)

FLUX.1 Schnell is a **distilled, timestep-conditioned** model: it was
specifically trained to produce a finished image in as few as 1–4 sampling
steps, and does **not** use classifier-free guidance the way SD1.5/SDXL do.
That's why the defaults baked into `run.py` are `--steps 4`,
`--cfg-scale 1.0`, `--sampling-method euler` — these match the examples in
the [official stable-diffusion.cpp FLUX docs](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/flux.md)
and the upstream BFL release notes. Raising `--cfg-scale` above 1.0 or adding
many more steps will not improve a Schnell render the way it would for
FLUX.1 **Dev** (a different, non-distilled checkpoint this wrapper does not
target).

## Low-RAM machines (i5-10210U / 8 GB)

Full FLUX.1 Schnell at Q4_K_S plus clip_l + t5xxl Q4_K_S needs roughly
6.8 + 0.25 + 2.7 + 0.3 GB ≈ **10 GB** of model weights alone, before runtime
overhead — too tight for an 8 GB machine running Windows plus everything
else at the same time. For the 8 GB target, switch to a plain SD 1.5 LCM
checkpoint instead (a few-steps-capable SD1.5 derivative, ~2–4 GB):

```powershell
python run.py --model models\sd15-lcm.safetensors --steps 4 --cfg-scale 1.0 `
  -p "your prompt" --width 512 --height 512
```

`run.py` auto-detects whether `--model` (single-file, non-FLUX) or the
FLUX trio (`--diffusion-model` + `--clip_l` + `--t5xxl` + `--vae`) was
requested and builds the right command line either way. This repo does not
ship an SD1.5-LCM download helper — point `--model` at any SD1.5-LCM
`.safetensors` checkpoint you've downloaded separately (e.g. from
Hugging Face's `latent-consistency` or community LCM-LoRA-merged SD1.5
checkpoints).

## Packaged `FluxCpuRunner.exe` (no Python required, GUI, engine bundled)

For anyone who just wants to **download one file, run it, pick a model, and
generate** — without installing Python or touching a command line — this
repo also ships a small tkinter GUI (`gui.py`) and a build script
(`build_exe.py`) that bundles the stable-diffusion.cpp CPU engine binary
*inside* the `.exe` itself via PyInstaller.

### Get a pre-built .exe (no building required)

Every push to `main` is built automatically on a real Windows GitHub Actions
runner (see `.github/workflows/build-windows-exe.yml`) and uploaded as a
workflow artifact. Pushing a tag like `v1.0.0` additionally **attaches
`FluxCpuRunner.exe` to a GitHub Release**:

```powershell
git tag v1.0.0
git push origin v1.0.0
```

A minute or two later, `FluxCpuRunner.exe` appears on the repo's
[Releases page](https://github.com/unisocsu/flux-cpu-runner/releases). From
there, the whole workflow is:

1. Download `FluxCpuRunner.exe` and run it (no install step needed — it's a
   single self-contained executable with the sd.cpp CPU engine already
   inside it).
2. Click **"Diffusion model (.gguf)" → Browse…** and pick your
   `flux1-schnell-q4_k_s.gguf` (or another FLUX gguf). The app automatically
   looks for a matching `clip_l.safetensors`, `t5xxl*.gguf`/`.safetensors`,
   and `ae.safetensors` in the same folder and fills them in; override any
   of them by hand if needed. If you don't have the model files yet, click
   **"Download FLUX.1 Schnell models…"** to fetch all four into a folder
   you choose.
3. Type a prompt, leave the FLUX.1 Schnell defaults (4 steps, CFG 1.0,
   euler, 1024×1024) or adjust them, and click **Generate**. The image
   lands in the output folder shown (opened with **"Open output folder"**).

The model weight files are **not** bundled into the .exe (they're several
GB each — see [What `download_models.py` fetches](#what-download_modelspy-fetches)
for sizes) — only the ~20 MB sd.cpp engine is. You supply the `.gguf`/
`.safetensors` files yourself, exactly as you asked.

### Build it yourself

```powershell
pip install pyinstaller
python download_models.py --skip-models   # fetches bin\sd-cli.exe / sd.exe
python build_exe.py                        # -> dist\FluxCpuRunner.exe
```

`build_exe.py` auto-discovers whatever is in `bin\` and passes each file to
PyInstaller as `--add-binary ...;bin`, so it bundles `sd-cli.exe` **or**
legacy `sd.exe` (plus `stable-diffusion.dll` if present) without needing to
know the exact filenames in advance. `run.py` is frozen-aware: when running
inside the packaged `.exe`, it reads the engine from the temporary bundle
folder PyInstaller extracts to (`sys._MEIPASS\bin`), but keeps `models\` and
`output\` next to the `.exe` itself (not in that temp folder, which is wiped
after every run) so your downloaded models and generated images persist
between runs.

You can also package the plain CLI the same way if you prefer it over the
GUI:

```powershell
pyinstaller --onefile --add-binary "bin\sd-cli.exe;bin" run.py
```

## Repository layout

```
flux-cpu-runner/
├── run.py                  # CLI wrapper — builds and runs the sd-cli.exe command
├── gui.py                  # tkinter GUI front-end (packaged into FluxCpuRunner.exe)
├── download_models.py      # fetches bin/sd-cli.exe + models/*.gguf,*.safetensors
├── build_exe.py            # PyInstaller build script, bundles the engine into the .exe
├── requirements.txt        # intentionally empty — stdlib only
├── .github/workflows/
│   └── build-windows-exe.yml  # builds FluxCpuRunner.exe on windows-latest CI
├── bin/                    # sd-cli.exe / sd.exe + stable-diffusion.dll (not committed)
├── models/                 # *.gguf / *.safetensors weights (not committed)
├── output/                 # generated images (not committed)
└── .gitignore
```

## License

This repository (the wrapper code) is released under the Apache-2.0 license.
It downloads and invokes third-party software and model weights, each under
their own license — see `stable-diffusion.cpp` (MIT), FLUX.1 Schnell
(Apache-2.0), and the T5/CLIP encoder repos linked above.
