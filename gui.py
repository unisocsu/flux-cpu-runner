#!/usr/bin/env python3
"""
flux-cpu-runner / gui.py

A minimal, dependency-free (tkinter + stdlib) desktop front-end for run.py.
This is the file packaged by build_exe.py into FluxCpuRunner.exe, together
with the stable-diffusion.cpp CPU engine from bin/ -- so the packaged .exe
needs nothing besides:

  1. download it (see the repo's Releases page) and run it,
  2. pick a FLUX.1 Schnell diffusion .gguf file -- clip_l / t5xxl / vae are
     auto-detected if they sit in the same folder, or can be picked by hand,
  3. type a prompt and click "Generate".

Everything here is Python standard library (tkinter included), except for
reusing run.py / download_models.py from this same repo.
"""

from __future__ import annotations

import datetime
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

import download_models as dl  # reuses download_file()/MODEL_FILES
import run as runner  # reuses find_sd_binary()/slugify()/defaults

APP_TITLE = "FLUX CPU Runner"

CLIP_CANDIDATES = ["clip_l.safetensors"]
T5_CANDIDATES = [
    "t5xxl_q4_k_s.gguf",
    "t5xxl_fp16.safetensors",
    "t5xxl_fp8_e4m3fn.safetensors",
    "t5-v1_1-xxl-encoder-Q4_K_S.gguf",
]
VAE_CANDIDATES = ["ae.safetensors", "ae.sft"]


def guess_companion_files(diffusion_model_path: Path) -> dict[str, Path | None]:
    """Given the chosen diffusion-model .gguf, try to find a matching
    clip_l / t5xxl / vae file sitting in the same folder."""
    folder = diffusion_model_path.parent
    guesses: dict[str, Path | None] = {"clip_l": None, "t5xxl": None, "vae": None}

    for name in CLIP_CANDIDATES:
        if (folder / name).exists():
            guesses["clip_l"] = folder / name
            break
    for name in T5_CANDIDATES:
        if (folder / name).exists():
            guesses["t5xxl"] = folder / name
            break
    for name in VAE_CANDIDATES:
        if (folder / name).exists():
            guesses["vae"] = folder / name
            break

    # Loose fallback: anything in the folder whose name hints at its role.
    if guesses["t5xxl"] is None:
        for p in folder.glob("*.gguf"):
            if p != diffusion_model_path and "t5" in p.name.lower():
                guesses["t5xxl"] = p
                break
    if guesses["clip_l"] is None:
        for p in folder.glob("*.safetensors"):
            if "clip" in p.name.lower():
                guesses["clip_l"] = p
                break
    if guesses["vae"] is None:
        for p in folder.glob("*.safetensors"):
            if p.name.lower() in ("ae.safetensors",) or "vae" in p.name.lower():
                guesses["vae"] = p
                break

    return guesses


class FluxGui(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("760x680")
        self.minsize(680, 580)

        self.log_queue: "queue.Queue[str]" = queue.Queue()
        self.worker_thread: threading.Thread | None = None

        self.diffusion_var = tk.StringVar()
        self.clip_var = tk.StringVar()
        self.t5_var = tk.StringVar()
        self.vae_var = tk.StringVar()
        self.output_dir_var = tk.StringVar(value=str(runner.DEFAULT_OUTPUT_DIR))

        self.steps_var = tk.StringVar(value="4")
        self.cfg_var = tk.StringVar(value="1.0")
        self.sampler_var = tk.StringVar(value="euler")
        self.width_var = tk.StringVar(value="1024")
        self.height_var = tk.StringVar(value="1024")
        self.seed_var = tk.StringVar(value="")

        self._build_widgets()
        self._poll_log_queue()
        self._log(f"Engine: {self._engine_status()}")
        self._log(f"Output folder: {self.output_dir_var.get()}")

    # --- engine status -----------------------------------------------------
    def _engine_status(self) -> str:
        try:
            path = runner.find_sd_binary(runner.DEFAULT_BIN_DIR)
            return f"found ({path})"
        except FileNotFoundError:
            return f"NOT FOUND in {runner.DEFAULT_BIN_DIR} -- this build is missing its engine."

    # --- UI construction -----------------------------------------------------
    def _build_widgets(self) -> None:
        pad = {"padx": 8, "pady": 4}

        files_frame = ttk.LabelFrame(self, text="Model files")
        files_frame.pack(fill="x", **pad)

        self._file_row(files_frame, "Diffusion model (.gguf)", self.diffusion_var,
                        self._pick_diffusion_model, row=0)
        self._file_row(files_frame, "clip_l (.safetensors)", self.clip_var,
                        lambda: self._pick_file(self.clip_var), row=1)
        self._file_row(files_frame, "t5xxl (.gguf/.safetensors)", self.t5_var,
                        lambda: self._pick_file(self.t5_var), row=2)
        self._file_row(files_frame, "vae (.safetensors)", self.vae_var,
                        lambda: self._pick_file(self.vae_var), row=3)

        ttk.Button(
            files_frame, text="Download FLUX.1 Schnell models\u2026",
            command=self._download_models,
        ).grid(row=4, column=0, columnspan=3, sticky="w", padx=4, pady=(4, 8))

        prompt_frame = ttk.LabelFrame(self, text="Prompt")
        prompt_frame.pack(fill="x", **pad)
        self.prompt_text = tk.Text(prompt_frame, height=4, wrap="word")
        self.prompt_text.pack(fill="x", padx=4, pady=4)

        opts_frame = ttk.LabelFrame(self, text="Options (FLUX.1 Schnell defaults)")
        opts_frame.pack(fill="x", **pad)
        self._opt_row(opts_frame, "Steps", self.steps_var, 0, 0)
        self._opt_row(opts_frame, "CFG scale", self.cfg_var, 0, 2)
        self._opt_row(opts_frame, "Sampler", self.sampler_var, 0, 4)
        self._opt_row(opts_frame, "Width", self.width_var, 1, 0)
        self._opt_row(opts_frame, "Height", self.height_var, 1, 2)
        self._opt_row(opts_frame, "Seed (blank = random)", self.seed_var, 1, 4)

        out_frame = ttk.Frame(self)
        out_frame.pack(fill="x", **pad)
        ttk.Label(out_frame, text="Output folder:").pack(side="left")
        ttk.Entry(out_frame, textvariable=self.output_dir_var).pack(
            side="left", fill="x", expand=True, padx=4
        )
        ttk.Button(out_frame, text="Browse\u2026", command=self._pick_output_dir).pack(side="left")

        action_frame = ttk.Frame(self)
        action_frame.pack(fill="x", **pad)
        self.run_button = ttk.Button(action_frame, text="Generate", command=self._on_generate)
        self.run_button.pack(side="left")
        ttk.Button(
            action_frame, text="Open output folder", command=self._open_output_folder
        ).pack(side="left", padx=4)

        log_frame = ttk.LabelFrame(self, text="Log")
        log_frame.pack(fill="both", expand=True, **pad)
        self.log_box = scrolledtext.ScrolledText(log_frame, state="disabled", wrap="word")
        self.log_box.pack(fill="both", expand=True, padx=4, pady=4)

    def _file_row(self, parent, label, var, command, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(parent, textvariable=var, width=55).grid(row=row, column=1, sticky="we", padx=4)
        ttk.Button(parent, text="Browse\u2026", command=command).grid(row=row, column=2, padx=4)
        parent.grid_columnconfigure(1, weight=1)

    def _opt_row(self, parent, label, var, row, col):
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", padx=4, pady=2)
        ttk.Entry(parent, textvariable=var, width=10).grid(row=row, column=col + 1, padx=4)

    # --- file pickers --------------------------------------------------------
    def _pick_diffusion_model(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose the FLUX diffusion model (.gguf)",
            filetypes=[("GGUF model", "*.gguf"), ("All files", "*.*")],
        )
        if not path:
            return
        self.diffusion_var.set(path)
        guesses = guess_companion_files(Path(path))
        if guesses["clip_l"] and not self.clip_var.get():
            self.clip_var.set(str(guesses["clip_l"]))
        if guesses["t5xxl"] and not self.t5_var.get():
            self.t5_var.set(str(guesses["t5xxl"]))
        if guesses["vae"] and not self.vae_var.get():
            self.vae_var.set(str(guesses["vae"]))
        self._log(f"Selected diffusion model: {path}")
        for key, val in guesses.items():
            if val:
                self._log(f"  auto-detected {key}: {val}")
        missing = [k for k, v in guesses.items() if not v]
        if missing:
            self._log(
                f"  could not auto-detect: {', '.join(missing)} -- "
                "pick them by hand above, or use 'Download FLUX.1 Schnell models\u2026'."
            )

    def _pick_file(self, var: tk.StringVar) -> None:
        path = filedialog.askopenfilename(title="Choose file")
        if path:
            var.set(path)

    def _pick_output_dir(self) -> None:
        path = filedialog.askdirectory(title="Choose output folder")
        if path:
            self.output_dir_var.set(path)

    def _open_output_folder(self) -> None:
        out_dir = Path(self.output_dir_var.get())
        out_dir.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32" and hasattr(os, "startfile"):
            os.startfile(str(out_dir))  # type: ignore[attr-defined]
        else:
            messagebox.showinfo(APP_TITLE, f"Output folder:\n{out_dir}")

    # --- logging -------------------------------------------------------------
    def _log(self, line: str) -> None:
        self.log_queue.put(line)

    def _poll_log_queue(self) -> None:
        try:
            while True:
                line = self.log_queue.get_nowait()
                self.log_box.configure(state="normal")
                self.log_box.insert("end", line + "\n")
                self.log_box.see("end")
                self.log_box.configure(state="disabled")
        except queue.Empty:
            pass
        self.after(150, self._poll_log_queue)

    # --- optional model download ---------------------------------------------
    def _download_models(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showwarning(APP_TITLE, "Another operation is already running.")
            return
        target_dir_str = filedialog.askdirectory(
            title="Choose a folder to download the FLUX.1 Schnell model files into"
        )
        if not target_dir_str:
            return
        target_dir = Path(target_dir_str)

        def work() -> None:
            self._log(f"Downloading FLUX.1 Schnell model files into {target_dir} ...")
            for filename, url in dl.MODEL_FILES:
                dest = target_dir / filename
                try:
                    self._log(f"  fetching {filename} ...")
                    dl.download_file(url, dest, force=False)
                    self._log(f"  saved: {dest}")
                except Exception as exc:  # noqa: BLE001
                    self._log(f"  ERROR downloading {filename}: {exc}")
                    return
            self._log("All model files downloaded.")
            self.diffusion_var.set(str(target_dir / runner.FLUX_DIFFUSION_MODEL))
            self.clip_var.set(str(target_dir / runner.FLUX_CLIP_L))
            self.t5_var.set(str(target_dir / runner.FLUX_T5XXL))
            self.vae_var.set(str(target_dir / runner.FLUX_VAE))

        self.worker_thread = threading.Thread(target=work, daemon=True)
        self.worker_thread.start()

    # --- generate --------------------------------------------------------------
    def _on_generate(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showwarning(APP_TITLE, "A generation is already running.")
            return

        prompt = self.prompt_text.get("1.0", "end").strip()
        if not prompt:
            messagebox.showerror(APP_TITLE, "Please enter a prompt.")
            return

        diffusion_model = self.diffusion_var.get().strip()
        if not diffusion_model:
            messagebox.showerror(APP_TITLE, "Please choose a diffusion model (.gguf) file.")
            return

        try:
            sd_binary = runner.find_sd_binary(runner.DEFAULT_BIN_DIR)
        except FileNotFoundError as exc:
            messagebox.showerror(APP_TITLE, str(exc))
            return

        try:
            cfg_scale = float(self.cfg_var.get() or 1.0)
            steps = int(self.steps_var.get() or 4)
            width = int(self.width_var.get() or 1024)
            height = int(self.height_var.get() or 1024)
            seed = int(self.seed_var.get()) if self.seed_var.get().strip() else None
        except ValueError:
            messagebox.showerror(APP_TITLE, "Steps/CFG/width/height/seed must be numbers.")
            return
        sampler = self.sampler_var.get().strip() or "euler"

        out_dir = Path(self.output_dir_var.get())
        out_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = out_dir / f"{timestamp}_{runner.slugify(prompt)}.png"

        # Build the sd-cli.exe command directly from exactly the files the
        # user picked (rather than runner.build_command's models/ lookup).
        cmd = [str(sd_binary), "--diffusion-model", diffusion_model]
        if self.clip_var.get():
            cmd += ["--clip_l", self.clip_var.get()]
        if self.t5_var.get():
            cmd += ["--t5xxl", self.t5_var.get()]
        if self.vae_var.get():
            cmd += ["--vae", self.vae_var.get()]
        cmd += [
            "--clip-on-cpu",
            "-p", prompt,
            "--cfg-scale", str(cfg_scale),
            "--sampling-method", sampler,
            "--steps", str(steps),
            "-W", str(width),
            "-H", str(height),
            "-o", str(output_path),
            "-v",
        ]
        if seed is not None:
            cmd += ["--seed", str(seed)]

        self.run_button.configure(state="disabled")
        self._log("")
        self._log(f"Running: {' '.join(cmd)}")

        def work() -> None:
            try:
                process = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1,
                )
                for line in process.stdout:  # type: ignore[union-attr]
                    self._log(line.rstrip())
                process.wait()
                if process.returncode == 0 and output_path.exists():
                    self._log(f"Done: {output_path}")
                else:
                    self._log(f"sd-cli.exe exited with code {process.returncode}")
            except Exception as exc:  # noqa: BLE001
                self._log(f"ERROR: {exc}")
            finally:
                self.run_button.configure(state="normal")

        self.worker_thread = threading.Thread(target=work, daemon=True)
        self.worker_thread.start()


def main() -> None:
    app = FluxGui()
    app.mainloop()


if __name__ == "__main__":
    main()
