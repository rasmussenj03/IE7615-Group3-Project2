"""Milestone 4 live demo: the Milestone 2 pipeline (`t2i.py`) with the Milestone 3 LoRA adapter.

Everything here is a thin layer over code that earlier milestones built and evaluated:

    t2i.load_components      SD 1.5 loaded as tokenizer, CLIP text encoder, UNet, VAE (Milestone 2)
    t2i.generate             the hand-written guided denoising loop, seeded per image (Milestone 2)
    t2i.cross_attention_maps where each prompt token is read in the image (Milestone 2)
    t2i.ClipScorer           CLIP ViT-B/32 prompt-alignment score (Milestone 1 encoder)
    lora.load_lora           rank-8 cross-attention adapter trained on our COCO subset (Milestone 3, Task 4)

What the demo adds: named presets (`fast` is the Milestone 3 recommendation), the Stable
Diffusion safety checker (our hand-wired loader skips it, and live audience prompts are
unvetted), labeled figures, an interactive prompt panel, and a saved image + JSON record for
every generation so any demo image can be reproduced from its seed and settings.

Notebook:  from demo import Demo; d = Demo(); d.run_act("03_guidance")
CLI:       python demo.py render                      # every act in demo_prompts.json -> outputs/demo/
           python demo.py render --acts 03_guidance 07_failures
           python demo.py generate "a prompt" --seeds 1 2 3 --preset fast
           python demo.py list
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import re
import sys
import textwrap
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT / "Milestone 2") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "Milestone 2"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import t2i  # noqa: E402

SCRIPT = HERE / "demo_prompts.json"
OUT_DIR = HERE / "outputs"
LORA_DIR = REPO_ROOT / "Milestone 3" / "outputs" / "task4_comparison" / "lora_run" / "lora"
LORA_WEIGHTS = LORA_DIR / "unet_cross_attention_lora.safetensors"

SAMPLER_LABELS = {
    "ddpm": "DDPM", "ddim": "DDIM", "pndm": "PNDM", "euler": "Euler", "euler_a": "Euler a",
    "dpmpp_2m": "DPM++ 2M", "dpmpp_2m_karras": "DPM++ 2M K",
}

# Reference values for reading a CLIP ViT-B/32 score (Milestone 3 Task 4, 200 held-out captions)
CLIP_REFERENCE = {"generated (base)": 31.37, "real COCO photos": 30.37}


def load_script(path: Path = SCRIPT) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def repo_path(path: Path) -> str:
    """Path relative to the repo root with forward slashes (absolute if outside the repo)."""
    path = Path(path).resolve()
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


# ---------------------------------------------------------------------------
# One generated image and its settings
# ---------------------------------------------------------------------------

@dataclass
class Shot:
    image: Image.Image
    prompt: str
    seed: int
    sampler: str
    steps: int
    guidance_scale: float
    lora: bool = False
    negative_prompt: str = ""
    clip_score: float | None = None
    seconds: float | None = None       # per image, from t2i.generate's timings
    flagged: bool = False              # blocked by the safety checker
    tokens: int | None = None          # CLIP tokens including start and end
    truncated: bool = False            # prompt longer than 77 tokens
    note: str = ""                     # extra line for the figure (PSNR, a label, ...)
    path: Path | None = None
    group: str | None = None           # output subfolder the image was saved to

    def caption(self, show_prompt: bool = False, width: int = 40) -> str:
        head = f"seed {self.seed} · {SAMPLER_LABELS.get(self.sampler, self.sampler)} {self.steps} · w {self.guidance_scale:g}"
        if self.lora:
            head += " · LoRA"
        if self.flagged:
            stats = ["blocked by safety checker"]
        else:
            stats = []
            if self.clip_score is not None:
                stats.append(f"CLIP {self.clip_score:.1f}")
            if self.seconds is not None:
                stats.append(f"{self.seconds:.1f} s")
        lines = [textwrap.fill(f'"{self.prompt}"', width)] if show_prompt else []
        lines += [head] + ([" · ".join(stats)] if stats else []) + ([self.note] if self.note else [])
        return "\n".join(lines)

    def record(self) -> dict:
        return {
            "prompt": self.prompt, "negative_prompt": self.negative_prompt, "seed": self.seed,
            "sampler": self.sampler, "steps": self.steps, "guidance_scale": self.guidance_scale,
            "lora": self.lora, "clip_score_b32": self.clip_score, "seconds_per_image": self.seconds,
            "safety_flagged": self.flagged, "prompt_tokens": self.tokens, "prompt_truncated": self.truncated,
            "note": self.note, "image": self.path.name if self.path else None,
        }


@dataclass
class ActResult:
    act: dict
    shots: list[Shot]
    fig: Any = None
    extras: dict = field(default_factory=dict)

    def __repr__(self) -> str:  # keeps notebooks from printing a long dataclass after the figure
        return f"<{self.act.get('id', 'act')}: {len(self.shots)} images>"


def shot_name(s: Shot) -> str:
    words = re.findall(r"[a-z0-9]+", s.prompt.lower())[:6]
    slug = "-".join(words)[:40] or "empty"
    digest = hashlib.sha1(f"{s.prompt}|{s.negative_prompt}".encode("utf-8")).hexdigest()[:6]
    g = f"{float(s.guidance_scale):g}".replace(".", "p")
    return f"{slug}_{digest}_seed{s.seed}_{s.sampler}_n{s.steps}_g{g}" + ("_lora" if s.lora else "")


def placeholder(size=(512, 512), text="blocked by the safety checker") -> Image.Image:
    img = Image.new("RGB", size, (120, 120, 120))
    draw = ImageDraw.Draw(img)
    w = draw.textlength(text)
    draw.text(((size[0] - w) / 2, size[1] / 2 - 6), text, fill=(240, 240, 240))
    return img


def latent_preview(latents: torch.Tensor, size: int = 512) -> Image.Image:
    """Show the starting noise z_T [1, 4, 64, 64]: three of its four channels as RGB."""
    z = latents[0, :3].float().cpu()
    z = (z - z.min()) / (z.max() - z.min() + 1e-8)
    arr = (z.permute(1, 2, 0).numpy() * 255).astype("uint8")
    return Image.fromarray(arr).resize((size, size), Image.NEAREST)


# ---------------------------------------------------------------------------
# Safety checker
# ---------------------------------------------------------------------------

class SafetyFilter:
    """The Stable Diffusion 1.5 safety checker (CLIP ViT-L/14 image embeddings compared with
    fixed concept embeddings). It ships with the model but `t2i.load_components` does not load
    it. Flagged images are replaced by a gray placeholder before they are shown or saved."""

    def __init__(self, model_id: str, device: str, dtype: torch.dtype):
        from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
        from transformers import CLIPImageProcessor

        self.processor = CLIPImageProcessor.from_pretrained(model_id, subfolder="feature_extractor")
        self.model = StableDiffusionSafetyChecker.from_pretrained(model_id, subfolder="safety_checker")
        self.model.to(device, dtype).eval().requires_grad_(False)
        self.device, self.dtype = device, dtype

    @torch.no_grad()
    def flags(self, images: Sequence[Image.Image]) -> list[bool]:
        clip_input = self.processor(images=list(images), return_tensors="pt").pixel_values.to(self.device, self.dtype)
        arrays = np.stack([np.asarray(im, dtype=np.float32) / 255 for im in images])
        _, has_nsfw = self.model(clip_input=clip_input, images=arrays)
        return [bool(x) for x in has_nsfw]


# ---------------------------------------------------------------------------
# The demo
# ---------------------------------------------------------------------------

class Demo:
    """Loads the pipeline once and runs the demo acts. Every image is saved to
    out_dir/<group>/ as PNG + JSON (prompt, seed, sampler, steps, guidance, LoRA, CLIP score,
    timing, safety flag, package versions)."""

    def __init__(self, device: str | None = None, lora: bool = True, safety: bool = True, score: bool = True,
                 out_dir: Path = OUT_DIR / "live", script: Path = SCRIPT, batch_size: int = 4,
                 verbose: bool = True):
        t0 = time.perf_counter()
        self.script = load_script(script)
        self.presets = {k: {"sampler": v["sampler"], "steps": v["steps"], "guidance_scale": v["guidance_scale"]}
                        for k, v in self.script["presets"].items()}
        self.acts = {a["id"]: a for a in self.script["acts"]}
        self.out_dir = Path(out_dir)
        self.batch_size = batch_size
        self.verbose = verbose

        self.c = t2i.load_components(t2i.MODEL_ID, device)
        if self.c.device == "cpu":
            print("WARNING: no GPU found. Each image will take minutes; use a CUDA runtime for the live demo.")

        self.has_lora, self.lora_meta = False, None
        if lora and LORA_WEIGHTS.exists():
            lora_module = importlib.import_module("lora")  # Milestone 2/lora.py
            self.lora_meta = lora_module.load_lora(self.c.unet, LORA_DIR, dtype=self.c.dtype)
            self.c.unet.eval()
            self.c.unet.disable_adapters()   # off unless a call asks for it
            self.has_lora = True
        elif lora:
            print(f"LoRA weights not found at {LORA_WEIGHTS}; LoRA comparisons are disabled.")

        self.safety = SafetyFilter(self.c.model_id, self.c.device, self.c.dtype) if safety else None
        self.scorer = t2i.ClipScorer(device=self.c.device) if score else None
        self.env = t2i.environment_info()
        if verbose:
            gpu = self.env.get("gpu", self.c.device)
            print(f"Loaded {self.c.model_id} on {gpu} ({self.c.dtype}) in {time.perf_counter() - t0:.0f} s | "
                  f"LoRA: {'loaded' if self.has_lora else 'off'} | safety checker: {'on' if self.safety else 'OFF'} | "
                  f"CLIP scoring: {'on' if self.scorer else 'off'}")

    # -- settings -----------------------------------------------------------

    def settings(self, preset: str = "fast", sampler: str | None = None, steps: int | None = None,
                 guidance_scale: float | None = None) -> dict:
        if preset not in self.presets:
            raise ValueError(f"unknown preset {preset!r}; choose from {list(self.presets)}")
        s = dict(self.presets[preset])
        for key, value in (("sampler", sampler), ("steps", steps), ("guidance_scale", guidance_scale)):
            if value is not None:
                s[key] = value
        if s["sampler"] not in t2i.SAMPLERS:
            raise ValueError(f"unknown sampler {s['sampler']!r}; choose from {list(t2i.SAMPLERS)}")
        return s

    @contextmanager
    def adapters(self, on: bool):
        """Turn the LoRA adapters on for the duration of a block, then off again."""
        if on and not self.has_lora:
            raise RuntimeError("LoRA adapters are not loaded (Demo(lora=True) needs the Milestone 3 weights)")
        if self.has_lora:
            (self.c.unet.enable_adapters if on else self.c.unet.disable_adapters)()
        try:
            yield
        finally:
            if self.has_lora:
                self.c.unet.disable_adapters()

    # -- generation ---------------------------------------------------------

    def generate(self, prompt: str | Sequence[str], seeds: int | Sequence[int] = (0,), preset: str = "fast",
                 lora: bool = False, negative_prompt: str = "", save: str | None = "live",
                 sampler: str | None = None, steps: int | None = None,
                 guidance_scale: float | None = None) -> list[Shot]:
        """Generate one image per seed (a single prompt) or per (prompt, seed) pair (a list of prompts)."""
        seeds = [seeds] if isinstance(seeds, int) else list(seeds)
        prompts = [prompt] * len(seeds) if isinstance(prompt, str) else list(prompt)
        if len(prompts) != len(seeds):
            raise ValueError("give one seed per prompt")
        s = self.settings(preset, sampler, steps, guidance_scale)

        shots: list[Shot] = []
        with self.adapters(lora):
            for i in range(0, len(prompts), self.batch_size):
                chunk_p, chunk_s = prompts[i:i + self.batch_size], seeds[i:i + self.batch_size]
                res = t2i.generate(self.c, chunk_p, chunk_s, sampler=s["sampler"], num_inference_steps=s["steps"],
                                   guidance_scale=s["guidance_scale"], negative_prompt=negative_prompt)
                shots += [Shot(img, p, int(sd), s["sampler"], s["steps"], float(s["guidance_scale"]), lora,
                               negative_prompt, seconds=res.timings["per_image_s"])
                          for img, p, sd in zip(res.images, chunk_p, chunk_s)]
        self.finish(shots, save)
        return shots

    def finish(self, shots: list[Shot], save: str | None) -> None:
        """Token check, safety filter, CLIP score and saving, for images made by any act."""
        if not shots:
            return
        for s, rep in zip(shots, t2i.token_report(self.c, [s.prompt for s in shots])):
            s.tokens, s.truncated = rep["tokens"], rep["truncated"]
        if self.safety is not None:
            for s, flagged in zip(shots, self.safety.flags([s.image for s in shots])):
                if flagged:
                    s.flagged, s.image = True, placeholder(s.image.size)
        if self.scorer is not None:
            keep = [s for s in shots if not s.flagged]
            if keep:
                for s, v in zip(keep, self.scorer.clip_score([s.image for s in keep], [s.prompt for s in keep])):
                    s.clip_score = float(v)
        if save:
            for s in shots:
                self.save(s, save)

    def save(self, shot: Shot, group: str) -> Path:
        folder = self.out_dir / group
        folder.mkdir(parents=True, exist_ok=True)
        shot.path, shot.group = folder / f"{shot_name(shot)}.png", group
        shot.image.save(shot.path)  # lossless, so a regenerated image can be compared exactly
        self.write_record(shot)
        return shot.path

    def write_record(self, shot: Shot) -> None:
        """(Re)write the JSON next to a saved image, e.g. after an act adds a note."""
        if shot.path is None:
            return
        meta = {**shot.record(), "group": shot.group, "model_id": self.c.model_id, "dtype": str(self.c.dtype),
                "lora_weights": repo_path(LORA_WEIGHTS) if shot.lora else None,
                "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "environment": self.env}
        t2i.write_json(shot.path.with_suffix(".json"), meta)

    def annotate(self, shots: Sequence[Shot], notes: Sequence[str]) -> None:
        for s, n in zip(shots, notes):
            s.note = n
            self.write_record(s)

    def warmup(self) -> float:
        """Run one throwaway image so the first live image is not slowed by CUDA start-up,
        then time one `fast` image. Returns seconds per image."""
        s = self.presets["fast"]
        t2i.generate(self.c, ["warm-up"], [0], sampler=s["sampler"], num_inference_steps=4,
                     guidance_scale=s["guidance_scale"])
        res = t2i.generate(self.c, ["warm-up"], [1], sampler=s["sampler"], num_inference_steps=s["steps"],
                           guidance_scale=s["guidance_scale"])
        sec = res.timings["per_image_s"]
        if self.verbose:
            mem = f", peak GPU memory {res.peak_memory_mb:.0f} MiB" if res.peak_memory_mb else ""
            print(f"Ready: {sec:.1f} s per image with the fast preset{mem}")
        return sec

    # -- figures ------------------------------------------------------------

    def figure(self, rows: list[list[Shot | None]], row_labels: Sequence[str] = (), col_labels: Sequence[str] = (),
               title: str | None = None, show_prompt: bool = False, cell: float = 3.0):
        import matplotlib.pyplot as plt

        n_rows, n_cols = len(rows), max(len(r) for r in rows)
        caption_lines = max(s.caption(show_prompt).count("\n") + 1 for row in rows for s in row if s is not None)
        text_lines = caption_lines + (1 if col_labels else 0)
        title_lines = textwrap.fill(title, int((cell * n_cols + (1.9 if row_labels else 0)) * 13)).count("\n") + 1 \
            if title else 0
        fig_w = cell * n_cols + (1.9 if row_labels else 0)
        # square images are ~0.9 * cell wide after padding; size rows to that so no blank band is left over
        fig_h = n_rows * (0.92 * cell + 0.18 * text_lines + 0.15) + 0.25 * title_lines
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)
        for r, row in enumerate(rows):
            for k in range(n_cols):
                ax = axes[r][k]
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                shot = row[k] if k < len(row) else None
                if shot is None:
                    ax.axis("off")
                    continue
                ax.imshow(shot.image)
                head = f"{col_labels[k]}\n" if r == 0 and k < len(col_labels) and col_labels[k] else ""
                ax.set_title(head + shot.caption(show_prompt), fontsize=8)
                if k == 0 and r < len(row_labels):
                    ax.set_ylabel(textwrap.fill(row_labels[r], 22), rotation=0, ha="right", va="center",
                                  fontsize=9, labelpad=10)
        if title:
            fig.suptitle(textwrap.fill(title, int(fig_w * 13)), fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 1 - (0.1 + 0.22 * title_lines) / fig_h) if title else None)
        return fig

    # -- acts ---------------------------------------------------------------

    def try_prompt(self, prompt: str, seeds: int | Sequence[int] = (7,), preset: str = "fast", lora: bool = False,
                   negative_prompt: str = "", save: str = "live", **overrides) -> ActResult:
        """Generate and show. The fallback for audience prompts if the widget panel misbehaves."""
        shots = self.generate(prompt, seeds, preset, lora, negative_prompt, save, **overrides)
        if shots[0].truncated:
            print(f"Note: the prompt has {shots[0].tokens} tokens; CLIP drops everything after 77.")
        fig = self.figure([shots], title=f'"{prompt}"')
        return ActResult({"id": "try_prompt", "prompt": prompt}, shots, fig)

    def anatomy(self, prompt: str, steps: int = 20, guidance_scale: float = 7.5) -> list[tuple[str, str]]:
        """The tensor shapes a prompt passes through, for the walk-through."""
        ids = self.c.tokenizer(prompt).input_ids
        toks = [t.replace("</w>", "") for t in self.c.tokenizer.convert_ids_to_tokens(ids)[1:-1]]
        emb = t2i.encode_prompt(self.c, prompt)
        lat = self.c.unet.config.in_channels
        side = self.c.unet.config.sample_size
        size = side * self.c.vae_scale_factor
        passes = 2 * steps if guidance_scale != 1 else steps
        rows = [
            ("prompt", f'"{prompt}"'),
            ("CLIP tokens", f"{len(ids)} of 77 (with start and end): {' '.join(toks[:14])}{' …' if len(toks) > 14 else ''}"),
            ("token ids", f"[1, 77] (padded with the end token)"),
            ("text embedding c", f"{list(emb.shape)}  per-token CLIP ViT-L/14 hidden states, mean |c| = {emb.float().abs().mean():.3f}"),
            ("starting noise z_T", f"[1, {lat}, {side}, {side}]  one seeded CPU generator per image"),
            ("UNet passes", f"{passes} ({steps} steps x {'2 (uncond + cond, classifier-free guidance)' if guidance_scale != 1 else '1'})"),
            ("cross-attention", f"{len(t2i.cross_attention_layers(self.c.unet))} blocks read c; {'LoRA adapters on these' if self.has_lora else 'no adapters loaded'}"),
            ("VAE decode", f"[1, {lat}, {side}, {side}] / {self.c.latent_scaling} -> [1, 3, {size}, {size}]"),
        ]
        width = max(len(k) for k, _ in rows)
        for k, v in rows:
            print(f"{k:<{width}}  {v}")
        return rows

    def denoise(self, prompt: str, seed: int, steps: int = 30, frames: Sequence[int] = (0, 3, 6, 10, 15, 22),
                guidance_scale: float = 7.5, lora: bool = False, save: str | None = "denoise") -> ActResult:
        """The model's running estimate of the clean image (x0-hat) at chosen steps. DDIM returns
        x0-hat directly, so this act always uses DDIM."""
        import matplotlib.pyplot as plt

        frames = sorted({int(f) for f in frames if 0 <= int(f) < steps})
        with self.adapters(lora):
            res = t2i.generate(self.c, [prompt], [seed], sampler="ddim", num_inference_steps=steps,
                               guidance_scale=guidance_scale, x0_preview_steps=frames)
        shot = Shot(res.images[0], prompt, int(seed), "ddim", steps, float(guidance_scale), lora,
                    seconds=res.timings["per_image_s"])
        self.finish([shot], save)
        noise, _ = t2i.initial_latents(self.c, [seed], res.settings["height"], res.settings["width"])
        panels = [("z_T: seeded noise\n(latent, 3 of 4 channels)", latent_preview(noise))]
        for f in frames:
            img = res.x0_previews[f][0]
            panels.append((f"step {f + 1}/{steps} (t = {res.timesteps[f]})\nprediction of the clean image",
                           placeholder(img.size) if shot.flagged else img))
        panels.append((f"final image\n{shot.caption()}", shot.image))

        fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 3.6))
        for ax, (label, img) in zip(axes, panels):
            ax.imshow(img)
            ax.set_title(label, fontsize=8)
            ax.axis("off")
        fig.suptitle(textwrap.fill(f'Denoising "{prompt}" (seed {seed}, DDIM {steps} steps, w {guidance_scale:g})', 140),
                     fontsize=11)
        fig.tight_layout()
        return ActResult({"id": "denoise", "prompt": prompt}, [shot], fig, {"timings": res.timings})

    def guidance_sweep(self, prompt: str, seed: int, scales: Sequence[float] = (1, 3, 7.5, 15), preset: str = "fast",
                       lora: bool = False, save: str | None = "guidance") -> ActResult:
        shots = []
        for w in scales:
            shots += self.generate(prompt, [seed], preset, lora, save=save, guidance_scale=float(w))
        fig = self.figure([shots], col_labels=[f"guidance w = {w:g}" for w in scales],
                          title=f'Guidance sweep, same seed: "{prompt}"')
        return ActResult({"id": "guidance", "prompt": prompt}, shots, fig)

    def compare_presets(self, prompt: str, seeds: Sequence[int], presets: Sequence[str] = ("base", "fast"),
                        lora: bool = False, save: str | None = "presets") -> ActResult:
        rows = [self.generate(prompt, seeds, p, lora, save=save) for p in presets]
        labels = []
        for p, row in zip(presets, rows):
            s = self.presets[p]
            labels.append(f"{p}: {SAMPLER_LABELS.get(s['sampler'], s['sampler'])}, {s['steps']} steps")
        for row in rows[1:]:
            self.annotate(row, [f"PSNR vs {presets[0]} {t2i.psnr(a.image, b.image):.1f} dB"
                                for a, b in zip(rows[0], row)])
        sec = {p: float(np.mean([s.seconds for s in row])) for p, row in zip(presets, rows)}
        if self.verbose:
            print(" | ".join(f"{p}: {v:.2f} s/image" for p, v in sec.items())
                  + (f" | {presets[-1]} costs {100 * sec[presets[-1]] / sec[presets[0]]:.0f}% of {presets[0]}"
                     if len(presets) > 1 else ""))
        fig = self.figure(rows, row_labels=labels, title=f'Sampler and step budget, same seeds: "{prompt}"')
        return ActResult({"id": "presets", "prompt": prompt}, [s for r in rows for s in r], fig, {"seconds": sec})

    def compare_lora(self, prompt: str, seeds: Sequence[int], preset: str = "base",
                     save: str | None = "lora") -> ActResult:
        off = self.generate(prompt, seeds, preset, lora=False, save=save)
        on = self.generate(prompt, seeds, preset, lora=True, save=save)
        self.annotate(on, [f"PSNR vs base {t2i.psnr(a.image, b.image):.1f} dB" for a, b in zip(off, on)])
        if self.verbose and self.scorer is not None:
            d = [b.clip_score - a.clip_score for a, b in zip(off, on) if a.clip_score is not None and b.clip_score is not None]
            if d:
                print(f"CLIP change with LoRA: {', '.join(f'{x:+.2f}' for x in d)} "
                      f"(Milestone 3, 200 captions: +0.10, not significant)")
        fig = self.figure([off, on], row_labels=["SD 1.5 (base weights)", "SD 1.5 + our COCO LoRA"],
                          title=f'Fine-tuned cross-attention, same seeds: "{prompt}"')
        return ActResult({"id": "lora", "prompt": prompt}, off + on, fig)

    def attention(self, prompt: str, seed: int, words: Sequence[str] | None = None, steps: int = 30,
                  guidance_scale: float = 7.5, lora: bool = False, save: str | None = "attention") -> ActResult:
        import matplotlib.pyplot as plt

        with self.adapters(lora):
            img, tokens, maps = t2i.cross_attention_maps(self.c, prompt, seed, "ddim", steps, guidance_scale, res=16)
        shot = Shot(img, prompt, int(seed), "ddim", steps, float(guidance_scale), lora)
        self.finish([shot], save)

        lowered = [t.lower() for t in tokens]
        if words:
            picks = [(w, lowered.index(w.lower())) for w in words if w.lower() in lowered]
            missing = [w for w in words if w.lower() not in lowered]
            if missing:
                print(f"Not single tokens in this prompt (skipped): {missing}")
        else:
            stop = {"a", "an", "the", "of", "on", "in", "to", "and", "with", "at", "next", "is", ",", "."}
            picks = [(t, i) for i, t in enumerate(tokens) if t.lower() not in stop][:6]

        fig, axes = plt.subplots(1, len(picks) + 1, figsize=(2.7 * (len(picks) + 1), 3.4))
        axes = np.atleast_1d(axes)
        axes[0].imshow(shot.image)
        axes[0].set_title(f"generated image\n{shot.caption()}", fontsize=8)
        for ax, (word, i) in zip(axes[1:], picks):
            ax.imshow(shot.image)
            if not shot.flagged:
                m = maps[i]
                m = (m - m.min()) / (m.max() - m.min() + 1e-8)
                heat = np.asarray(Image.fromarray((m * 255).astype("uint8")).resize(shot.image.size, Image.BICUBIC))
                ax.imshow(heat, cmap="inferno", alpha=0.6)
            ax.set_title(f'"{word}"', fontsize=10)
        for ax in axes:
            ax.axis("off")
        fig.suptitle(textwrap.fill(f'Cross-attention by word (16x16, mean over heads, layers and steps): "{prompt}"', 140),
                     fontsize=11)
        fig.tight_layout()
        return ActResult({"id": "attention", "prompt": prompt}, [shot], fig, {"tokens": tokens})

    def batch(self, items: Sequence[dict], preset: str = "fast", lora: bool = False, cols: int = 3,
              save: str | None = "batch") -> ActResult:
        """Several labeled prompts, each with its own seed (the failure-mode act)."""
        shots = self.generate([it["prompt"] for it in items], [it["seed"] for it in items], preset, lora, save=save)
        self.annotate(shots, [it.get("label", "") for it in items])
        rows = [shots[i:i + cols] for i in range(0, len(shots), cols)]
        fig = self.figure(rows, show_prompt=True, cell=3.2)
        if self.verbose:
            for s, it in zip(shots, items):
                if it.get("check"):
                    print(f"- {it.get('label', s.prompt)}: {it['check']}")
        return ActResult({"id": "batch"}, shots, fig)

    def truncation(self, prompt: str, seed: int, preset: str = "fast", save: str | None = "truncation") -> ActResult:
        """Full prompt vs only what CLIP reads vs the dropped clause moved to the front."""
        tok = self.c.tokenizer
        limit = tok.model_max_length
        ids = tok(prompt).input_ids                           # start + words + end
        kept_ids, dropped_ids = ids[1:limit - 1], ids[limit - 1:-1]
        kept, dropped = tok.decode(kept_ids).strip(), tok.decode(dropped_ids).strip(" ,.")
        if self.verbose:
            print(f"{len(ids)} tokens; CLIP reads {limit} (start + {limit - 2} + end).")
            print(f"Dropped without warning: \"{dropped}\"" if dropped else "Nothing is dropped.")
        variants = [("full prompt", prompt), ("only the first 75 tokens", kept)]
        if dropped:
            variants.append(("dropped clause moved to the front", f"{dropped}, {kept}"))
        # One call per variant: batch position can change fp results in the last bits, and this act
        # shows that the full prompt and its first 75 tokens give exactly the same image
        shots = [self.generate(p, [seed], preset, save=save)[0] for _, p in variants]
        notes = [label for label, _ in variants]
        same_ids = bool(torch.equal(t2i.tokenize(self.c, [prompt]).input_ids, t2i.tokenize(self.c, [kept]).input_ids))
        same = t2i.psnr(shots[0].image, shots[1].image)
        notes[1] += (" = same 77 token ids" if same_ids else " (token ids differ)") + \
            (", identical image" if math.isinf(same) else f", PSNR vs full {same:.1f} dB")
        self.annotate(shots, notes)
        fig = self.figure([shots], title="The 77-token limit: same seed, three versions of one long prompt")
        return ActResult({"id": "truncation"}, shots, fig, {"tokens": len(ids), "dropped": dropped})

    def seed_grid(self, prompts: Sequence[str], seeds: Sequence[int], preset: str = "fast", lora: bool = False,
                  save: str | None = "seed_grid") -> ActResult:
        rows = [self.generate(p, seeds, preset, lora, save=save) for p in prompts]
        fig = self.figure(rows, row_labels=list(prompts),
                          title="Same prompt, several seeds: what does the model default to?")
        return ActResult({"id": "seed_grid"}, [s for r in rows for s in r], fig)

    def run_act(self, act: str | dict, save: str | None = None) -> ActResult:
        """Run one act of demo_prompts.json by id (or pass the act dict)."""
        a = self.acts[act] if isinstance(act, str) else act
        group = save or a["id"]
        kind = a["kind"]
        if kind == "generate":
            shots = self.generate(a["prompt"], a["seeds"], a.get("preset", "fast"), a.get("lora", False), save=group)
            result = ActResult(a, shots, self.figure([shots], title=f'"{a["prompt"]}"'))
        elif kind == "denoise":
            self.anatomy(a["prompt"], a.get("steps", 30))
            result = self.denoise(a["prompt"], a["seed"], a.get("steps", 30), a.get("frames", (0, 3, 6, 10, 15, 22)),
                                  save=group)
        elif kind == "guidance":
            result = self.guidance_sweep(a["prompt"], a["seed"], a["scales"], a.get("preset", "fast"), save=group)
        elif kind == "presets":
            result = self.compare_presets(a["prompt"], a["seeds"], a.get("presets", ("base", "fast")), save=group)
        elif kind == "lora":
            if not self.has_lora:
                print("Skipped: LoRA adapters are not loaded.")
                return ActResult(a, [])
            result = self.compare_lora(a["prompt"], a["seeds"], a.get("preset", "base"), save=group)
        elif kind == "attention":
            result = self.attention(a["prompt"], a["seed"], a.get("words"), save=group)
        elif kind == "batch":
            result = self.batch(a["items"], a.get("preset", "fast"), save=group)
        elif kind == "truncation":
            result = self.truncation(a["prompt"], a["seed"], a.get("preset", "fast"), save=group)
        elif kind == "seed_grid":
            result = self.seed_grid(a["prompts"], a["seeds"], a.get("preset", "fast"), save=group)
        else:
            raise ValueError(f"unknown act kind {kind!r}")
        result.act = a
        return result

    # -- interactive panel --------------------------------------------------

    def panel(self, prompt: str = "", seed: int = 7):
        """A prompt box with the pipeline's main controls, for audience prompts.
        Images go to out_dir/panel/. If widgets do not render, use d.try_prompt(...) instead."""
        import ipywidgets as W
        import matplotlib.pyplot as plt
        from IPython.display import display

        fast = self.presets["fast"]
        box = W.Textarea(value=prompt, placeholder="Type a new prompt, e.g. 'a koala reading a newspaper on a train'",
                         layout=W.Layout(width="98%", height="64px"))
        negative = W.Text(placeholder="optional negative prompt (what to steer away from)",
                          layout=W.Layout(width="98%"))
        preset = W.ToggleButtons(options=list(self.presets), value="fast", description="preset")
        sampler = W.Dropdown(options=list(t2i.SAMPLERS), value=fast["sampler"], description="sampler")
        steps = W.IntSlider(value=fast["steps"], min=5, max=100, step=1, description="steps")
        guidance = W.FloatSlider(value=fast["guidance_scale"], min=0, max=20, step=0.5, description="guidance w")
        seed_box = W.IntText(value=seed, description="seed")
        count = W.IntSlider(value=2, min=1, max=4, description="images")
        use_lora = W.Checkbox(value=False, description="our COCO LoRA", disabled=not self.has_lora)
        go = W.Button(description="Generate", button_style="primary", icon="play")
        reroll = W.Button(description="New seed", icon="refresh")
        out = W.Output()

        def on_preset(change):
            s = self.presets[change["new"]]
            sampler.value, steps.value, guidance.value = s["sampler"], s["steps"], s["guidance_scale"]

        def on_reroll(_):
            seed_box.value = int(np.random.default_rng().integers(0, 2**31 - 1))

        def on_go(_):
            text = box.value.strip()
            go.disabled, go.description = True, "Generating…"
            with out:
                out.clear_output(wait=True)
                try:
                    if not text:
                        print("Type a prompt first.")
                        return
                    shots = self.generate(text, [seed_box.value + k for k in range(count.value)], preset.value,
                                          use_lora.value, negative.value.strip(), save="panel", sampler=sampler.value,
                                          steps=steps.value, guidance_scale=guidance.value)
                    if shots[0].truncated:
                        print(f"Note: {shots[0].tokens} tokens; CLIP drops everything after 77.")
                    self.figure([shots], title=f'"{text}"' + (f"  (negative: {negative.value.strip()})"
                                                              if negative.value.strip() else ""))
                    plt.show()
                    print("Saved:", ", ".join(s.path.name for s in shots if s.path))
                except Exception as err:  # keep the panel alive during a live demo
                    print(f"{type(err).__name__}: {err}")
                finally:
                    go.disabled, go.description = False, "Generate"

        preset.observe(on_preset, names="value")
        reroll.on_click(on_reroll)
        go.on_click(on_go)
        controls = W.VBox([
            box, negative, preset,
            W.HBox([sampler, steps]), W.HBox([guidance, seed_box]), W.HBox([count, use_lora]),
            W.HBox([go, reroll]),
        ])
        display(W.VBox([controls, out]))


# ---------------------------------------------------------------------------
# Command line: pre-render the demo (backup assets) or one prompt
# ---------------------------------------------------------------------------

def read_records(out_dir: Path, script: dict) -> dict[str, list[dict]]:
    """Each rendered act's image records, in figure order (from <act>/records.jsonl)."""
    out = {}
    for act in script["acts"]:
        path = out_dir / act["id"] / "records.jsonl"
        if path.exists():
            out[act["id"]] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return out


def write_index(out_dir: Path, script: dict, records: dict[str, list[dict]]) -> Path:
    """index.md: every act's figure, talking point and per-image settings, for slides and the gallery."""
    envs = {(r["environment"].get("gpu"), r["environment"].get("torch")) for recs in records.values() for r in recs}
    rendered_on = "; ".join(f"{gpu or 'CPU'}, torch {torch_v}" for gpu, torch_v in sorted(envs, key=str))
    lines = ["# Milestone 4 demo: pre-rendered results", "",
             "Generated by `python demo.py render` from `demo_prompts.json`. Every image has a JSON file next to it "
             "with its prompt, seed, sampler, steps, guidance scale, LoRA flag, CLIP ViT-B/32 score, timing and "
             "package versions. CLIP reference values (Milestone 3, 200 held-out captions): generated base "
             f"{CLIP_REFERENCE['generated (base)']}, real COCO photos {CLIP_REFERENCE['real COCO photos']}.", "",
             f"Rendered on: {rendered_on} (fp16). Seconds per image depend on this GPU.", ""]
    for act in script["acts"]:
        recs = records.get(act["id"])
        if recs is None:
            continue
        lines += [f"## {act['id']}: {act['title']}", "", act.get("talking_point", ""), "",
                  f"![{act['title']}]({act['id']}.png)", "",
                  "| Image | Prompt | Seed | Sampler | Steps | w | LoRA | CLIP | s/img | Note |",
                  "|---|---|---:|---|---:|---:|---|---:|---:|---|"]
        for r in recs:
            clip = ("blocked" if r["safety_flagged"] else
                    f"{r['clip_score_b32']:.2f}" if r["clip_score_b32"] is not None else "")
            sec = f"{r['seconds_per_image']:.2f}" if r["seconds_per_image"] is not None else ""
            prompt = r["prompt"].replace("|", "\\|")
            lines.append(f"| [{r['image']}]({act['id']}/{r['image']}) | {prompt} | {r['seed']} | {r['sampler']} "
                         f"| {r['steps']} | {r['guidance_scale']:g} | {'yes' if r['lora'] else 'no'} | {clip} | {sec} "
                         f"| {r['note']} |")
        lines.append("")
    path = out_dir / "index.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def render(acts: Sequence[str] | None, out_dir: Path, core_only: bool, **demo_kwargs) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    script = load_script()
    chosen = [a for a in script["acts"] if (not acts or a["id"] in acts) and (not core_only or a.get("core"))]
    unknown = set(acts or []) - {a["id"] for a in script["acts"]}
    if unknown:
        raise SystemExit(f"unknown act ids: {sorted(unknown)}")
    d = Demo(out_dir=out_dir, **demo_kwargs)
    d.warmup()
    for a in chosen:
        print(f"\n== {a['id']}: {a['title']}")
        folder = out_dir / a["id"]
        # Remove images from an earlier version of the act. Files, not the folder: synced folders
        # (OneDrive, Dropbox) often refuse to delete a directory they are watching.
        for old in folder.glob("*") if folder.exists() else []:
            try:
                old.unlink()
            except OSError as err:
                print(f"   could not remove {old.name} ({err}); it will not be listed in index.md")
        t0 = time.perf_counter()
        r = d.run_act(a)
        if r.fig is not None:
            r.fig.savefig(out_dir / f"{a['id']}.png", dpi=110, bbox_inches="tight")
            plt.close(r.fig)
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "records.jsonl", "w", encoding="utf-8") as f:
            for s in r.shots:
                if s.path is not None:
                    f.write(json.dumps(t2i.read_json(s.path.with_suffix(".json")), default=str) + "\n")
        print(f"   {len(r.shots)} images in {time.perf_counter() - t0:.0f} s")

    # Index and manifest cover every rendered act, not just the ones run this time
    records = read_records(out_dir, script)
    with open(out_dir / "manifest.jsonl", "w", encoding="utf-8") as f:  # act order, figure order within an act
        for recs in records.values():
            for rec in recs:
                f.write(json.dumps(rec, default=str) + "\n")
    print(f"\nWrote {write_index(out_dir, script, records)} and {out_dir / 'manifest.jsonl'}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Milestone 4 demo of the IE7615 Group 3 text-to-image pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--no-lora", action="store_true", help="do not load the Milestone 3 LoRA adapter")
        p.add_argument("--no-safety", action="store_true", help="skip the Stable Diffusion safety checker")
        p.add_argument("--no-score", action="store_true", help="skip CLIP ViT-B/32 scoring")
        p.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")

    p_render = sub.add_parser("render", help="pre-render the acts in demo_prompts.json")
    p_render.add_argument("--acts", nargs="*", help="act ids (default: all)")
    p_render.add_argument("--core-only", action="store_true", help="only the acts marked core")
    p_render.add_argument("--out", type=Path, default=OUT_DIR / "demo")
    common(p_render)

    p_gen = sub.add_parser("generate", help="generate one prompt")
    p_gen.add_argument("prompt")
    p_gen.add_argument("--seeds", type=int, nargs="+", default=[7])
    p_gen.add_argument("--preset", default="fast")
    p_gen.add_argument("--sampler", choices=list(t2i.SAMPLERS))
    p_gen.add_argument("--steps", type=int)
    p_gen.add_argument("--guidance", type=float)
    p_gen.add_argument("--negative", default="")
    p_gen.add_argument("--lora", action="store_true", help="turn the LoRA adapter on")
    p_gen.add_argument("--out", type=Path, default=OUT_DIR / "cli")
    common(p_gen)

    sub.add_parser("list", help="list the acts in demo_prompts.json")
    args = parser.parse_args(argv)

    if args.cmd == "list":
        for a in load_script()["acts"]:
            print(f"{a['id']:<16} {'core' if a.get('core') else 'extra':<6} {a['kind']:<11} {a['title']}")
        return

    kwargs = dict(device=args.device, lora=not args.no_lora, safety=not args.no_safety, score=not args.no_score)
    if args.cmd == "render":
        args.out.mkdir(parents=True, exist_ok=True)
        render(args.acts, args.out, args.core_only, **kwargs)
    else:
        d = Demo(out_dir=args.out, **kwargs)
        shots = d.generate(args.prompt, args.seeds, args.preset, args.lora, args.negative, save="images",
                           sampler=args.sampler, steps=args.steps, guidance_scale=args.guidance)
        for s in shots:
            print(f"{s.path}  |  {s.caption().replace(chr(10), ' | ')}")


if __name__ == "__main__":
    main()
