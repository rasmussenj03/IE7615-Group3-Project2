"""Browser demo of the Group 3 text-to-image pipeline (Gradio).

Pick a model (pretrained SD 1.5, SD 1.5 + our COCO LoRA, or both side by side on the same seeds),
type a prompt, and generate. It runs the same code as demo.ipynb: `Demo` from demo.py, which wraps
the Milestone 2 pipeline (t2i.py), the Milestone 3 LoRA adapter, the SD safety checker and CLIP
ViT-B/32 scoring. Every image is saved to outputs/browser/ with a JSON record of its settings.

    python app.py                 # http://127.0.0.1:7860 on this machine
    python app.py --share         # also a temporary public gradio.live link (e.g. from Colab)
    python app.py --port 7861 --no-safety

In a notebook that already has a Demo loaded: `import app; app.build(d).launch()`.
"""

from __future__ import annotations

import argparse
import html
import random

import gradio as gr

import demo
from demo import SAMPLER_LABELS, Demo, t2i

MODELS = {
    "SD 1.5 (pretrained)": "base",
    "SD 1.5 + our COCO LoRA (Milestone 3)": "lora",
    "Compare both, same seeds": "both",
}
MODEL_NOTES = {
    "base": "Stable Diffusion 1.5 weights, wired by hand in `t2i.py` (Milestone 2).",
    "lora": "Rank-8 LoRA on the 16 cross-attention blocks, trained on 2,400 images of our COCO subset (Milestone 3). "
            "On 200 held-out captions it changed CLIP by +0.10 (not significant).",
    "both": "Each seed is generated twice from the same starting noise: pretrained weights, then with the LoRA. "
            "Differences come only from the fine-tuned cross-attention.",
}
TABLE_HEADERS = ["model", "seed", "sampler", "steps", "guidance", "CLIP B/32", "s / image", "saved as"]


def example_prompts(script: dict) -> list[str]:
    prompts = []
    for act in script["acts"]:
        if "prompt" in act and len(act["prompt"]) < 120:
            prompts.append(act["prompt"])
        prompts += [it["prompt"] for it in act.get("items", [])]
        prompts += act.get("prompts", [])
    return list(dict.fromkeys(prompts))  # unique, in script order


def build(d: Demo, max_images: int = 4) -> gr.Blocks:
    fast = d.presets["fast"]
    sampler_choices = [(SAMPLER_LABELS.get(k, k), k) for k in t2i.SAMPLERS]
    model_choices = [m for m, key in MODELS.items() if d.has_lora or key == "base"]
    env = d.env
    device = env.get("gpu") or d.c.device

    def apply_preset(name):
        s = d.presets[name]
        return s["sampler"], s["steps"], s["guidance_scale"]

    def new_seed():
        return random.randint(0, 2**31 - 1)

    def run(prompt, negative, model, preset, sampler, steps, guidance, seed, count, progress=gr.Progress()):
        prompt, negative = (prompt or "").strip(), (negative or "").strip()
        if not prompt:
            raise gr.Error("Type a prompt first.")
        key = MODELS[model]
        if key != "base" and not d.has_lora:
            raise gr.Error("The LoRA weights are not loaded on this server.")
        seeds = [int(seed) + k for k in range(int(count))]
        variants = [False, True] if key == "both" else [key == "lora"]

        results = {}
        for i, use_lora in enumerate(variants):
            progress(i / len(variants), desc=f"Generating with {'LoRA' if use_lora else 'pretrained SD 1.5'}")
            results[use_lora] = d.generate(prompt, seeds, preset, use_lora, negative, save="browser",
                                           sampler=sampler, steps=int(steps), guidance_scale=float(guidance))
        if key == "both":  # base and LoRA of the same seed next to each other
            for a, b in zip(results[False], results[True]):
                d.annotate([b], [f"PSNR vs pretrained {t2i.psnr(a.image, b.image):.1f} dB"])
            shots = [s for pair in zip(results[False], results[True]) for s in pair]
        else:
            shots = results[variants[0]]

        gallery, rows = [], []
        for s in shots:
            name = "SD 1.5 + LoRA" if s.lora else "SD 1.5"
            score = "blocked by safety checker" if s.flagged else f"CLIP {s.clip_score:.1f}"
            gallery.append((s.image, f"{name} · seed {s.seed} · {score}" + (f" · {s.note}" if s.note else "")))
            # all text: Gradio 6.17's Dataframe leaves integer cells blank in a mixed-type row
            rows.append([name, str(s.seed), SAMPLER_LABELS.get(s.sampler, s.sampler), str(s.steps),
                         f"{s.guidance_scale:g}", "blocked" if s.clip_score is None else f"{s.clip_score:.2f}",
                         f"{s.seconds:.2f}" if s.seconds is not None else "", s.path.name if s.path else ""])

        notes = [f"**{len(shots)} image(s)** on {html.escape(str(device))} · "
                 f"{SAMPLER_LABELS.get(sampler, sampler)}, {int(steps)} steps, guidance {float(guidance):g}"]
        if shots[0].truncated:
            notes.append(f"⚠️ The prompt has {shots[0].tokens} CLIP tokens; everything after 77 is ignored.")
        flagged = sum(s.flagged for s in shots)
        if flagged:
            notes.append(f"⚠️ {flagged} image(s) were blocked by the safety checker and replaced with a gray placeholder.")
        notes.append(f"CLIP ViT-B/32 reference (Milestone 3): our generated images average "
                     f"{demo.CLIP_REFERENCE['generated (base)']}, real COCO photos "
                     f"{demo.CLIP_REFERENCE['real COCO photos']}. A high score means the concepts are present, "
                     "not that counts, colors or positions are right.")
        return gallery, "\n\n".join(notes), rows

    with gr.Blocks(title="Group 3 text-to-image demo") as app:
        gr.Markdown(
            "# Group 3 text-to-image pipeline\n"
            "Stable Diffusion 1.5 wired by hand (Milestone 2) with our COCO cross-attention LoRA (Milestone 3). "
            f"Running on **{html.escape(str(device))}** · safety checker **{'on' if d.safety else 'off'}** · "
            f"images saved to `{demo.repo_path(d.out_dir / 'browser')}`")
        with gr.Row():
            with gr.Column(scale=2, min_width=320):
                prompt = gr.Textbox(label="Prompt", lines=3, placeholder="A koala reading a newspaper on a train, watercolor")
                negative = gr.Textbox(label="Negative prompt (optional)", placeholder="what to steer away from, e.g. blurry")
                model = gr.Radio(model_choices, value=model_choices[0], label="Model")
                model_note = gr.Markdown(MODEL_NOTES["base"])
                preset = gr.Radio(list(d.presets), value="fast", label="Preset",
                                  info="fast: DPM++ 2M Karras, 20 steps · base: DDIM, 50 steps (Milestone 2 baseline)")
                with gr.Accordion("Sampler settings", open=False):
                    sampler = gr.Dropdown(sampler_choices, value=fast["sampler"], label="Sampler")
                    steps = gr.Slider(5, 100, value=fast["steps"], step=1, label="Steps")
                    guidance = gr.Slider(0, 20, value=fast["guidance_scale"], step=0.5, label="Guidance scale w",
                                         info="1 = no guidance; 3 to 7.5 is the useful range")
                with gr.Row():
                    seed = gr.Number(value=7, precision=0, label="Seed", minimum=0)
                    count = gr.Slider(1, max_images, value=2, step=1, label="Images (seeds seed, seed+1, ...)")
                with gr.Row():
                    dice = gr.Button("🎲 New seed")
                    go = gr.Button("Generate", variant="primary")
                # A dropdown, not gr.Examples: Examples throws front-end errors in Gradio 6.17 and is long
                examples = gr.Dropdown(example_prompts(d.script), value=None, label="Or load a prompt from the live demo")
            with gr.Column(scale=3):
                gallery = gr.Gallery(label="Results", columns=2, object_fit="contain", height="auto",
                                     preview=False)
                info = gr.Markdown()
                table = gr.Dataframe(headers=TABLE_HEADERS, label="Settings of each image (all saved with a JSON record)",
                                     interactive=False, wrap=True)

        model.change(lambda m: MODEL_NOTES[MODELS[m]], model, model_note)
        preset.change(apply_preset, preset, [sampler, steps, guidance])
        dice.click(new_seed, None, seed)
        examples.change(lambda p, current: p or current, [examples, prompt], prompt)
        inputs = [prompt, negative, model, preset, sampler, steps, guidance, seed, count]
        go.click(run, inputs, [gallery, info, table])
        prompt.submit(run, inputs, [gallery, info, table])
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept other machines on your network")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="create a temporary public gradio.live link")
    parser.add_argument("--no-lora", action="store_true")
    parser.add_argument("--no-safety", action="store_true", help="not recommended for anything others can reach")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    d = Demo(device=args.device, lora=not args.no_lora, safety=not args.no_safety, score=True)
    d.warmup()
    app = build(d)
    app.queue(default_concurrency_limit=1)  # one GPU job at a time; others wait in line
    app.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
