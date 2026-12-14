# Milestone 4: Live demo

The demo runs our own pipeline on new prompts: the hand-wired Stable Diffusion 1.5 loop from Milestone 2 (`t2i.py`), the cross-attention LoRA fine-tuned in Milestone 3, and CLIP ViT-B/32 from Milestone 1 as an independent alignment score.

| File | What it is |
|---|---|
| `demo.ipynb` | The notebook that drives the live Module 14 demo: nine short acts plus an interactive prompt panel for audience prompts |
| `app.py` | Browser demo (Gradio): choose the model and type a prompt in a web page |
| `gallery/` | **Results gallery deliverable:** 25 labeled, captioned prompt → image examples in four sections (successes, partial successes, failures, edge cases), as [a Markdown page](gallery/README.md) and [a PDF](gallery/gallery.pdf) |
| `gallery.json`, `gallery.py` | The gallery's selection and captions, and the script that builds `gallery/` from them |
| `demo.py` | The demo module (`Demo` class) and a command-line renderer. The notebook, the browser app and the CLI all use it |
| `demo_prompts.json` | Every scripted prompt, seed and setting, with the talking point for each act. None of the prompts is a COCO caption |
| `outputs/demo/` | Pre-rendered backup figures and images from `python demo.py render` (`index.md` lists every image with its settings) |
| `outputs/live/` | Images made while the notebook runs, one folder per act, each with a JSON record |

## The acts

| # | Act | What it shows | Evidence it connects to |
|---|---|---|---|
| 1 | One new prompt, end to end | Four seeds of one prompt with the `fast` preset | |
| 2 | Inside the loop | Tensor shapes from prompt to image, then the model's clean-image estimate (x0-hat) at six steps, starting from the seeded noise | Milestone 2 integration |
| 3 | The guidance dial | Same seed at w = 1, 3, 7.5, 15 | Milestone 3 Task 3 (guidance vs alignment and diversity) |
| 4 | Same quality, less compute | DDIM 50 (`base`) vs DPM++ 2M Karras 20 (`fast`), same noise, measured seconds per image and PSNR | Milestone 3 Task 4 (`fast` matches `base` at 42% of the cost) |
| 5 | Base vs LoRA | Adapters off and on, same seeds | Milestone 3 Task 4 (no significant CLIP gain) |
| 6 | Where each word lands | Cross-attention maps for the nouns and color words | Milestone 2 cross-attention maps |
| 7 | Characteristic failures | Count, color binding (and the swapped prompt), negation, text, spatial relation | Milestone 3 Task 2 (CLIP misses these errors) |
| 8 | The 77-token limit *(extra)* | A long prompt, its first 75 tokens (identical image), and the dropped clause moved to the front | |
| 9 | Representation probe *(extra)* | Occupation prompts across seeds; who the model defaults to | Report: ethical considerations |
| | Your prompt | Interactive panel: prompt, negative prompt, preset, sampler, steps, guidance, seed, LoRA | |

Presets (`demo_prompts.json`): **fast** = DPM++ 2M Karras, 20 steps, w 7.5 (the default); **base** = DDIM, 50 steps, w 7.5 (the Milestone 2 baseline).

## Running the demo

Use a CUDA GPU. A Colab T4 takes about 3 s per image with `fast`; the seven core acts make 26 images.

**Colab:** open `Milestone 4/demo.ipynb`, choose a GPU runtime, and run the two setup cells. The first cell clones the repository (add a `GITHUB_TOKEN` Colab secret while the repo is private) and installs `requirements.txt`. Then run the acts in order.

**Local Jupyter:** follow the setup in the top-level README, then open `Milestone 4/demo.ipynb` with the `ie7615-project2` kernel.

**Local setup on Windows with an NVIDIA GPU.** On Windows, `pip install torch` from PyPI installs a CPU-only build, and the demo then takes minutes per image. Install the CUDA build of the pinned torch first, then the rest of the requirements. Use Python 3.12 (the pinned `numpy==2.0.2` has no Python 3.13 wheels), and keep the environment outside OneDrive, since it is about 5 GB. Run these from the repo root; they call the environment's Python by its path, so no activation is needed (Windows PowerShell blocks `Activate.ps1` by default):

```powershell
uv venv --python 3.12 "$HOME\venvs\ie7615"
uv pip install --python "$HOME\venvs\ie7615\Scripts\python.exe" torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$HOME\venvs\ie7615\Scripts\python.exe" -r requirements.txt
& "$HOME\venvs\ie7615\Scripts\python.exe" -c "import torch; print(torch.cuda.is_available())"   # must print True
& "$HOME\venvs\ie7615\Scripts\python.exe" "Milestone 4\app.py"
```

To activate the environment instead, first allow scripts for the current window only: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`. (With plain pip: `python -m venv ...`, then `pip install` with the same arguments.) The demo was tested end to end with exactly these versions, installed from `requirements.txt` into a fresh environment. The browser app's code path (generation, LoRA, safety checker, CLIP scoring, the Gradio page) was also checked with newer releases (transformers 5.27, diffusers 0.43, peft 0.22, gradio 6.33) on small test models, but only the pinned set has been run with the full SD 1.5 weights and reproduces the committed images.

The first run downloads SD 1.5 (about 4 GB), the SD safety checker (about 1.2 GB) and CLIP ViT-B/32 (about 600 MB) into the Hugging Face cache. The LoRA weights are already in the repository.

## Results gallery

`gallery/` holds the curated gallery: 25 prompt → image examples (51 images) chosen from the Milestone 2 sweeps, the Milestone 3 evaluation set and the demo renders, in four sections: strong successes, partial successes, characteristic failures and edge cases. Each example shows the prompt, the model, sampler, steps, guidance scale and seed, the CLIP ViT-B/32 score of every image, a caption, and the path of the original image. It comes in two forms built from the same source: [gallery/README.md](gallery/README.md), which renders on GitHub, and [gallery/gallery.pdf](gallery/gallery.pdf).

To change the gallery, edit `gallery.json`: each example lists its section, title, caption and image paths, with an optional label for each image. Then rebuild:

```bash
python "Milestone 4/gallery.py"              # about 20 s; computes CLIP for images that do not store a score
python "Milestone 4/gallery.py" --no-score   # skip scoring (no torch or model download needed)
```

The prompt and settings come from the JSON record next to each image, so the labels cannot drift from what was generated. `gallery/images/` holds JPEG copies of the selected images; the lossless originals stay in their milestone folders. `gallery/entries.jsonl` lists every example with its resolved settings and scores, for use in the report.

## Browser demo

`app.py` serves the same pipeline as a web page. The user chooses:

- **Model:** SD 1.5 (pretrained), SD 1.5 + our COCO LoRA (Milestone 3), or *Compare both*: each seed is generated with both models from the same starting noise and shown side by side, with the PSNR between the pair.
- **Prompt** and an optional negative prompt, or a prompt from the live demo script (dropdown).
- **Preset** (`fast` / `base`), and under *Sampler settings* any of the seven samplers in `t2i.py`, the step count and the guidance scale.
- **Seed** and the number of images (seeds `seed`, `seed + 1`, …).

Each result shows its CLIP ViT-B/32 score and settings, and is saved to `outputs/live/browser/` with a JSON record. The safety checker is on by default, and requests run one at a time on the GPU.

```bash
cd "Milestone 4"
python app.py                 # open http://127.0.0.1:7860
python app.py --share         # also a temporary public gradio.live link
python app.py --host 0.0.0.0  # reachable from other machines on your network
```

From `demo.ipynb`, the cell under "The same demo in a browser" opens the app with the pipeline the notebook already loaded; in Colab it prints a public link. A `--share` link lets anyone who has it run prompts on your GPU until you stop the app, so share it only for the session and keep the safety checker on.

Gradio is pinned to 6.15.1 together with `huggingface-hub==0.36.2`. Gradio 6.16 and later need Starlette 1.x, which conflicts with FiftyOne 1.16 (Milestone 1), and the newest releases also install huggingface-hub 2.x, which breaks the pinned transformers 4.57.

## Pre-rendering the backup and reproducing the demo images

```bash
cd "Milestone 4"
python demo.py list                                   # the acts
python demo.py render                                 # every act -> outputs/demo/ (figures, images, JSON, index.md)
python demo.py render --acts 03_guidance 07_failures  # some acts
python demo.py render --core-only
python demo.py generate "a koala reading a newspaper on a train" --seeds 1 2 3 --preset fast
python demo.py generate "a koala reading a newspaper on a train" --seeds 1 --preset base --lora
```

`render` writes one figure per act (`outputs/demo/<act>.png`), every image with its JSON record (`outputs/demo/<act>/`, with `records.jsonl` in figure order), `manifest.jsonl` and `index.md`. Rendering a subset of acts replaces only those acts; the index and manifest still cover every rendered act. If the GPU or the network fails during the live demo, `show_backup("<act id>")` in the notebook shows the pre-rendered figure.

**The committed backup** (`outputs/demo/`, 37 images, about 23 MB) was rendered with the real SD 1.5 weights on an NVIDIA RTX 5070 Laptop GPU (12 GB), torch 2.8.0+cu128, fp16:

| Measurement | Value |
|---|---|
| Model load (from the Hugging Face cache) | 12 to 18 s (about 2 min including the first download) |
| `fast` preset (DPM++ 2M Karras, 20 steps) | about 1.8 s per image |
| `base` preset (DDIM, 50 steps) | about 4.5 s per image (`fast` = 42% of `base`, the ratio Milestone 3 measured on a T4) |
| Peak GPU memory | 3.8 GB |
| All nine acts | about 2 minutes |

Rendering all acts twice gave the same images and CLIP scores. On a different GPU (for example a Colab T4), fp16 arithmetic can change fine details, so the talking points describe the backup render and say so.

Images are reproducible from their JSON record: prompt, seed, sampler, steps, guidance scale and LoRA flag. Each image starts from its own seeded CPU generator, so batch size does not change the result. Use the same torch version (`requirements.txt` pins 2.8.0); fp16 results can differ slightly between GPU models. The last cell of the notebook regenerates the most recent image and compares it with the saved file.

## Safety and responsible use

`t2i.load_components` loads only the four generation components. For live prompts from an audience, the demo also loads the Stable Diffusion safety checker that ships with SD 1.5. Any image it flags is replaced with a gray placeholder before it is shown or saved, and its record notes the block. The checker is a coarse filter with known false positives and false negatives, so it lowers the risk of an unwanted image on a shared screen; it does not make arbitrary prompts safe. Turn it off only for offline analysis (`Demo(safety=False)`, `--no-safety`).

Act 9 is an illustration, not a measurement: four seeds per prompt show a default, they do not estimate its rate.
