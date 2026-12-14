"""Build the Milestone 4 results gallery from gallery.json.

Each example in gallery.json names one or more images that already exist in the repo, plus a
section, a title and a caption. The prompt and settings (model, sampler, steps, guidance scale,
seed, noise schedule) are read from the JSON record saved next to every image, so the labels
always match what was actually generated. CLIP ViT-B/32 scores come from the record when it has
one (Milestone 4) and are computed otherwise (Milestones 2 and 3; same scorer, same numbers).

Writes:
  gallery/README.md      the curated gallery as a Markdown page (renders on GitHub)
  gallery/gallery.pdf    the same gallery as a PDF
  gallery/images/        JPEG copies of the selected images (the lossless originals stay where they are)
  gallery/entries.jsonl  one resolved record per example: prompts, settings, scores, source paths

Usage (from the repo root or from Milestone 4):
  python "Milestone 4/gallery.py"              # build everything
  python "Milestone 4/gallery.py" --no-score   # skip CLIP scoring for images without a stored score
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SPEC = HERE / "gallery.json"
OUT = HERE / "gallery"

SAMPLER_LABELS = {"ddpm": "DDPM", "ddim": "DDIM", "pndm": "PNDM", "euler": "Euler", "euler_a": "Euler a",
                  "dpmpp_2m": "DPM++ 2M", "dpmpp_2m_karras": "DPM++ 2M Karras"}
DEFAULT_SCHEDULE = "scaled_linear (trained)"
SETTING_KEYS = ("model", "sampler", "guidance", "seed", "schedule")


# ----------------------------------------------------------------------------- records

@dataclass
class Panel:
    path: Path
    label: str
    prompt: str
    negative: str
    model: str
    sampler: str
    guidance: str
    seed: str
    schedule: str
    clip: float | None

    @property
    def source(self) -> str:
        return self.path.relative_to(REPO).as_posix()


def read_panel(item: dict) -> Panel:
    path = (REPO / item["path"]).resolve()
    rec = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    settings = rec.get("settings") or {}
    lora = rec["lora"] if "lora" in rec else rec.get("model_variant") == "lora"
    overrides = rec.get("scheduler_overrides") or settings.get("scheduler_overrides") or {}
    schedule = (rec.get("variant") or json.dumps(overrides)) if overrides else DEFAULT_SCHEDULE
    sampler = rec.get("sampler") or settings["sampler"]
    steps = rec.get("steps") or settings["num_inference_steps"]
    guidance = rec.get("guidance_scale", settings.get("guidance_scale"))
    return Panel(path=path, label=item.get("label", ""), prompt=rec["prompt"],
                 negative=rec.get("negative_prompt") or settings.get("negative_prompt") or "",
                 model="SD 1.5 + our COCO LoRA" if lora else "SD 1.5 (pretrained)",
                 sampler=f"{SAMPLER_LABELS.get(sampler, sampler)}, {steps} steps",
                 guidance=f"guidance {guidance:g}", seed=f"seed {rec['seed']}", schedule=schedule,
                 clip=rec.get("clip_score_b32"))


def score_missing(panels: list[Panel]) -> None:
    todo = [p for p in panels if p.clip is None]
    if not todo:
        return
    sys.path.insert(0, str(REPO / "Milestone 2"))
    import torch
    import t2i
    scorer = t2i.ClipScorer(device="cuda" if torch.cuda.is_available() else "cpu")
    images = [Image.open(p.path).convert("RGB") for p in todo]
    for p, s in zip(todo, scorer.clip_score(images, [p.prompt for p in todo])):
        p.clip = float(s)
    print(f"scored {len(todo)} images with CLIP ViT-B/32")


@dataclass
class Entry:
    number: int
    section: str
    title: str
    caption: str
    panels: list[Panel]
    markdown_note: str = ""                         # shown after the caption on the Markdown page only
    common: dict = field(default_factory=dict)      # settings shared by every panel
    varying: list = field(default_factory=list)     # setting keys that differ between panels

    def __post_init__(self):
        show_schedule = any(p.schedule != DEFAULT_SCHEDULE for p in self.panels)
        for key in SETTING_KEYS:
            if key == "schedule" and not show_schedule:
                continue
            values = {getattr(p, key) for p in self.panels}
            if len(values) == 1:
                self.common[key] = values.pop()
            else:
                self.varying.append(key)

    @property
    def prompts(self) -> list[tuple[str, str]]:
        """Distinct (prompt, negative prompt) pairs, in panel order."""
        return list(dict.fromkeys((p.prompt, p.negative) for p in self.panels))

    @property
    def same_prompt(self) -> bool:
        return len(self.prompts) == 1

    def prompt_text(self) -> str:
        def one(prompt, negative):
            return f'"{prompt}"' + (f' (negative: "{negative}")' if negative else "")
        if self.same_prompt:
            return "Prompt: " + one(*self.prompts[0])
        return "Prompts: " + "   ".join(f"({i}) {one(*pn)}" for i, pn in enumerate(self.prompts, start=1))

    def sources_text(self) -> str:
        """Source files grouped by folder, so multi-image examples stay short."""
        groups: dict[str, list[str]] = {}
        for p in self.panels:
            folder, name = p.source.rsplit("/", 1)
            groups.setdefault(folder, []).append(name)
        return "; ".join(f"{folder}/ " + ", ".join(names) for folder, names in groups.items())

    def settings_line(self) -> str:
        parts = [self.common[k] for k in SETTING_KEYS if k in self.common]
        if "schedule" in self.common:
            parts[-1] = f"noise schedule {parts[-1]}"
        return " · ".join(parts)

    def panel_label(self, p: Panel) -> str:
        bits = [] if self.same_prompt else [f"({self.prompts.index((p.prompt, p.negative)) + 1})"]
        bits += [p.label] if p.label else []
        bits += [getattr(p, k) for k in self.varying if not (k == "model" and p.label)]
        bits.append(f"CLIP {p.clip:.1f}" if p.clip is not None else "CLIP -")
        return " · ".join(bits)

    def record(self) -> dict:
        return {"number": self.number, "section": self.section, "title": self.title, "caption": self.caption,
                "images": [{"source": p.source, "gallery_image": image_name(self, i), "label": self.panel_label(p),
                            "prompt": p.prompt, "negative_prompt": p.negative, "model": p.model, "sampler": p.sampler,
                            "guidance": p.guidance, "seed": p.seed, "schedule": p.schedule,
                            "clip_score_b32": None if p.clip is None else round(p.clip, 2)}
                           for i, p in enumerate(self.panels)]}


def image_name(entry: Entry, i: int) -> str:
    return f"{entry.number:02d}_{i + 1}.jpg"


def load_entries(spec: dict) -> list[Entry]:
    sections = [s["id"] for s in spec["sections"]]
    raw = sorted(spec["entries"], key=lambda e: sections.index(e["section"]))   # stable within a section
    return [Entry(n, e["section"], e["title"], e["caption"], [read_panel(i) for i in e["images"]],
                  e.get("markdown_note", ""))
            for n, e in enumerate(raw, start=1)]


# ----------------------------------------------------------------------------- Markdown

def md_link(source: str) -> str:
    return f"[{source.rsplit('/', 1)[-1]}](../../{quote(source)})"


def write_markdown(spec: dict, entries: list[Entry]) -> None:
    lines = [f"# {spec['title']}", "", spec["intro"], "", spec["reading_notes"], "",
             "Rebuild this page, the PDF and `images/` with `python \"Milestone 4/gallery.py\"` "
             "after editing `Milestone 4/gallery.json`. A PDF copy is in [gallery.pdf](gallery.pdf).", "",
             "| Section | Examples |", "|---|---|"]
    for s in spec["sections"]:
        mine = [e for e in entries if e.section == s["id"]]
        anchor = s["title"].lower().replace(" ", "-")
        lines.append(f"| [{s['title']}](#{anchor}) | " + "<br>".join(f"{e.number}. {e.title}" for e in mine) + " |")
    for s in spec["sections"]:
        lines += ["", f"## {s['title']}", "", s["blurb"]]
        for e in [e for e in entries if e.section == s["id"]]:
            width = {1: 384, 2: 320, 3: 256}.get(len(e.panels), 200)
            cells = [f'<td align="center" valign="top"><img src="images/{image_name(e, i)}" width="{width}"><br>'
                     f"<sub>{e.panel_label(p)}</sub></td>" for i, p in enumerate(e.panels)]
            rows = ["<tr>" + "".join(cells[i:i + 4]) + "</tr>" for i in range(0, len(cells), 4)]
            lines += ["", f"### {e.number}. {e.title}", "", "<table>" + "".join(rows) + "</table>", ""]
            label, prompts = e.prompt_text().split(": ", 1)
            caption = f"{e.caption} {e.markdown_note}".strip()
            lines += [f"**{label}:** {prompts}<br>", f"**Settings:** {e.settings_line()}", "", caption, "",
                      "<sub>Source: " + ", ".join(md_link(p.source) for p in e.panels) + "</sub>"]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- PDF

DPI = 200
PAGE_W, PAGE_H = round(8.27 * DPI), round(11.69 * DPI)
MARGIN = 110
CONTENT_W = PAGE_W - 2 * MARGIN
GAP = 24


def font(style: str, pt: float) -> ImageFont.FreeTypeFont:
    import matplotlib   # its bundled DejaVu fonts exist on every platform the project runs on
    name = {"regular": "DejaVuSans.ttf", "bold": "DejaVuSans-Bold.ttf", "italic": "DejaVuSans-Oblique.ttf"}[style]
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), round(pt * DPI / 72))


def wrap(text: str, f: ImageFont.FreeTypeFont, width: int) -> list[str]:
    out = []
    for para in text.split("\n"):
        line = ""
        for word in para.split():
            trial = f"{line} {word}".strip()
            if f.getlength(trial) <= width or not line:
                line = trial
            else:
                out.append(line)
                line = word
        out.append(line)
    return out


class Pdf:
    def __init__(self):
        self.pages: list[Image.Image] = []
        self.f = {"h1": font("bold", 22), "h2": font("bold", 16), "title": font("bold", 11.5),
                  "body": font("regular", 9), "italic": font("italic", 9), "small": font("regular", 7),
                  "tiny": font("regular", 6.5)}
        self.new_page()

    def new_page(self):
        self.page = Image.new("RGB", (PAGE_W, PAGE_H), "white")
        self.draw = ImageDraw.Draw(self.page)
        self.pages.append(self.page)
        self.y = MARGIN
        n = len(self.pages)
        if n > 1:
            self.draw.text((PAGE_W // 2, PAGE_H - 70), str(n), font=self.f["small"], fill="#888", anchor="mm")

    def line_h(self, f) -> int:
        return round(f.size * 1.35)

    def text_height(self, text: str, f, width=CONTENT_W) -> int:
        return len(wrap(text, f, width)) * self.line_h(f)

    def text(self, text: str, f, x=MARGIN, width=CONTENT_W, fill="black") -> None:
        for line in wrap(text, f, width):
            self.draw.text((x, self.y), line, font=f, fill=fill)
            self.y += self.line_h(f)

    def entry_layout(self, e: Entry):
        per_row = min(4, len(e.panels))
        cell = min(520, (CONTENT_W - (per_row - 1) * GAP) // per_row)
        labels = [wrap(e.panel_label(p), self.f["small"], cell) for p in e.panels]
        rows = [range(i, min(i + per_row, len(e.panels))) for i in range(0, len(e.panels), per_row)]
        row_h = [cell + 8 + max(len(labels[i]) for i in r) * self.line_h(self.f["small"]) for r in rows]
        return per_row, cell, labels, rows, row_h

    def entry_texts(self, e: Entry):
        return [(e.prompt_text(), self.f["italic"], "black"), ("Settings: " + e.settings_line(), self.f["body"], "#333"),
                (e.caption, self.f["body"], "black"), ("Source: " + e.sources_text(), self.f["tiny"], "#888")]

    def entry_height(self, e: Entry) -> int:
        *_, row_h = self.entry_layout(e)
        texts = self.entry_texts(e)
        return (self.line_h(self.f["title"]) + 14 + sum(row_h) + GAP * (len(row_h) - 1) + 14
                + sum(self.text_height(t, f) + 8 for t, f, _ in texts))

    def add_entry(self, e: Entry) -> None:
        if self.y + self.entry_height(e) > PAGE_H - MARGIN:
            self.new_page()
        self.text(f"{e.number}. {e.title}", self.f["title"])
        self.y += 14
        per_row, cell, labels, rows, row_h = self.entry_layout(e)
        for r, h in zip(rows, row_h):
            x0 = MARGIN + (CONTENT_W - (len(r) * cell + (len(r) - 1) * GAP)) // 2
            for j, i in enumerate(r):
                x = x0 + j * (cell + GAP)
                im = Image.open(e.panels[i].path).convert("RGB").resize((cell, cell), Image.LANCZOS)
                self.page.paste(im, (x, self.y))
                ly = self.y + cell + 8
                for line in labels[i]:
                    self.draw.text((x + cell // 2, ly), line, font=self.f["small"], fill="#333", anchor="ma")
                    ly += self.line_h(self.f["small"])
            self.y += h + GAP
        self.y += 14 - GAP
        for t, f, fill in self.entry_texts(e):
            self.text(t, f, fill=fill)
            self.y += 8
        self.y += 50

    def save(self, path: Path) -> None:
        self.pages[0].save(path, save_all=True, append_images=self.pages[1:], resolution=DPI, quality=88)


def write_pdf(spec: dict, entries: list[Entry]) -> None:
    pdf = Pdf()
    pdf.y += 40
    pdf.text(spec["title"], pdf.f["h1"])
    pdf.y += 10
    pdf.text(spec["subtitle"], pdf.f["body"], fill="#444")
    pdf.y += 40
    pdf.text(spec["intro"].replace("`", ""), pdf.f["body"])   # reading_notes appear only in the Markdown page
    pdf.y += 24
    for s in spec["sections"]:
        pdf.y += 16
        pdf.text(s["title"], pdf.f["title"])
        pdf.y += 6
        for e in [e for e in entries if e.section == s["id"]]:
            pdf.text(f"{e.number}. {e.title}", pdf.f["body"], x=MARGIN + 40, width=CONTENT_W - 40)
    for s in spec["sections"]:
        pdf.new_page()
        pdf.text(s["title"], pdf.f["h2"])
        pdf.y += 12
        pdf.text(s["blurb"], pdf.f["body"], fill="#444")
        pdf.y += 40
        for e in [e for e in entries if e.section == s["id"]]:
            pdf.add_entry(e)
    pdf.save(OUT / "gallery.pdf")
    print(f"wrote {OUT / 'gallery.pdf'} ({len(pdf.pages)} pages)")


# ----------------------------------------------------------------------------- main

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--spec", type=Path, default=SPEC)
    ap.add_argument("--no-score", action="store_true", help="do not compute missing CLIP scores")
    args = ap.parse_args(argv)
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    entries = load_entries(spec)
    if not args.no_score:
        score_missing([p for e in entries for p in e.panels])
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    for old in (OUT / "images").glob("*.jpg"):
        old.unlink()
    for e in entries:
        for i, p in enumerate(e.panels):
            Image.open(p.path).convert("RGB").save(OUT / "images" / image_name(e, i), quality=90)
    with open(OUT / "entries.jsonl", "w", encoding="utf-8") as fh:
        for e in entries:
            fh.write(json.dumps(e.record(), ensure_ascii=False) + "\n")
    write_markdown(spec, entries)
    write_pdf(spec, entries)
    counts = {s["title"]: sum(e.section == s["id"] for e in entries) for s in spec["sections"]}
    print(f"{len(entries)} examples, {sum(len(e.panels) for e in entries)} images: {counts}")


if __name__ == "__main__":
    main()
