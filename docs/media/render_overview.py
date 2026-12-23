#!/usr/bin/env python
"""
Render the overview video of this repository: docs/media/thesis-overview.mp4 (+ a GIF preview).

Everything on screen is drawn from files in this repository, with no AI imagery and no stock footage:

  inference_results/sample_*.json          real test specifications, generated layouts, ground truth
  inference_results/evaluation_report.csv  per-generation metrics (spatial checks, object count error)
  training_results/training_history.json   validation perplexity
  data/raw_data/<design>/                  the 8 base designs and their 500 variations each

The thesis results (Tables 5.1 and 5.2 of the report in docs/) are typed in as constants in
`FactSheet`. The repository numbers are recomputed from the files above and checked against the
values quoted in the README, so the script stops if the data and the video ever disagree.

Coordinates: every `object_coordinate` is the lower-left corner of the object, x along the width
and z along the depth, normalized to the work area (0 to 1). This is how data/raw_data/data_plot.py
drew the base designs (shelves at x = 0 stand flush against the wall).

Usage (from the repository root):
    python docs/media/render_overview.py --fonts DIR                 # MP4 + GIF
    python docs/media/render_overview.py --fonts DIR --stills 3,12   # PNG stills only (seconds)

Fonts: the variable TTFs of Unbounded, Onest and JetBrains Mono from Google Fonts (SIL Open Font
License), saved in DIR as Unbounded[wght].ttf, Onest[wght].ttf and JetBrainsMono[wght].ttf.
Without them the script falls back to DejaVu Sans, which ships with matplotlib.

Requirements: Python 3, numpy, pandas, Pillow, matplotlib (for the fallback font) and ffmpeg.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import subprocess
import sys
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO = Path(__file__).resolve().parents[2]   # docs/media/render_overview.py -> repository root
W, H, FPS = 1920, 1080, 30                   # output size and frame rate
SS = 2                                       # supersampling factor (draw at 2x, downscale = smooth edges)
XF = 0.6                                     # crossfade between scenes, seconds


# ----------------------------------------------------------------------------------------------
# Look: colours and type, matching the portfolio
# ----------------------------------------------------------------------------------------------
class Palette:
    """Colour tokens of the portfolio design system (hex -> RGB tuples)."""

    @staticmethod
    def rgb(hex_code: str) -> tuple:
        """Convert '#RRGGBB' to an (r, g, b) tuple."""
        h = hex_code.lstrip("#")
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


BG = Palette.rgb("#04050D")        # page background
RAISED = Palette.rgb("#0B0E24")    # cards
UV = Palette.rgb("#7C5CFF")        # ultraviolet: workbenches, primary accent
UV_LIGHT = Palette.rgb("#A994FF")  # lighter ultraviolet for outlines
CYAN = Palette.rgb("#1FE5FF")      # shelves, links, strings
LIME = Palette.rgb("#C8FF3E")      # numbers and highlights
TEXT = Palette.rgb("#EEF0FF")      # body text
MUTED = Palette.rgb("#A3A9CC")     # secondary text
DIM = Palette.rgb("#5D6390")       # punctuation, grid lines
AMBER = Palette.rgb("#FFB13D")     # the one failure case (portfolio warning colour)


class Fonts:
    """Loads the three variable fonts once and hands out sized, weighted instances (cached)."""

    FILES = {"display": "Unbounded[wght].ttf", "text": "Onest[wght].ttf", "mono": "JetBrainsMono[wght].ttf"}

    def __init__(self, font_dir: Path | None):
        """Resolve font paths; fall back to DejaVu Sans if a family is missing."""
        import matplotlib
        fallback = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        self.paths = {}
        for role, name in self.FILES.items():
            path = (font_dir / name) if font_dir else None
            if path and path.exists():
                self.paths[role] = (str(path), True)
            else:
                alt = "DejaVuSansMono.ttf" if role == "mono" else "DejaVuSans.ttf"
                print(f"[fonts] {name} not found, using {alt}", file=sys.stderr)
                self.paths[role] = (str(fallback / alt), False)

    @lru_cache(maxsize=256)
    def get(self, role: str, size: float, weight: int = 400) -> ImageFont.FreeTypeFont:
        """Return the font for a role ('display', 'text', 'mono') at a logical pixel size."""
        path, variable = self.paths[role]
        font = ImageFont.truetype(path, int(round(size * SS)))
        if variable:
            font.set_variation_by_axes([weight])
        return font


# ----------------------------------------------------------------------------------------------
# Timing helpers
# ----------------------------------------------------------------------------------------------
class Ease:
    """Easing curves and clamped progress; every move in the video goes through these."""

    @staticmethod
    def clamp(x: float) -> float:
        """Clamp to [0, 1]."""
        return 0.0 if x < 0 else 1.0 if x > 1 else x

    @staticmethod
    def prog(t: float, start: float, dur: float) -> float:
        """Linear progress of t through [start, start + dur], clamped."""
        return Ease.clamp((t - start) / dur) if dur > 0 else float(t >= start)

    @staticmethod
    def out(p: float) -> float:
        """Ease-out cubic: fast start, soft landing."""
        return 1 - (1 - p) ** 3

    @staticmethod
    def inout(p: float) -> float:
        """Ease-in-out cubic."""
        return 4 * p ** 3 if p < 0.5 else 1 - (-2 * p + 2) ** 3 / 2

    @staticmethod
    def appear(t: float, start: float, dur: float = 0.6, rise: float = 22) -> tuple:
        """Fade-and-rise used for most elements: returns (alpha 0..1, y offset in px)."""
        e = Ease.out(Ease.prog(t, start, dur))
        return e, (1 - e) * rise

    @staticmethod
    def window(t: float, start: float, end: float, fade: float = 0.4) -> float:
        """Alpha that fades in at `start` and out at `end` (for sub-phases inside a scene)."""
        a_in = Ease.inout(Ease.prog(t, start, fade))
        a_out = 1 - Ease.inout(Ease.prog(t, end - fade, fade))
        return min(a_in, a_out)


# ----------------------------------------------------------------------------------------------
# Drawing surface
# ----------------------------------------------------------------------------------------------
class Canvas:
    """A supersampled RGB frame with blended drawing helpers in logical 1920x1080 units."""

    def __init__(self, background: Image.Image, fonts: Fonts):
        """Start from a copy of the pre-rendered background."""
        self.img = background.copy()
        self.draw = ImageDraw.Draw(self.img, "RGBA")
        self.fonts = fonts

    @staticmethod
    def s(v: float) -> int:
        """Logical px -> supersampled px."""
        return int(round(v * SS))

    @staticmethod
    def col(c: tuple, a: float) -> tuple:
        """RGB + alpha (0..1) -> RGBA tuple for the blending draw."""
        return (c[0], c[1], c[2], int(round(255 * Ease.clamp(a))))

    def rect(self, x, y, w, h, fill=None, outline=None, width=2, radius=0, alpha=1.0, fill_a=1.0, line_a=1.0):
        """Rounded or square rectangle; separate alphas for fill and outline."""
        if alpha <= 0.003 or w <= 0 or h <= 0:
            return
        box = [self.s(x), self.s(y), self.s(x + w), self.s(y + h)]
        f = self.col(fill, alpha * fill_a) if fill is not None else None
        o = self.col(outline, alpha * line_a) if outline is not None else None
        r = min(self.s(radius), (box[2] - box[0]) // 2, (box[3] - box[1]) // 2)
        if r > 0:
            self.draw.rounded_rectangle(box, r, fill=f, outline=o, width=self.s(width) if o else 0)
        else:
            self.draw.rectangle(box, fill=f, outline=o, width=self.s(width) if o else 0)

    def dashed_rect(self, x, y, w, h, color, alpha=1.0, dash=8, gap=6, width=2):
        """Rectangle outline drawn with dashes (used for masked fields)."""
        if alpha <= 0.003:
            return
        c = self.col(color, alpha)
        for (x0, y0, x1, y1) in [(x, y, x + w, y), (x + w, y, x + w, y + h), (x + w, y + h, x, y + h), (x, y + h, x, y)]:
            length = math.hypot(x1 - x0, y1 - y0)
            n = max(1, int(length // (dash + gap)))
            for i in range(n + 1):
                a = i * (dash + gap) / length
                b = min(1.0, (i * (dash + gap) + dash) / length)
                if a >= 1:
                    break
                self.draw.line([(self.s(x0 + (x1 - x0) * a), self.s(y0 + (y1 - y0) * a)),
                                (self.s(x0 + (x1 - x0) * b), self.s(y0 + (y1 - y0) * b))], fill=c, width=self.s(width))

    def line(self, pts, color, width=2, alpha=1.0):
        """Polyline through logical points."""
        if alpha > 0.003:
            self.draw.line([(self.s(px), self.s(py)) for px, py in pts], fill=self.col(color, alpha), width=self.s(width))

    def arrow(self, x0, y0, x1, y1, color, alpha=1.0, width=3, head=14):
        """Straight arrow from (x0, y0) to (x1, y1) with a filled head."""
        if alpha <= 0.003 or (abs(x1 - x0) + abs(y1 - y0)) < 1:
            return
        ang = math.atan2(y1 - y0, x1 - x0)
        bx, by = x1 - head * math.cos(ang), y1 - head * math.sin(ang)
        self.line([(x0, y0), (bx, by)], color, width, alpha)
        left = (bx + head * 0.55 * math.sin(ang), by - head * 0.55 * math.cos(ang))
        right = (bx - head * 0.55 * math.sin(ang), by + head * 0.55 * math.cos(ang))
        self.draw.polygon([(self.s(x1), self.s(y1)), (self.s(left[0]), self.s(left[1])),
                           (self.s(right[0]), self.s(right[1]))], fill=self.col(color, alpha))

    def circle(self, cx, cy, r, color, alpha=1.0):
        """Filled circle."""
        if alpha > 0.003:
            self.draw.ellipse([self.s(cx - r), self.s(cy - r), self.s(cx + r), self.s(cy + r)], fill=self.col(color, alpha))

    def text(self, x, y, s, role="text", size=32, weight=400, color=TEXT, alpha=1.0, anchor="la"):
        """Draw text at a logical position; returns its logical width."""
        font = self.fonts.get(role, size, weight)
        if alpha > 0.003 and s:
            self.draw.text((self.s(x), self.s(y)), s, font=font, fill=self.col(color, alpha), anchor=anchor)
        return font.getlength(s) / SS

    def width(self, s, role="text", size=32, weight=400) -> float:
        """Logical width of a string."""
        return self.fonts.get(role, size, weight).getlength(s) / SS

    def runs(self, x, y, parts, role="text", size=32, alpha=1.0, anchor_y="a"):
        """Draw consecutive (text, colour, weight) runs on one line starting at x; returns end x."""
        for s, color, weight in parts:
            x += self.text(x, y, s, role, size, weight, color, alpha, anchor="l" + anchor_y)
        return x

    @staticmethod
    @lru_cache(maxsize=64)
    def _gradient(w: int, h: int, c1: tuple, c2: tuple) -> Image.Image:
        """Horizontal gradient strip in supersampled pixels (cached)."""
        t = np.linspace(0, 1, w)[None, :, None]
        arr = (np.array(c1)[None, None, :] * (1 - t) + np.array(c2)[None, None, :] * t)
        return Image.fromarray(np.repeat(arr, h, axis=0).astype(np.uint8), "RGB")

    @staticmethod
    @lru_cache(maxsize=64)
    def _round_mask(w: int, h: int, r: int) -> Image.Image:
        """Rounded-rectangle alpha mask (cached)."""
        m = Image.new("L", (w, h), 0)
        ImageDraw.Draw(m).rounded_rectangle([0, 0, w - 1, h - 1], r, fill=255)
        return m

    def gradient_bar(self, x, y, w, h, full_w, c1=UV, c2=CYAN, alpha=1.0, radius=6):
        """Bar of width w filled with the slice [0, w] of a gradient that spans full_w."""
        if alpha <= 0.003 or w < 1:
            return
        fw, sw, sh = self.s(full_w), self.s(w), self.s(h)
        grad = self._gradient(fw, sh, c1, c2).crop((0, 0, sw, sh))
        mask = self._round_mask(sw, sh, min(self.s(radius), sh // 2, sw // 2))
        if alpha < 1:
            mask = mask.point(lambda v: int(v * alpha))
        self.img.paste(grad, (self.s(x), self.s(y)), mask)

    @staticmethod
    @lru_cache(maxsize=32)
    def _glow_mask(w: int, h: int, blur: int) -> Image.Image:
        """Blurred rounded rectangle used as a soft glow (cached)."""
        pad = blur * 3
        m = Image.new("L", (w + 2 * pad, h + 2 * pad), 0)
        ImageDraw.Draw(m).rounded_rectangle([pad, pad, pad + w, pad + h], blur, fill=255)
        return m.filter(ImageFilter.GaussianBlur(blur))

    def glow(self, x, y, w, h, color, alpha=0.35, blur=28):
        """Soft coloured glow behind a box."""
        if alpha <= 0.003:
            return
        m = self._glow_mask(self.s(w), self.s(h), self.s(blur))
        m = m.point(lambda v: int(v * alpha))
        pad = self.s(blur) * 3
        self.img.paste(Image.new("RGB", m.size, color), (self.s(x) - pad, self.s(y) - pad), m)

    def finish(self) -> Image.Image:
        """Downscale to the output size."""
        return self.img.resize((W, H), Image.LANCZOS)


class Backdrop:
    """Static background: near-black with two faint colour glows and a dot grid."""

    @staticmethod
    def build() -> Image.Image:
        """Render the background once per worker, at supersampled size."""
        w, h = W * SS, H * SS
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        img = np.zeros((h, w, 3), np.float32) + np.array(BG, np.float32)
        for (cx, cy, rad, color, strength) in [(0.08, 0.0, 0.75, UV, 0.10), (0.95, 1.05, 0.70, CYAN, 0.05)]:
            d = np.sqrt(((xx / w - cx) * 16 / 9) ** 2 + (yy / h - cy) ** 2) / rad
            g = np.clip(1 - d, 0, 1) ** 2 * strength
            img += g[..., None] * (np.array(color, np.float32) - img)
        step = 48 * SS
        dots = (xx % step < SS * 1.5) & (yy % step < SS * 1.5)
        img[dots] += (np.array(MUTED, np.float32) - img[dots]) * 0.07
        return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")


# ----------------------------------------------------------------------------------------------
# Data from the repository
# ----------------------------------------------------------------------------------------------
class FactSheet:
    """Numbers shown on screen. Thesis values are constants; repository values are recomputed."""

    THESIS_SPATIAL = [("No masking", 1.000), ("50% of fields masked", 0.944), ("90% of fields masked", 0.924)]
    THESIS_TRAINED, THESIS_TOTAL, THESIS_SHARE = "1.70M", "1.24B", "0.14%"

    # Values quoted in the README; the script asserts the data still produces them.
    README = {"generations": 603, "parsed": 583, "valid": 580, "noc": "0.072", "exact": 316,
              "ppl": "1.23", "layouts": 4008, "test": 201, "trainval": 3807}


class RepoData:
    """Loads samples, metrics, training history and the base designs; verifies the facts."""

    SAMPLES = [("sample_178", "json_output1"), ("sample_080", "json_output1"), ("sample_027", "json_output1")]
    FAILURE = ("sample_084", "json_output3")
    DESIGNS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"]
    FIELDS = ["id", "object_type", "object_count", "width", "depth"]

    def __init__(self):
        """Read every file the video needs."""
        res = REPO / "inference_results"
        self.report = pd.read_csv(res / "evaluation_report.csv")
        self.sample_files = sorted(res.glob("sample_*.json"))
        self.samples = {}
        for name, _ in self.SAMPLES + [self.FAILURE]:
            with open(res / f"{name}.json") as fh:
                self.samples[name] = json.load(fh)
        with open(REPO / "training_results" / "training_history.json") as fh:
            self.history = json.load(fh)
        self.designs = []     # list of (base layout, [variations sorted by index])
        for d in self.DESIGNS:
            folder = REPO / "data" / "raw_data" / f"{d}_layout"
            with open(folder / f"{d}_layout_base_layout.json") as fh:
                base = json.load(fh)
            var_files = sorted(folder.glob(f"{d}_layout_[0-9]*.json"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
            variations = []
            for p in var_files:
                with open(p) as fh:
                    variations.append(json.load(fh))
            self.designs.append((base, variations))
        self.numbers = self._compute_numbers()

    @staticmethod
    def spec(sample: dict) -> dict:
        """The JSON specification inside the input prompt ('specifications: {...}')."""
        return json.loads(sample["input_prompt"].split("specifications:", 1)[1])

    def row(self, name: str, gen: str) -> pd.Series:
        """The evaluation_report.csv row for one generation."""
        r = self.report[(self.report.File == f"{name}.json") & (self.report.Sample_ID == gen)]
        return r.iloc[0]

    def _compute_numbers(self) -> dict:
        """Recompute the repository results and check them against the README."""
        r = self.report
        n_gen = sum(len(json.load(open(p))["json_output"]) for p in self.sample_files)
        nums = {
            "generations": n_gen,
            "parsed": len(r),
            "valid": int(r.Spatial_Accuracy.sum()),
            "noc": f"{r.NOC_Error.mean():.3f}",
            "exact": int((r.NOC_Error == 0).sum()),
            "ppl": f"{self.history['perplexity'][-1]:.2f}",
            "layouts": sum(1 + len(v) for _, v in self.designs),
            "test": len(self.sample_files),
        }
        nums["trainval"] = nums["layouts"] - nums["test"]
        nums["valid_pct"] = f"{100 * nums['valid'] / nums['parsed']:.1f}%"
        for key, expected in FactSheet.README.items():
            assert nums[key] == expected, f"{key}: data gives {nums[key]}, README says {expected}"
        assert all(len(v) == 500 for _, v in self.designs), "expected 500 variations per design"
        for name, gen in self.SAMPLES:
            assert self.row(name, gen).Spatial_Accuracy == 1, f"{name}/{gen} is not spatially valid"
        assert self.row(*self.FAILURE).No_Overlap == 0, "the failure sample should fail the overlap check"
        return nums


class Geometry:
    """Turns layout JSON into rectangles (lower-left corner convention, see module docstring)."""

    @staticmethod
    def kind(obj: dict) -> str:
        """'WB' for workbenches, 'SH' for shelves (from object_type or id)."""
        t = str(obj.get("object_type", "")).lower()
        if "work" in t or obj.get("id") == "WB":
            return "WB"
        return "SH"

    @staticmethod
    def rects(layout: dict) -> list:
        """All objects as (kind, x0, z0, x1, z1), normalized by the total area."""
        area = layout.get("total_area", {})
        aw, ad = float(area.get("width", 1) or 1), float(area.get("depth", 1) or 1)
        out = []
        for obj in layout.get("objects", []):
            w, d = obj.get("width", 0.1), obj.get("depth", 0.1)
            for c in obj.get("object_coordinate", []):
                out.append((Geometry.kind(obj), c["x"] / aw, c["z"] / ad, (c["x"] + w) / aw, (c["z"] + d) / ad))
        return out

    @staticmethod
    def overlaps(rects: list, eps: float = 1e-3) -> list:
        """Index pairs and intersection boxes of rectangles that overlap by more than eps."""
        hits = []
        for (i, a), (j, b) in itertools.combinations(enumerate(rects), 2):
            x0, x1 = max(a[1], b[1]), min(a[3], b[3])
            z0, z1 = max(a[2], b[2]), min(a[4], b[4])
            if x1 - x0 > eps and z1 - z0 > eps:
                hits.append((i, j, (x0, z0, x1, z1)))
        return hits


class JsonStream:
    """Formats a layout as JSON lines (model key order kept) and records when each object completes."""

    TOKEN = re.compile(r'("(?:[^"\\]|\\.)*")(\s*:)?|(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)|(true|false|null)|([{}\[\],:])|(\s+)')

    def __init__(self, layout: dict, max_chars: int = 54):
        """Build the display lines and the character offset at which each coordinate is complete."""
        self.lines, self.marks = [], []
        self._max = max_chars
        self._emit_obj(layout)
        self.total = sum(len(l) + 1 for l in self.lines)

    def _offset(self) -> int:
        """Characters emitted so far (lines joined with newlines)."""
        return sum(len(l) + 1 for l in self.lines)

    def _emit_obj(self, layout: dict):
        """Top level: one key per line, the objects list expanded."""
        items = list(layout.items())
        self.lines.append("{")
        for n, (k, v) in enumerate(items):
            comma = "," if n < len(items) - 1 else ""
            if k != "objects":
                self.lines.append(f' "{k}": {json.dumps(v)}{comma}')
                continue
            self.lines.append(' "objects": [')
            for m, obj in enumerate(v):
                self._emit_layout_object(obj, last=(m == len(v) - 1))
            self.lines.append(f" ]{comma}")
        self.lines.append("}")

    def _emit_layout_object(self, obj: dict, last: bool):
        """One object: scalar fields wrapped greedily, coordinates two per line."""
        items = list(obj.items())
        cur = "  {"
        for n, (k, v) in enumerate(items):
            comma = "," if n < len(items) - 1 else ""
            if k == "object_coordinate":
                if cur.strip(" {"):
                    self.lines.append(cur.rstrip())
                    cur = "   "
                self.lines.append(cur + '"object_coordinate": [' if cur.strip() == "{" else '   "object_coordinate": [')
                for i in range(0, len(v), 2):
                    pair = v[i:i + 2]
                    line = "    "
                    for jj, c in enumerate(pair):
                        is_last = i + jj == len(v) - 1
                        line += json.dumps(c) + ("" if is_last else ", ")
                        self.marks.append(self._offset() + len(line))
                    self.lines.append(line.rstrip())
                self.lines.append(f"   ]{comma}")
                cur = "   "
                continue
            piece = f'"{k}": {json.dumps(v)}{comma} '
            if len(cur) + len(piece) > self._max and cur.strip(" {"):
                self.lines.append(cur.rstrip())
                cur = "   "
            cur += piece
        tail = "}" + ("" if last else ",")
        if cur.strip():
            self.lines.append(cur.rstrip() + tail)
        else:
            self.lines.append("  " + tail)

    @staticmethod
    def colour(tok_groups) -> tuple:
        """Syntax colour of a regex match."""
        key, colon, num, lit, punct, space = tok_groups
        if key is not None:
            return MUTED if colon else CYAN
        if num is not None or lit is not None:
            return LIME
        return DIM

    def tokens(self, line: str) -> list:
        """Split one display line into (text, colour) tokens."""
        out = []
        for m in self.TOKEN.finditer(line):
            g = m.groups()
            if g[0] is not None and g[1]:
                out.append((g[0], MUTED))
                out.append((g[1], DIM))
            else:
                out.append((m.group(0), self.colour(g)))
        return out


# ----------------------------------------------------------------------------------------------
# Reusable on-screen pieces
# ----------------------------------------------------------------------------------------------
class Chrome:
    """Scene label, heading and caption in fixed positions, so every scene reads the same way."""

    @staticmethod
    def label(cv: Canvas, t: float, text: str):
        """Small mono label top-left, e.g. '02 · INPUT'."""
        a, dy = Ease.appear(t, 0.15, 0.6, 10)
        cv.rect(96, 66 + dy, 10, 10, fill=LIME, alpha=a)
        cv.text(118, 61 + dy, text, "mono", 19, 500, MUTED, a)

    @staticmethod
    def heading(cv: Canvas, t: float, text: str, start: float = 0.3):
        """Scene heading below the label."""
        a, dy = Ease.appear(t, start, 0.7, 18)
        cv.text(96, 98 + dy, text, "display", 40, 600, TEXT, a)

    @staticmethod
    def caption(cv: Canvas, text: str, alpha: float):
        """Bottom caption that carries the story."""
        if alpha > 0.003:
            cv.text(96, 968, text, "text", 33, 500, TEXT, alpha, anchor="lm")

    @staticmethod
    def captions(cv: Canvas, t: float, cues: list, fade: float = 0.45):
        """A sequence of (start, end, text) captions with soft crossfades."""
        for start, end, text in cues:
            Chrome.caption(cv, text, Ease.window(t, start, end, fade))


class LayoutView:
    """Draws one layout in a square plot box, objects appearing one by one."""

    def __init__(self, layout: dict):
        """Pre-compute rectangles and overlaps."""
        self.rects = Geometry.rects(layout)
        self.hits = Geometry.overlaps(self.rects)

    @staticmethod
    def frame(cv: Canvas, x, y, size, alpha, grid=True):
        """Area boundary with a faint 10x10 grid."""
        cv.rect(x, y, size, size, fill=RAISED, alpha=alpha, fill_a=0.65)
        if grid:
            for k in range(1, 10):
                cv.line([(x + size * k / 10, y), (x + size * k / 10, y + size)], DIM, 1, alpha * 0.25)
                cv.line([(x, y + size * k / 10), (x + size, y + size * k / 10)], DIM, 1, alpha * 0.25)
        cv.rect(x, y, size, size, outline=MUTED, width=2, alpha=alpha, line_a=0.55)

    def draw(self, cv: Canvas, x, y, w, h, t, times, alpha=1.0, ghost=False, highlight=0.0):
        """Draw objects whose appear time has passed; `times[i]` is when object i starts appearing.

        The plot keeps the area's aspect ratio: x maps to the right, z maps upwards.
        `ghost` draws the ground-truth style (lighter fill); `highlight` (0..1) marks overlaps.
        """
        for i, (kind, x0, z0, x1, z1) in enumerate(self.rects):
            p = Ease.out(Ease.prog(t, times[i], 0.35))
            if p <= 0:
                continue
            sc = 0.6 + 0.4 * p
            cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
            hw, hd = (x1 - x0) / 2 * sc, (z1 - z0) / 2 * sc
            px0, px1 = x + (cx - hw) * w, x + (cx + hw) * w
            py0, py1 = y + h - (cz + hd) * h, y + h - (cz - hd) * h
            fill, line = (UV, UV_LIGHT) if kind == "WB" else (CYAN, CYAN)
            hit = highlight > 0 and any(i in (a, b) for a, b, _ in self.hits)
            if hit:
                line = tuple(int(line[k] + (AMBER[k] - line[k]) * highlight) for k in range(3))
            cv.rect(px0, py0, px1 - px0, py1 - py0, fill=fill, outline=line, width=2, radius=2,
                    alpha=alpha * p, fill_a=0.22 if ghost else 0.45, line_a=0.7 if ghost else 1.0)
        if highlight > 0:
            for _, _, (ix0, iz0, ix1, iz1) in self.hits:
                cv.rect(x + ix0 * w, y + h - iz1 * h, (ix1 - ix0) * w, (iz1 - iz0) * h,
                        fill=AMBER, outline=AMBER, width=2, alpha=alpha * highlight, fill_a=0.7)


class Legend:
    """Workbench / shelf swatches."""

    @staticmethod
    def draw(cv: Canvas, x, y, alpha):
        """Two swatches with labels."""
        cv.rect(x, y - 9, 26, 18, fill=UV, outline=UV_LIGHT, width=2, radius=2, alpha=alpha, fill_a=0.45)
        x += 36 + cv.text(x + 36, y, "Workbench", "text", 22, 500, MUTED, alpha, anchor="lm")
        cv.rect(x + 28, y - 9, 26, 18, fill=CYAN, outline=CYAN, width=2, radius=2, alpha=alpha, fill_a=0.45)
        cv.text(x + 64, y, "Shelf", "text", 22, 500, MUTED, alpha, anchor="lm")


# ----------------------------------------------------------------------------------------------
# Scenes
# ----------------------------------------------------------------------------------------------
class Scene:
    """Base class: a scene has a duration and draws itself at local time t (seconds)."""

    duration = 5.0

    def __init__(self, data: RepoData):
        """Keep a handle on the repository data."""
        self.data = data

    def draw(self, cv: Canvas, t: float):
        """Draw the scene; overridden by every subclass."""
        raise NotImplementedError


class TitleScene(Scene):
    """01: title card."""

    duration = 4.8

    def draw(self, cv, t):
        """Title, gradient rule, subtitle."""
        a1, d1 = Ease.appear(t, 0.2, 0.9, 26)
        a2, d2 = Ease.appear(t, 0.45, 0.9, 26)
        cv.text(W / 2, 420 + d1, "Industrial layout generation", "display", 64, 700, TEXT, a1, "ms")
        cv.text(W / 2, 512 + d2, "with a fine-tuned Llama 3.2-1B", "display", 64, 700, TEXT, a2, "ms")
        g = Ease.inout(Ease.prog(t, 0.9, 1.1))
        cv.gradient_bar(W / 2 - 300 * g, 566, 600 * g, 5, 600 * g if g > 0 else 1, alpha=1.0, radius=3)
        a3, d3 = Ease.appear(t, 1.3, 0.9, 14)
        cv.text(W / 2, 636 + d3, "Master's thesis · University of Hildesheim × Halocline GmbH · 2025",
                "text", 31, 500, MUTED, a3, "ms")


class TaskScene(Scene):
    """02: the problem and the four layout rules, each with a small drawn icon."""

    duration = 7.6
    RULES = ["Workbenches form\na U-shape", "Shelves stand in a line\nalong the boundary",
             "Objects keep\ntheir clearances", "Objects must\nnot overlap"]

    def draw(self, cv, t):
        """Four rule cards appearing in turn."""
        Chrome.label(cv, t, "01 · THE TASK")
        Chrome.heading(cv, t, "Planning an industrial work area")
        for i, label in enumerate(self.RULES):
            start = 0.8 + i * 0.3
            a, dy = Ease.appear(t, start, 0.7, 30)
            x, y = 96 + i * (408 + 32), 230 + dy
            cv.rect(x, y, 408, 560, fill=RAISED, outline=UV, width=2, radius=20, alpha=a, line_a=0.25)
            cv.text(x + 30, y + 30, f"0{i + 1}", "mono", 22, 600, LIME, a)
            getattr(self, f"_icon{i}")(cv, x + 204, y + 245, t - start - 0.3, a)
            for k, part in enumerate(label.split("\n")):
                cv.text(x + 30, y + 440 + k * 42, part, "text", 30, 500, TEXT, a)
        Chrome.captions(cv, t, [(1.6, 9.0, "Today a planner places every workbench and shelf by hand, and the layout must follow four rules.")])

    @staticmethod
    def _icon0(cv, cx, cy, t, a):
        """U-shape: seven workbenches assembling one by one."""
        w, h = 66, 50
        cells = [(-1, -1), (-1, 0), (-1, 1), (0, 1.2), (1, 1), (1, 0), (1, -1)]
        for k, (gx, gy) in enumerate(cells):
            p = Ease.out(Ease.prog(t, k * 0.12, 0.4))
            x = cx + gx * w - w / 2
            y = cy + gy * h * 1.05 - h / 2 - 20
            cv.rect(x + 2, y + 2, w - 4, h - 4, fill=UV, outline=UV_LIGHT, width=2, radius=3, alpha=a * p, fill_a=0.45)

    @staticmethod
    def _icon1(cv, cx, cy, t, a):
        """Shelves in a line along a wall."""
        bx, by, bw, bh = cx - 130, cy - 130, 260, 230
        cv.rect(bx, by, bw, bh, outline=MUTED, width=2, alpha=a, line_a=0.45)
        cv.line([(bx, by), (bx, by + bh)], CYAN, 4, a * 0.9)
        for k in range(4):
            p = Ease.out(Ease.prog(t, k * 0.15, 0.4))
            cv.rect(bx + 3, by + 14 + k * 53, 50 * p, 48, fill=CYAN, outline=CYAN, width=2, radius=2, alpha=a * p, fill_a=0.4)

    @staticmethod
    def _icon2(cv, cx, cy, t, a):
        """Clearance: two objects with a dimension line between them."""
        p = Ease.inout(Ease.prog(t, 0.1, 0.8))
        gap = 30 + 60 * p
        cv.rect(cx - gap / 2 - 100, cy - 70, 100, 90, fill=UV, outline=UV_LIGHT, width=2, radius=3, alpha=a, fill_a=0.45)
        cv.rect(cx + gap / 2, cy - 70, 100, 90, fill=CYAN, outline=CYAN, width=2, radius=3, alpha=a, fill_a=0.4)
        yy = cy + 50
        cv.line([(cx - gap / 2, yy - 12), (cx - gap / 2, yy + 12)], LIME, 2, a)
        cv.line([(cx + gap / 2, yy - 12), (cx + gap / 2, yy + 12)], LIME, 2, a)
        cv.line([(cx - gap / 2, yy), (cx + gap / 2, yy)], LIME, 2, a)

    @staticmethod
    def _icon3(cv, cx, cy, t, a):
        """No overlap: two objects slide apart; the amber overlap fades away."""
        p = Ease.inout(Ease.prog(t, 0.6, 0.9))
        off = -40 + 70 * p
        x0, x1 = cx - 115, cx + off
        cv.rect(x0, cy - 90, 115, 100, fill=UV, outline=UV_LIGHT, width=2, radius=3, alpha=a, fill_a=0.45)
        cv.rect(x1, cy - 50, 115, 100, fill=CYAN, outline=CYAN, width=2, radius=3, alpha=a, fill_a=0.4)
        ox = (x0 + 115) - x1
        if ox > 0:
            cv.rect(x1, cy - 50, ox, 60, fill=AMBER, alpha=a * (1 - p), fill_a=0.85)


class InputScene(Scene):
    """03: a real masked specification typed out, with the given and the masked fields."""

    duration = 8.6

    def __init__(self, data):
        """Prepare the pretty-printed spec of the first sample."""
        super().__init__(data)
        self.name = data.SAMPLES[0][0]
        self.spec = data.spec(data.samples[self.name])
        objs = ",\n".join("    " + json.dumps(o) for o in self.spec["objects"])
        self.lines = ["{", f'  "area_name": {json.dumps(self.spec["area_name"])},',
                      f'  "total_area": {json.dumps(self.spec["total_area"])},', '  "objects": [']
        self.lines += objs.split("\n") + ["  ],", f'  "total_object": {self.spec["total_object"]}', "}"]
        self.total = sum(len(l) + 1 for l in self.lines)
        self.masked = sum(1 for o in self.spec["objects"] for f in data.FIELDS if f not in o)
        self.fields = len(self.spec["objects"]) * len(data.FIELDS)
        self.stream = JsonStream({})   # reuse its tokenizer

    def draw(self, cv, t):
        """JSON typed on the left; field chips on the right."""
        Chrome.label(cv, t, "02 · INPUT")
        Chrome.heading(cv, t, "Input: a short JSON specification")
        a, dy = Ease.appear(t, 0.5, 0.7, 24)
        cv.rect(96, 220 + dy, 830, 470, fill=RAISED, outline=UV, width=2, radius=18, alpha=a, line_a=0.3)
        cv.text(126, 246 + dy, f"input_prompt · {self.name}", "mono", 19, 500, MUTED, a)
        shown = int(self.total * Ease.prog(t, 0.9, 3.4))
        self._typed(cv, 126, 310 + dy, shown, a, t)
        self._chips(cv, t)
        Chrome.captions(cv, t, [(1.2, 9.0, f"A real test specification ({self.name}): {self.masked} of {self.fields} "
                                           "object fields were masked. The model fills them in.")])

    def _typed(self, cv, x, y, shown, a, t):
        """Type the spec character by character with syntax colours and a cursor."""
        size, lh = 23, 38
        cw = cv.width("0", "mono", size)
        left = shown
        cur = (x, y)
        for n, line in enumerate(self.lines):
            if left <= 0:
                break
            vis = line[:left]
            px = x
            for tok, color in self.stream.tokens(vis):
                cv.text(px, y + n * lh, tok, "mono", size, 400, color, a)
                px += cw * len(tok)
            cur = (px, y + n * lh)
            left -= len(line) + 1
        if (t * 1.6) % 1 < 0.6 or shown < self.total:
            cv.rect(cur[0] + 2, cur[1], 12, size + 4, fill=LIME, alpha=a * 0.9)

    def _chips(self, cv, t):
        """Per object: the five fields, given (value shown) or masked (dashed)."""
        x0, y = 990, 236
        for k, obj in enumerate(self.spec["objects"]):
            a, dy = Ease.appear(t, 4.4 + k * 0.5, 0.6, 16)
            cv.text(x0, y + dy, f"Object {k + 1}", "text", 27, 600, TEXT, a)
            cx, cy = x0, y + 50 + dy
            for j, f in enumerate(self.data.FIELDS):
                pa = a * Ease.out(Ease.prog(t, 4.6 + k * 0.5 + j * 0.08, 0.4))
                given = f in obj
                label = f"{f}: {json.dumps(obj[f])}" if given else f"{f}: masked"
                w = cv.width(label, "mono", 20) + 34
                if cx + w > 1824:
                    cx, cy = x0, cy + 62
                if given:
                    cv.rect(cx, cy, w, 48, fill=RAISED, outline=CYAN, width=2, radius=10, alpha=pa, line_a=0.8)
                    cv.runs(cx + 17, cy + 24, [(f"{f}: ", MUTED, 400), (json.dumps(obj[f]), LIME, 500)], "mono", 20, pa, "m")
                else:
                    cv.dashed_rect(cx, cy, w, 48, MUTED, pa * 0.55)
                    cv.text(cx + 17, cy + 24, label, "mono", 20, 400, MUTED, pa * 0.8, "lm")
                cx += w + 12
            y = cy + 100
        a, dy = Ease.appear(t, 6.0, 0.6, 12)
        cv.runs(990, y + 10 + dy, [(f"{self.masked} of {self.fields}", LIME, 600), (" object fields masked", MUTED, 400)], "mono", 24, a)
        cv.runs(990, y + 54 + dy, [("given at the top level: ", MUTED, 400), ("area size, total_object", TEXT, 400)], "mono", 20, a)


class ModelScene(Scene):
    """04: frozen Llama 3.2-1B plus a small LoRA adapter; thesis and rebuild settings."""

    duration = 8.4

    def __init__(self, data):
        """Keep the generated layout of the first sample for the output thumbnail."""
        super().__init__(data)
        name, gen = data.SAMPLES[0]
        self.thumb = LayoutView(data.samples[name]["json_output"][gen])

    def draw(self, cv, t):
        """Diagram on top, two settings cards below."""
        Chrome.label(cv, t, "03 · MODEL")
        Chrome.heading(cv, t, "A 1B model with a small trained adapter")
        a, dy = Ease.appear(t, 0.6, 0.7, 20)
        # input box
        cv.rect(96, 330 + dy, 270, 150, fill=RAISED, outline=MUTED, width=2, radius=16, alpha=a, line_a=0.35)
        cv.text(126, 362 + dy, "Specification", "text", 26, 600, TEXT, a)
        cv.text(126, 410 + dy, '{"objects": ...}', "mono", 20, 400, MUTED, a)
        p1 = Ease.inout(Ease.prog(t, 1.2, 0.5))
        cv.arrow(380, 405, 380 + 62 * p1, 405, MUTED, a * min(1, p1 * 3), 3)
        # Llama box
        b, dyb = Ease.appear(t, 1.3, 0.7, 20)
        cv.rect(456, 240 + dyb, 610, 330, fill=RAISED, outline=MUTED, width=2, radius=18, alpha=b, line_a=0.35)
        cv.text(488, 272 + dyb, "Llama 3.2-1B-Instruct", "display", 28, 600, TEXT, b)
        cv.text(488, 322 + dyb, "base weights frozen", "text", 25, 400, MUTED, b)
        cv.text(488, 360 + dyb, f"{FactSheet.THESIS_TOTAL} parameters", "mono", 25, 500, LIME, b)
        for k in range(5):
            cv.rect(488, 420 + k * 26 + dyb, 546, 15, fill=DIM, radius=4, alpha=b, fill_a=0.45)
        # LoRA adapter
        c, dyc = Ease.appear(t, 2.0, 0.7, 20)
        cv.text(1101, 405 + dyc, "+", "display", 40, 500, MUTED, c, "mm")
        cv.glow(1136, 280 + dyc, 300, 250, UV, 0.45 * c)
        cv.rect(1136, 280 + dyc, 300, 250, fill=RAISED, outline=UV, width=3, radius=18, alpha=c)
        cv.text(1164, 310 + dyc, "LoRA adapter", "text", 28, 600, TEXT, c)
        cv.text(1164, 362 + dyc, f"{FactSheet.THESIS_TRAINED} trained", "mono", 26, 600, LIME, c)
        cv.text(1164, 404 + dyc, f"{FactSheet.THESIS_SHARE} of {FactSheet.THESIS_TOTAL}", "mono", 22, 400, MUTED, c)
        cv.text(1164, 470 + dyc, "thesis run, rank 8", "text", 21, 400, MUTED, c)
        p2 = Ease.inout(Ease.prog(t, 2.6, 0.5))
        cv.arrow(1448, 405, 1448 + 54 * p2, 405, MUTED, c * min(1, p2 * 3), 3)
        # output box with the real generated layout as a thumbnail
        d, dyd = Ease.appear(t, 2.8, 0.7, 20)
        cv.rect(1516, 290 + dyd, 308, 230, fill=RAISED, outline=MUTED, width=2, radius=16, alpha=d, line_a=0.35)
        cv.text(1544, 318 + dyd, "Layout (JSON)", "text", 24, 600, TEXT, d)
        LayoutView.frame(cv, 1544, 364 + dyd, 130, d, grid=False)
        self.thumb.draw(cv, 1544, 364 + dyd, 130, 130, t, [3.0] * len(self.thumb.rects), d)
        # settings cards
        self._card(cv, t, 3.6, 96, "Thesis run (2025)",
                   ["LoRA rank 8 · 8-bit quantization", "One NVIDIA RTX 2070 (8 GB)", "4,600 augmented layouts"])
        self._card(cv, t, 4.0, 990, "Repository rebuild (Jan 2026)",
                   ["QLoRA · 4-bit NF4 · rank 16", "4,008 layouts from 8 base designs", "201 held-out test specifications"])
        Chrome.captions(cv, t, [(1.0, 9.0, "Only the small adapter is trained. The base model's weights stay frozen.")])

    @staticmethod
    def _card(cv, t, start, x, title, lines):
        """A settings card with a title and three lines."""
        a, dy = Ease.appear(t, start, 0.7, 22)
        cv.rect(x, 630 + dy, 834, 250, fill=RAISED, outline=UV, width=2, radius=18, alpha=a, line_a=0.25)
        cv.text(x + 32, 660 + dy, title, "display", 24, 600, LIME, a)
        for k, line in enumerate(lines):
            cv.circle(x + 40, 735 + k * 46 + dy, 4, CYAN, a)
            cv.text(x + 58, 735 + k * 46 + dy, line, "text", 27, 400, TEXT, a, "lm")


class OutputScene(Scene):
    """05: generated JSON streams in, the layout draws itself beside the ground truth."""

    duration = 26.6

    def __init__(self, data):
        """Build one phase per sample: three valid generations and one failure."""
        super().__init__(data)
        self.phases = []
        plan = [  # (sample, generation, start, end, stream start, stream duration, captions)
            (*data.SAMPLES[0], 0.0, 9.2, 0.9, 5.0, [
                (0.6, 6.4, "Output: the model writes the full layout as JSON. Each object is drawn as it arrives."),
                (6.4, 9.2, "Not the same as the ground truth, but it passes the same spatial checks.")]),
            (*data.SAMPLES[1], 9.2, 14.9, 0.3, 2.6, [
                (0.2, 5.7, "sample_080: the workbench count is masked. The model infers 7 from the total of 13.")]),
            (*data.SAMPLES[2], 14.9, 20.4, 0.3, 2.6, [
                (0.2, 5.5, "sample_027: the first object has no type or ID. It still becomes 7 workbenches in a U.")]),
            (*data.FAILURE, 20.4, 26.6, 0.3, 2.6, [
                (0.2, 6.6, "Not every generation passes: in sample_084, generation 3, workbenches overlap the shelves.")]),
        ]
        for name, gen, start, end, s0, sd, cues in plan:
            sample = data.samples[name]
            layout = sample["json_output"][gen]
            stream = JsonStream(layout)
            view, truth = LayoutView(layout), LayoutView(sample["ground_truth"])
            times = [s0 + sd * m / stream.total for m in stream.marks]
            gt_times = [s0 + sd * (k + 1) / (len(truth.rects) + 1) for k in range(len(truth.rects))]
            row = data.row(name, gen)
            self.phases.append(dict(name=name, gen=gen, start=start, end=end, s0=s0, sd=sd, cues=cues, stream=stream,
                                    view=view, truth=truth, times=times, gt_times=gt_times, row=row,
                                    fail=row.Spatial_Accuracy == 0))
        self._check_captions()

    def _check_captions(self):
        """Guard the caption claims against the data they describe."""
        d = self.data
        s080 = d.samples["sample_080"]
        wb = [o for o in s080["json_output"]["json_output1"]["objects"] if Geometry.kind(o) == "WB"][0]
        assert wb["object_count"] == 7 and d.spec(s080)["total_object"] == 13
        assert "object_count" not in d.spec(s080)["objects"][0]
        s027 = d.samples["sample_027"]
        first = d.spec(s027)["objects"][0]
        assert "object_type" not in first and "id" not in first
        assert sum(1 for r in Geometry.rects(s027["json_output"]["json_output1"]) if r[0] == "WB") == 7
        fail = self.phases[3]
        assert any({fail["view"].rects[i][0], fail["view"].rects[j][0]} == {"WB", "SH"} for i, j, _ in fail["view"].hits)
        assert all(not p["view"].hits for p in self.phases[:3]), "valid samples should draw without overlaps"

    def draw(self, cv, t):
        """Static frame (cards, plot boxes) plus the active phase."""
        Chrome.label(cv, t, "04 · OUTPUT")
        Chrome.heading(cv, t, "Output: a complete layout")
        a, dy = Ease.appear(t, 0.2, 0.7, 20)
        cv.rect(96, 200 + dy, 664, 680, fill=RAISED, outline=UV, width=2, radius=18, alpha=a, line_a=0.3)
        cv.text(794, 210 + dy, "Generated", "text", 27, 600, TEXT, a)
        cv.text(1334, 210 + dy, "Ground truth", "text", 27, 600, TEXT, a)
        LayoutView.frame(cv, 794, 262 + dy, 490, a)
        LayoutView.frame(cv, 1334, 262 + dy, 490, a)
        Legend.draw(cv, 1334, 790 + dy, a)
        for k, ph in enumerate(self.phases):
            first, last = k == 0, k == len(self.phases) - 1
            if not (ph["start"] - 0.01 <= t <= ph["end"] + 0.01):
                continue
            lt = t - ph["start"]
            pa = Ease.window(t, ph["start"] - (1 if first else 0), ph["end"] + (1 if last else 0), 0.4)
            self._phase(cv, ph, lt, pa * a, dy)
            Chrome.captions(cv, lt, ph["cues"])

    def _phase(self, cv, ph, lt, alpha, dy):
        """One sample: streamed JSON, generated plot, ground truth, check results."""
        cv.text(126, 228 + dy, f"{ph['gen']} · {ph['name']}", "mono", 19, 500, MUTED, alpha)
        cv.text(1284, 216 + dy, ph["name"], "mono", 19, 500, MUTED, alpha, "ra")
        shown = int(ph["stream"].total * Ease.prog(lt, ph["s0"], ph["sd"]))
        self._stream(cv, ph["stream"], 126, 276 + dy, shown, alpha, lt)
        hl = Ease.inout(Ease.prog(lt, ph["s0"] + ph["sd"] + 0.4, 0.6)) if ph["fail"] else 0
        if hl:
            hl *= 0.75 + 0.25 * math.sin((lt - ph["s0"] - ph["sd"]) * 5)
        ph["view"].draw(cv, 794, 262 + dy, 490, 490, lt, ph["times"], alpha, highlight=hl)
        ph["truth"].draw(cv, 1334, 262 + dy, 490, 490, lt, ph["gt_times"], alpha, ghost=True)
        ca = alpha * Ease.out(Ease.prog(lt, ph["s0"] + ph["sd"] + 0.2, 0.5))
        x = 794
        for label, col in [("No overlap", "No_Overlap"), ("U-shape", "U_Shape_WB"), ("Shelves in line", "Linear_Shelves")]:
            ok = int(ph["row"][col]) == 1
            cv.circle(x + 8, 790 + dy, 7, LIME if ok else AMBER, ca)
            x += 24 + cv.text(x + 24, 790 + dy, label, "text", 22, 500, TEXT if ok else AMBER, ca, "lm") + 26
        verdict = "fails the spatial check" if ph["fail"] else "spatially valid"
        cv.text(794, 836 + dy, verdict, "mono", 22, 600, AMBER if ph["fail"] else LIME, ca, "lm")

    @staticmethod
    def _stream(cv, stream, x, y, shown, alpha, t):
        """Streamed JSON with syntax colours; scrolls smoothly if it outgrows the card."""
        size, lh, rows = 18, 24, 24
        cw = cv.width("0", "mono", size)
        left, cur_line, cur_x = shown, 0, x
        visible = []
        for n, line in enumerate(stream.lines):
            if left <= 0:
                break
            visible.append((n, line[:left]))
            cur_line, cur_x = n, x + cw * min(len(line), left)
            left -= len(line) + 1
        scroll = max(0.0, cur_line - rows + 1)
        for n, vis in visible:
            yy = y + (n - scroll) * lh
            if yy < y - 2 or yy > y + rows * lh:
                continue
            px = x
            for tok, color in stream.tokens(vis):
                cv.text(px, yy, tok, "mono", size, 400, color, alpha)
                px += cw * len(tok)
        if shown < stream.total or (t * 1.6) % 1 < 0.6:
            cv.rect(cur_x + 2, y + (cur_line - scroll) * lh, 10, size + 3, fill=LIME, alpha=alpha * 0.9)


class DataScene(Scene):
    """06: the 8 base designs cycling through their 500 variations each."""

    duration = 7.8

    def __init__(self, data):
        """Pre-compute rectangles of every base layout and variation."""
        super().__init__(data)
        self.tiles = []
        for base, variations in data.designs:
            area = base["total_area"]
            self.tiles.append((Geometry.rects(base), [Geometry.rects(v) for v in variations], area["width"] / area["depth"]))

    def draw(self, cv, t):
        """4 x 2 grid of tiles; each runs from the base design through variation 500."""
        Chrome.label(cv, t, "05 · DATA")
        Chrome.heading(cv, t, "8 base designs, 500 variations each")
        tw, th, gap = 390, 300, 22
        x0 = (W - (4 * tw + 3 * gap)) / 2
        run = Ease.inout(Ease.prog(t, 2.2, 4.0))
        for k, (base, variations, aspect) in enumerate(self.tiles):
            a, dy = Ease.appear(t, 0.6 + k * 0.08, 0.6, 20)
            x, y = x0 + (k % 4) * (tw + gap), 196 + (k // 4) * (th + gap) + dy
            cv.rect(x, y, tw, th, fill=RAISED, outline=UV, width=2, radius=16, alpha=a, line_a=0.22)
            cv.text(x + 18, y + 16, f"design {k + 1}", "mono", 18, 600, TEXT, a)
            idx = int(round(run * len(variations)))
            rects = base if idx == 0 else variations[idx - 1]
            tag = "base" if idx == 0 else f"variation {idx:>3} / {len(variations)}"
            cv.text(x + tw - 18, y + 16, tag, "mono", 18, 400, LIME if idx else MUTED, a, "ra")
            bh = th - 70
            bw = min(tw - 36, bh * aspect)
            bh = bw / aspect
            bx, by = x + (tw - bw) / 2, y + 52 + (th - 70 - bh) / 2
            cv.rect(bx, by, bw, bh, outline=MUTED, width=2, alpha=a, line_a=0.45)
            for kind, rx0, rz0, rx1, rz1 in rects:
                fill, line = (UV, UV_LIGHT) if kind == "WB" else (CYAN, CYAN)
                cv.rect(bx + rx0 * bw, by + bh - rz1 * bh, (rx1 - rx0) * bw, (rz1 - rz0) * bh,
                        fill=fill, outline=line, width=1.5, alpha=a, fill_a=0.45)
        n = self.data.numbers
        a, dy = Ease.appear(t, 5.2, 0.6, 12)
        cv.runs(W / 2 - cv.width(f"{n['layouts']:,} layouts  ·  {n['trainval']:,} train/validation  ·  {n['test']} test", "mono", 26) / 2,
                862 + dy, [(f"{n['layouts']:,}", LIME, 600), (" layouts  ·  ", MUTED, 400), (f"{n['trainval']:,}", LIME, 600),
                           (" train/validation  ·  ", MUTED, 400), (f"{n['test']}", LIME, 600), (" test", MUTED, 400)], "mono", 26, a, "m")
        Chrome.captions(cv, t, [(1.0, 9.0, "A generator script shifts the workbench and shelf groups at random: 500 variations per design.")])


class ResultsScene(Scene):
    """07: thesis spatial accuracy by masking level, then the repository re-run numbers."""

    duration = 9.8

    def draw(self, cv, t):
        """Bars on the left, stat tiles on the right."""
        Chrome.label(cv, t, "06 · RESULTS")
        Chrome.heading(cv, t, "Results")
        a, dy = Ease.appear(t, 0.5, 0.7, 22)
        cv.rect(96, 200 + dy, 834, 680, fill=RAISED, outline=UV, width=2, radius=18, alpha=a, line_a=0.25)
        cv.text(128, 232 + dy, "Thesis run (2025)", "display", 24, 600, LIME, a)
        cv.text(128, 282 + dy, "Spatial accuracy: share of layouts that pass", "text", 24, 400, MUTED, a)
        cv.text(128, 314 + dy, "all spatial rules, by share of prompt fields masked", "text", 24, 400, MUTED, a)
        track = 600
        for k, (label, value) in enumerate(FactSheet.THESIS_SPATIAL):
            y = 392 + k * 132 + dy
            p = Ease.out(Ease.prog(t, 1.2 + k * 0.35, 1.3))
            cv.text(128, y, label, "text", 26, 500, TEXT, a)
            cv.rect(128, y + 44, track, 38, fill=DIM, radius=6, alpha=a, fill_a=0.25)
            cv.gradient_bar(128, y + 44, track * value * p, 38, track, alpha=a)
            cv.text(128 + track + 24, y + 63, f"{value * p:.3f}", "mono", 30, 600, LIME, a * Ease.clamp(p * 2), "lm")
        cv.text(128, 784 + dy, "0", "mono", 18, 400, MUTED, a, "lm")
        cv.text(128 + track, 784 + dy, "1.0", "mono", 18, 400, MUTED, a, "mm")
        cv.text(128, 836 + dy, "Source: thesis report, Tables 5.1 and 5.2 · LoRA rank 8, 8-bit", "text", 20, 400, MUTED, a, "lm")
        self._rebuild(cv, t)
        Chrome.captions(cv, t, [(1.0, 10.0, "The spatial checks are rule-based tests on the generated coordinates, not a review by a planner.")])

    def _rebuild(self, cv, t):
        """2 x 2 stat tiles for the January 2026 re-implementation (numbers recomputed from the CSV)."""
        n = self.data.numbers
        a, dy = Ease.appear(t, 3.2, 0.7, 22)
        cv.rect(990, 200 + dy, 834, 680, fill=RAISED, outline=UV, width=2, radius=18, alpha=a, line_a=0.25)
        cv.text(1022, 232 + dy, "Repository rebuild (Jan 2026)", "display", 24, 600, LIME, a)
        cv.text(1022, 282 + dy, f"QLoRA 4-bit, rank 16 · {n['test']} test specs × 3 generations", "text", 24, 400, MUTED, a)
        cv.text(1022, 314 + dy, "every per-object field masked with p = 0.5", "text", 24, 400, MUTED, a)
        tiles = [(f"{n['parsed']} / {n['generations']}", ["parse as layout JSON", "(after JSON repair)"]),
                 (n["valid_pct"], ["spatially valid:", f"{n['valid']} of {n['parsed']}"]),
                 (n["noc"], ["object count error;", f"{n['exact']} of {n['parsed']} exact"]),
                 (n["ppl"], ["validation perplexity", "of the fine-tuned model"])]
        for k, (big, lines) in enumerate(tiles):
            ta, tdy = Ease.appear(t, 3.7 + k * 0.3, 0.6, 18)
            x, y = 1022 + (k % 2) * 395, 380 + (k // 2) * 240 + dy + tdy
            cv.rect(x, y, 375, 220, fill=BG, outline=CYAN, width=2, radius=14, alpha=ta, line_a=0.35, fill_a=0.6)
            cv.text(x + 26, y + 30, big, "mono", 46, 600, LIME, ta)
            for j, line in enumerate(lines):
                cv.text(x + 26, y + 120 + j * 34, line, "text", 23, 400, TEXT if j == 0 else MUTED, ta)


class EndScene(Scene):
    """08: end card."""

    duration = 5.0

    def draw(self, cv, t):
        """Name, repository link, provenance line."""
        a1, d1 = Ease.appear(t, 0.2, 0.8, 20)
        cv.text(W / 2, 452 + d1, "Marco Hanna, AI Engineer", "display", 52, 700, TEXT, a1, "ms")
        g = Ease.inout(Ease.prog(t, 0.5, 1.0))
        cv.gradient_bar(W / 2 - 260 * g, 490, 520 * g, 4, 520 * g if g > 0 else 1, radius=2)
        a2, d2 = Ease.appear(t, 0.6, 0.8, 14)
        cv.text(W / 2, 572 + d2, "github.com/MarcoAyman/Master-Thesis-Industrial-Layout-using-LLM", "mono", 30, 500, CYAN, a2, "ms")
        a3, d3 = Ease.appear(t, 1.0, 0.8, 10)
        cv.text(W / 2, 650 + d3, "Rendered from this repository's data and results by docs/media/render_overview.py",
                "text", 24, 400, MUTED, a3, "ms")


# ----------------------------------------------------------------------------------------------
# Timeline and rendering
# ----------------------------------------------------------------------------------------------
class Timeline:
    """Places scenes back to back with crossfades and renders any frame."""

    SCENES = [TitleScene, TaskScene, InputScene, ModelScene, OutputScene, DataScene, ResultsScene, EndScene]

    def __init__(self, data: RepoData, fonts: Fonts):
        """Instantiate scenes and compute their start times."""
        self.fonts = fonts
        self.scenes = [cls(data) for cls in self.SCENES]
        self.starts, t = [], 0.0
        for sc in self.scenes:
            self.starts.append(t)
            t += sc.duration - XF
        self.length = t + XF
        self.background = Backdrop.build()

    def _scene_image(self, k: int, t: float) -> Canvas:
        """Render scene k at global time t onto a fresh canvas."""
        cv = Canvas(self.background, self.fonts)
        self.scenes[k].draw(cv, t - self.starts[k])
        return cv

    def frame(self, t: float) -> Image.Image:
        """Full-resolution frame at time t, crossfading overlapping scenes."""
        active = [k for k, s in enumerate(self.starts) if s <= t < s + self.scenes[k].duration] or [len(self.scenes) - 1]
        cv = self._scene_image(active[0], t)
        if len(active) > 1:
            nxt = self._scene_image(active[1], t)
            mix = Ease.inout(Ease.prog(t, self.starts[active[1]], XF))
            cv.img = Image.blend(cv.img, nxt.img, mix)
            cv.draw = ImageDraw.Draw(cv.img, "RGBA")
        # thin progress line along the bottom edge
        cv.rect(0, H - 4, W * t / self.length, 4, fill=UV, alpha=0.8)
        return cv.finish()


_TIMELINE = None


def _init_worker(font_dir):
    """Pool initializer: every worker loads the data and fonts once."""
    global _TIMELINE
    _TIMELINE = Timeline(RepoData(), Fonts(font_dir))


def _render(i: int) -> bytes:
    """Render frame i as raw RGB bytes."""
    return _TIMELINE.frame(i / FPS).tobytes()


class Renderer:
    """Command-line entry: renders stills, or the MP4 through ffmpeg and a GIF preview from it."""

    def __init__(self, args):
        """Store options."""
        self.args = args
        self.font_dir = Path(args.fonts).resolve() if args.fonts else None

    def stills(self, times: list):
        """Write PNG stills at the given times (seconds) to --tmp."""
        tl = Timeline(RepoData(), Fonts(self.font_dir))
        out = Path(self.args.tmp)
        out.mkdir(parents=True, exist_ok=True)
        for t in times:
            img = tl.frame(t)
            if self.args.still_width:
                img = img.resize((self.args.still_width, int(self.args.still_width * H / W)), Image.LANCZOS)
            path = out / f"still_{t:06.2f}.png"
            img.save(path)
            print(path)
        print(f"video length: {tl.length:.2f} s")

    def video(self):
        """Render all frames in parallel and pipe them, in order, into ffmpeg."""
        tl_len = Timeline(RepoData(), Fonts(self.font_dir)).length
        n = int(round(tl_len * FPS))
        mp4 = REPO / self.args.video
        mp4.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
               "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", str(self.args.crf),
               "-tune", "animation", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)]
        enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        workers = self.args.workers or max(1, (os.cpu_count() or 2) - 2)
        with get_context("fork").Pool(workers, initializer=_init_worker, initargs=(self.font_dir,)) as pool:
            for k, buf in enumerate(pool.imap(_render, range(n), chunksize=4)):
                enc.stdin.write(buf)
                if k % 150 == 0:
                    print(f"frame {k}/{n}", flush=True)
        enc.stdin.close()
        enc.wait()
        print(f"wrote {mp4} ({n} frames, {n / FPS:.1f} s)")
        if self.args.gif:
            self.gif(mp4, REPO / self.args.gif)

    def gif(self, mp4: Path, gif: Path):
        """960 px GIF preview with a palette built from the video."""
        start, end = (float(v) for v in self.args.gif_range.split(",")) if self.args.gif_range else (0, None)
        trim = ["-ss", str(start)] + (["-to", str(end)] if end else [])
        vf = (f"fps={self.args.gif_fps},scale=960:-1:flags=lanczos,split[a][b];"
              "[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *trim, "-i", str(mp4), "-vf", vf, str(gif)], check=True)
        print(f"wrote {gif}")


def main():
    """Parse arguments and render."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fonts", help="folder with Unbounded[wght].ttf, Onest[wght].ttf, JetBrainsMono[wght].ttf")
    ap.add_argument("--video", default="docs/media/thesis-overview.mp4", help="MP4 path, relative to the repository root")
    ap.add_argument("--gif", default="docs/media/thesis-overview.gif", help="GIF path ('' to skip)")
    ap.add_argument("--gif-range", default="", help="'start,end' seconds of the video to use for the GIF")
    ap.add_argument("--gif-fps", type=int, default=10)
    ap.add_argument("--crf", type=int, default=21, help="x264 quality (lower = larger file)")
    ap.add_argument("--workers", type=int, default=0, help="render processes (default: CPU count - 2)")
    ap.add_argument("--stills", default="", help="comma-separated times in seconds: write PNG stills instead of the video")
    ap.add_argument("--still-width", type=int, default=0, help="downscale stills to this width")
    ap.add_argument("--tmp", default="render_stills", help="folder for stills")
    args = ap.parse_args()
    r = Renderer(args)
    if args.stills:
        r.stills([float(v) for v in args.stills.split(",")])
    else:
        r.video()


if __name__ == "__main__":
    main()
