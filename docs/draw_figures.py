"""Draws the README figures: docs/architecture.png and docs/benchmarks.png.

Needs Fira Sans and JetBrains Mono visible to fontconfig and rsvg-convert on PATH (it falls back
per glyph for the few symbols Fira lacks):

    python3 docs/draw_figures.py

Benchmark figures for other models are their published numbers, sources in README.md.
"""

import subprocess
import sys
from html import escape
from pathlib import Path

BG = "#0b0f17"
PANEL = "#111722"
EDGE = "#263042"
TEXT = "#e6e9ef"
MUTED = "#8b95a7"
WIRE = "#5b6678"
ACCENT = "#ff8a4c"
SANS = "Fira Sans"
MONO = "JetBrains Mono"
TONE = {
    "amber": "#f5b544",
    "sky": "#4cb8f5",
    "green": "#3fd49a",
    "orange": "#ff8a4c",
    "pink": "#f472b6",
    "violet": "#a78bfa",
    "slate": "#8b95a7",
}


class Svg:
    def __init__(self, w: int, h: int) -> None:
        self.w, self.h = w, h
        self.out: list[str] = [f'<rect width="{w}" height="{h}" fill="{BG}"/>']

    def text(self, x, y, t, size=18, weight=400, anchor="middle", color=TEXT, font=SANS, rot=0):
        r = f' transform="rotate({rot} {x} {y})"' if rot else ""
        self.out.append(
            f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}" fill="{color}"{r}>{escape(t)}</text>'
        )

    def rect(self, x, y, w, h, fill, stroke="none", sw=1.5, rx=12, dash=None, op=1.0):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.out.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
            f'fill-opacity="{op}" stroke="{stroke}" stroke-width="{sw}"{d}/>'
        )

    def node(self, x, y, w, h, tone, title, sub="", mono=False, dash=None):
        c = TONE[tone]
        self.rect(x, y, w, h, PANEL)
        self.rect(x, y, w, h, c, stroke=c, op=0.10, dash=dash)
        self.rect(x, y + 14, 4, h - 28, c, rx=2)
        lines = sub if isinstance(sub, list) else ([sub] if sub else [])
        y0 = y + h / 2 - len(lines) * 11 + 7
        self.text(x + w / 2, y0, title, 19, 600)
        for i, s in enumerate(lines):
            self.text(x + w / 2, y0 + 24 + i * 22, s, 14, color=MUTED, font=MONO if mono else SANS)

    def wire(self, pts, color=WIRE, dash=None, sw=2.0, head=True):
        d = " ".join(f"{'M' if i == 0 else 'L'}{x},{y}" for i, (x, y) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        mk = f' marker-end="url(#h{color[1:]})"' if head else ""
        self.out.append(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" '
            f'stroke-linejoin="round"{da}{mk}/>'
        )

    def save(self, path: Path) -> None:
        heads = "".join(
            f'<marker id="h{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
            f'fill="{c}"/></marker>'
            for c in {WIRE, ACCENT, *TONE.values()}
        )
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}"><defs>{heads}</defs>' + "\n".join(self.out)
        ) + "</svg>"
        tmp = path.with_suffix(".svg")
        tmp.write_text(svg)
        subprocess.run(["rsvg-convert", "-z", "1.5", str(tmp), "-o", str(path)], check=True)
        tmp.unlink()


def group(s: Svg, x, y, w, h, title, right=""):
    s.rect(x, y, w, h, PANEL, stroke=EDGE, sw=1.5, rx=18)
    s.text(x + 24, y + 34, title, 20, 600, anchor="start")
    if right:
        s.text(x + w - 24, y + 34, right, 15, anchor="end", color=MUTED)


def architecture(path: Path) -> None:
    s = Svg(1880, 1250)
    s.text(40, 56, "STREAM ASR v3.0", 34, 700, anchor="start")
    s.text(318, 56, "streaming transducer + LM rescoring", 20, anchor="start", color=MUTED)

    # acoustic model
    group(
        s, 30, 90, 1230, 1130, "Acoustic model · 64.9 M", "one set of weights, offline + streaming"
    )
    s.node(60, 145, 200, 66, "amber", "audio", "16 kHz mono")
    s.wire([(260, 178), (318, 178)])
    s.node(320, 145, 240, 66, "amber", "log-mel", "80 bins · 10 ms hop")
    s.node(
        620, 145, 300, 66, "orange", "MUSAN noise", "p 0.5 · SNR 10–20 dB · train only", dash="6 5"
    )
    s.wire([(618, 178), (562, 178)], color=TONE["orange"], dash="6 5")
    s.text(1235, 170, "320 ms chunks · 5.12 s left context", 15, anchor="end", color=ACCENT)
    s.text(1235, 192, "6.9 MB key cache, same output as offline", 15, anchor="end", color=ACCENT)
    s.wire([(440, 211), (440, 245), (175, 245), (175, 337)])

    # encoder
    s.rect(50, 270, 1190, 540, BG, stroke=EDGE, sw=1.2, rx=16, dash="5 6")
    s.text(74, 302, "S2 encoder · 62.8 M", 18, 600, anchor="start")
    s.text(1216, 302, "trained on random chunk × left-context masks", 14, anchor="end", color=MUTED)
    for y, lab in ((392, "25 Hz · d 320"), (470, "12.5 Hz · d 512")):
        s.text(1216, y, lab, 14, anchor="end", color=TONE["sky"], font=MONO)
    s.text(770, 792, "6.25 Hz · d 640", 14, color=TONE["sky"], font=MONO)
    for y in (440, 610):
        s.wire([(66, y), (1224, y)], color=EDGE, dash="4 8", sw=1.2, head=False)

    s.node(70, 340, 220, 72, "sky", "CMVN", "mean fill · pad to 16")
    s.wire([(290, 376), (338, 376)])
    s.node(340, 340, 250, 72, "green", "DwSep subsampling", "×4 → rms_norm")
    s.wire([(590, 376), (638, 376)])
    s.node(640, 340, 210, 72, "green", "S0", "4 blocks")

    s.wire([(745, 412), (745, 486)])
    s.text(756, 456, "pool ÷2", 14, anchor="start", color=ACCENT)
    s.node(640, 488, 210, 72, "green", "S1", "8 blocks")

    s.node(330, 488, 240, 72, "pink", "inter-CTC head", "×0.25 · self-conditioning")
    s.wire([(638, 512), (572, 512)], color=TONE["pink"])
    s.wire([(572, 538), (638, 538)], color=TONE["pink"], dash="5 5")
    s.text(605, 580, "cond(softmax)", 13, color=TONE["pink"], font=MONO)

    s.wire([(745, 560), (745, 656)])
    s.text(756, 596, "pool ÷2", 14, anchor="start", color=ACCENT)
    s.node(640, 658, 260, 72, "orange", "S2", "linear 512 → 640 → 512", mono=True)

    s.wire([(850, 524), (943, 524)])
    s.text(896, 512, "skip", 14, color=ACCENT)
    s.wire([(900, 694), (966, 694), (966, 548)])
    s.text(976, 640, "upsample ×2", 14, anchor="start", color=ACCENT)
    s.out.append(
        f'<circle cx="966" cy="524" r="22" fill="{PANEL}" stroke="{WIRE}" stroke-width="2"/>'
    )
    s.text(966, 531, "+", 22, 600)
    s.wire([(988, 524), (1028, 524)])
    s.node(1030, 488, 190, 72, "green", "S3", "8 blocks")
    s.wire([(1125, 560), (1125, 846)])
    s.text(1135, 600, "rms_norm", 14, anchor="start", color=ACCENT, font=MONO)

    s.rect(70, 630, 520, 156, PANEL, stroke=EDGE, rx=12)
    s.text(92, 662, "Every block (20 in all)", 16, 600, anchor="start")
    for i, t in enumerate(
        [
            "rms_norm → gated QK-norm RoPE attn",
            "  x ← x + β ⊙ rms_norm(·)",
            "rms_norm → dwconv-k15 ⊙ silu MLP",
            "  x ← x + β ⊙ rms_norm(·)",
            "β = 0.05 + 0.95·σ(b): only learnable scale",
        ]
    ):
        s.text(92, 690 + i * 20, t, 13.5, anchor="start", color=MUTED, font=MONO)

    # heads
    s.node(1000, 848, 240, 72, "sky", "memory", "12.5 Hz · 80 ms / frame")
    s.wire([(1120, 920), (1120, 976)])
    s.node(1000, 978, 240, 72, "pink", "CTC head", "aux loss × 0.5")
    s.wire([(998, 884), (700, 884), (700, 976)])
    s.node(70, 978, 270, 72, "violet", "stateless predictor", "BPE-1024 + blank")
    s.wire([(340, 1014), (488, 1014)])
    s.node(490, 978, 260, 72, "green", "additive joiner", "17 cells / frame")
    s.wire([(998, 1014), (752, 1014)], color=ACCENT, dash="6 5")
    s.text(875, 1004, "sets the band", 14, color=ACCENT)
    s.text(875, 1040, "cumulative occupancy", 12, color=MUTED)
    s.wire([(560, 1050), (560, 1090), (380, 1090), (380, 1118)], dash="6 5")
    s.node(
        210,
        1120,
        340,
        72,
        "pink",
        "banded RNN-T loss",
        "rnnt + 0.5·ctc + 0.25·inter",
        mono=True,
        dash="6 5",
    )
    s.wire([(680, 1050), (680, 1090), (820, 1090), (820, 1118)])
    s.node(660, 1120, 330, 72, "green", "beam search, 10 hyps", "or label-looping greedy")
    s.wire([(990, 1156), (1285, 1156), (1285, 1010), (1318, 1010)])
    s.text(1140, 1146, "n-best", 14, color=ACCENT)

    # STREAM-LM
    group(s, 1300, 90, 550, 790, "STREAM-LM · 52.5 M")
    s.node(1400, 140, 350, 66, "amber", "hypothesis text", "decoded, then re-encoded")
    s.wire([(1575, 206), (1575, 246)])
    s.node(1400, 248, 350, 66, "violet", "8k unigram tokenizer", "[EOS] + pieces")
    s.wire([(1575, 314), (1575, 354)])
    s.node(1400, 356, 350, 62, "sky", "embedding", "untied")
    s.wire([(1575, 418), (1575, 458)])
    s.node(
        1350,
        460,
        450,
        190,
        "green",
        "16 × causal block · d 512",
        [
            "rms_norm → GQA attention",
            "8 q / 2 kv heads · QK-norm · RoPE",
            "value residual v + λ·v₀",
            "rms_norm → SwiGLU",
        ],
        mono=True,
    )
    s.wire([(1575, 650), (1575, 690)])
    s.node(1400, 692, 350, 66, "sky", "rms_norm → readout", "zero-init · 8,192 logits")
    s.text(1575, 810, "LibriSpeech-LM + FineWeb-Edu + cv-train", 14, color=MUTED)
    s.text(1575, 832, "2.29 B tokens, one pass", 14, color=MUTED)

    s.wire([(1460, 880), (1460, 966)])
    s.text(1472, 930, "lm log-prob", 14, anchor="start", color=ACCENT)
    s.node(
        1320,
        968,
        510,
        92,
        "orange",
        "n-best rescoring",
        "acoustic + α·lm − β·ilm + λ·len",
        mono=True,
    )
    s.wire([(1830, 1014), (1858, 1014), (1858, 172), (1752, 172)], color=ACCENT, dash="6 5")
    s.text(1870, 600, "each hypothesis", 14, color=ACCENT, rot=90)
    s.text(1700, 1090, "ilm: joiner with memory zeroed", 13, color=MUTED)
    s.wire([(1575, 1060), (1575, 1118)])
    s.node(1440, 1120, 270, 72, "green", "transcript", "A–Z · apostrophe · space")
    s.save(path)


# Benchmarks. Lower is better for every scored row. None = not published.
MODELS = [
    # name, org line, params M, train audio, streaming, clean off, other off, clean str, other str,
    # audio hours (None = unpublished), open training data, weights licence
    ("STREAM ASR v3.0", "this repo · + own LM", 64.9, "2.9 k h", "320 ms", 2.17, 4.90, 2.59, 6.42,
     2.9e3, "yes", "Apache-2.0"),
    ("Streaming Zipformer", "icefall · causal", 66.1, "960 h", "320 ms", None, None, 3.01, 7.69,
     960, "yes", "Apache-2.0"),
    ("FastConformer", "NVIDIA · cache-aware", 114, "NeMo ASRSet", "480 ms", None, None, None, 5.7,
     None, "partly", "CC-BY-4.0"),
    ("Zipformer-M", "icefall · offline only", 65.5, "960 h", "no", 2.21, 4.91, None, None,
     960, "yes", "Apache-2.0"),
    ("Moonshine base", "Useful Sensors · offline only", 61, "200 k h", "no", 3.23, 8.18, None, None,
     2e5, "partly", "MIT"),
    ("Parakeet TDT 0.6B v2", "NVIDIA · offline only", 600, "120 k h", "no", 1.69, 3.19, None, None,
     1.2e5, "partly", "CC-BY-4.0"),
    ("Whisper large-v3", "OpenAI · offline only", 1550, "5 M h", "no", 2.01, 3.91, None, None,
     5e6, "no", "MIT"),
]
# (label, unit, column); a None column starts a section.
ROWS = [
    ("Model facts", "", None),
    ("Parameters", "millions, × STREAM ASR", 2),
    ("Labelled training audio", "hours, × STREAM ASR", 3),
    ("Streaming", "chunk latency", 4),
    ("Open training data", "anyone can retrain it", 10),
    ("Weights licence", "", 11),
    ("Accuracy", "", None),
    ("LibriSpeech test-clean", "WER %, offline", 5),
    ("LibriSpeech test-other", "WER %, offline", 6),
    ("LibriSpeech test-clean", "WER %, streaming", 7),
    ("LibriSpeech test-other", "WER %, streaming", 8),
]
NO_LM = {5: "2.49 no LM", 6: "5.54 no LM", 7: "3.26 no LM", 8: "7.75 no LM"}
GOOD = {"yes", "Apache-2.0", "MIT", "320 ms"}


def ratio(v: float, ref: float) -> str:
    r = v / ref
    return "reference" if r == 1 else f"{r:.1f}×" if r < 10 else f"{r:,.0f}×"


def benchmarks(path: Path) -> None:
    lw, cw, rh, sh, top = 300, 212, 72, 44, 150
    w = 40 + lw + cw * len(MODELS) + 40
    n_sec = sum(c is None for _, _, c in ROWS)
    tbl_h = 70 + rh * (len(ROWS) - n_sec) + sh * n_sec
    s = Svg(w, top + tbl_h + 120)
    s.text(40, 56, "STREAM ASR v3.0 against published English ASR models", 28, 700, anchor="start")
    s.text(
        40,
        90,
        "Lowest WER per row is boxed. Other models' numbers are as published, greedy or beam "
        "without an external LM. Green marks an advantage for open, streaming use.",
        15,
        anchor="start",
        color=MUTED,
    )
    x0 = 40 + lw
    s.rect(40, top, w - 80, tbl_h, PANEL, stroke=EDGE, rx=10)
    s.rect(x0, top, cw, tbl_h, ACCENT, op=0.14, rx=0)
    s.rect(x0, top, cw, tbl_h, "none", stroke=ACCENT, sw=1.5, rx=0)
    # streaming peers sit next to STREAM ASR, offline-only models after a divider
    xd = x0 + 3 * cw
    s.wire([(xd, top + 12), (xd, top + tbl_h - 12)], color=WIRE, sw=1.5, dash="4 5", head=False)
    for i, m in enumerate(MODELS):
        cx = x0 + i * cw
        s.text(cx + 18, top + 32, m[0], 16, 600, anchor="start")
        s.text(cx + 18, top + 54, m[1], 13, anchor="start", color=MUTED)
    y = top + 70
    for label, unit, col in ROWS:
        s.wire([(40, y), (w - 40, y)], color=EDGE, sw=1, head=False)
        if col is None:
            s.text(60, y + 29, label.upper(), 13, 700, anchor="start", color=ACCENT)
            y += sh
            continue
        s.text(60, y + 32, label, 16, 600, anchor="start")
        if unit:
            s.text(60, y + 53, unit, 13, anchor="start", color=MUTED)
        vals = [m[col] for m in MODELS]
        scored = col >= 5 and col <= 8
        best = min(v for v in vals if isinstance(v, float)) if scored else None
        for i, v in enumerate(vals):
            cx = x0 + i * cw
            win = scored and v == best
            if win:
                fill = ACCENT if i == 0 else "#3a4354"
                s.rect(cx + 6, y + 6, cw - 12, rh - 12, fill, op=0.35 if i == 0 else 1, rx=6)
            sub = ""
            color = TEXT
            if v is None:
                t, color = "—", MUTED
            elif col == 2:
                t, sub = f"{v:g} M", ratio(v, MODELS[0][2])
            elif col == 3:
                t = v
                sub = ratio(MODELS[i][9], MODELS[0][9]) if MODELS[i][9] else "not published"
            elif scored:
                t = f"{v:.2f}%"
            else:
                t = v
                if col in (4, 10, 11):
                    color = TONE["green"] if v in GOOD else MUTED
            if i == 0 and col in NO_LM:
                sub = NO_LM[col]
            if i == 2 and col == 8:
                sub = "5.4 at 1040 ms"
            s.text(cx + 18, y + 32, t, 17, 700 if win else 400, anchor="start", color=color)
            if sub:
                s.text(cx + 18, y + 53, sub, 13, anchor="start", color=MUTED)
        y += rh
    fy = top + tbl_h + 36
    for i, t in enumerate(
        [
            "STREAM ASR: beam 10 + STREAM-LM rescoring (52.5 M), 37.8 h from scratch on one "
            "RTX 5070, LibriSpeech 960 h ×2 speed + Common Voice 1,934 h (CC0). Streaming: "
            "320 ms chunks, 5.12 s left context, one set of weights for both modes.",
            "Sources: icefall librispeech RESULTS.md, NVIDIA and Useful Sensors model cards, "
            "Moonshine paper (arXiv 2410.15608), Open ASR Leaderboard (Whisper large-v3).",
        ]
    ):
        s.text(40, fy + i * 24, t, 13.5, anchor="start", color=MUTED)
    s.save(path)


if __name__ == "__main__":
    here = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    architecture(here / "architecture.png")
    benchmarks(here / "benchmarks.png")
