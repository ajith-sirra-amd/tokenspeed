# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Render compact teaching animations, not measured performance timelines.

Run with Pillow and DejaVu Sans installed:
    python docs/learning/minimax-amd/assets/render_execution.py

Every text region is wrapped and checked against its available dimensions.
GIFs share a fixed palette to avoid flicker, hold each explanation for reading,
and loop after a longer final pause. No GPU, network, or model is needed.
"""

from pathlib import Path

from PIL import Image, ImageDraw
from render_flows import font, wrap

OUT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 840, 550
BG = "#f5f8fc"
INK = "#172b45"
BLUE = "#145cc5"
GREEN = "#087866"
ORANGE = "#aa5300"
RED = "#b83245"
MUTED = "#63758c"
PALE = "#dce5f1"
WHITE = "#ffffff"


def text(
    draw, value, x, y, width, height, size=21, color=INK, bold=False, center=False
):
    face = font(size, bold)
    lines = wrap(value, face, width)
    line_height = size + 8
    if len(lines) * line_height > height:
        raise ValueError(f"Text exceeds its region: {value!r}")
    for line in lines:
        px = x + (width - face.getlength(line)) / 2 if center else x
        bounds = draw.textbbox((px, y), line, font=face, anchor="lt")
        if bounds[0] < 0 or bounds[2] > WIDTH or bounds[3] > HEIGHT:
            raise ValueError(f"Text exceeds the canvas: {value!r}")
        draw.text((px, y), line, font=face, fill=color, anchor="lt")
        y += line_height


def box(draw, value, xy, fill=WHITE, color=INK, size=21):
    x, y, w, h = xy
    lines = wrap(value, font(size, True), w - 16)
    th = len(lines) * (size + 8)
    if th > h - 12:
        raise ValueError(f"Box too small: {value!r}")
    draw.rounded_rectangle((x, y, x + w, y + h), radius=9, fill=fill, outline=MUTED)
    text(draw, value, x + 8, y + (h - th) / 2, w - 16, th, size, color, True, True)


def board(title, subtitle, footer, stage, count):
    im = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(im)
    text(draw, title, 28, 20, 784, 40, 28, bold=True)
    text(draw, subtitle, 28, 70, 784, 64, 22)
    draw.rounded_rectangle((20, 426, 820, 516), radius=12, fill=WHITE)
    text(draw, footer, 36, 442, 768, 64, 21)
    for i in range(count):
        x = 28 + i * (784 / count)
        draw.rounded_rectangle(
            (x, 530, x + 784 / count - 8, 537),
            radius=3,
            fill=BLUE if i == stage else PALE,
        )
    return im, draw


def strip(draw, values, x, y, colors, w=58, h=48, gap=8):
    for i, (value, color) in enumerate(zip(values, colors, strict=True)):
        box(
            draw,
            str(value),
            (x + i * (w + gap), y, w, h),
            color,
            WHITE if color in (BLUE, GREEN, ORANGE, RED) else INK,
            19,
        )


def dot(draw, start, end, progress, color=BLUE):
    t = progress * progress * (3 - 2 * progress)
    x = start[0] + (end[0] - start[0]) * t
    y = start[1] + (end[1] - start[1]) * t
    draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color)


def palette():
    # Include the same antialiasing ramps in every frame; no per-frame color shifts.
    colors = [BG, INK, BLUE, GREEN, ORANGE, RED, MUTED, PALE, WHITE]
    rgb = [tuple(bytes.fromhex(c[1:])) for c in colors]
    entries = list(rgb)
    for fg in rgb[1:7]:
        for bg in (rgb[0], rgb[-1]):
            for step in range(1, 17):
                entries.append(
                    tuple(round(a + (b - a) * step / 17) for a, b in zip(fg, bg))
                )
    entries += [(0, 0, 0)] * (256 - len(entries))
    im = Image.new("P", (1, 1))
    im.putpalette([v for item in entries for v in item])
    return im


def save(name, count, render):
    frames, durations = [], []
    pal = palette()
    for stage in range(count):
        for step in range(7):
            frame = render(stage, step / 6)
            frames.append(frame.quantize(palette=pal, dither=Image.Dither.NONE))
            durations.append(
                100 if step < 6 else (3000 if stage == count - 1 else 1900)
            )
    path = OUT / f"{name}.gif"
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        disposal=1,
        optimize=True,
    )
    if path.stat().st_size > 500_000:
        raise ValueError(f"Animation is too large: {path}")
    print(f"{name}: {WIDTH}x{HEIGHT}, {path.stat().st_size // 1024} KiB")


def prefill_decode(stage, t):
    notes = [
        "The prompt arrives: four token IDs, no saved KV yet.",
        "Prefill processes prompt positions and stores their K and V.",
        "The last prompt position's logits produce output A.",
        "Decode consumes A, reads history, and appends KV(A).",
        "That decode step produces B; the next step consumes B.",
        "Decode consumes B, appends KV(B), and produces C.",
    ]
    im, d = board(
        "Prefill once, then extend the answer",
        notes[stage],
        "Prefill: many prompt rows. Ordinary decode: one new row per request.\nOutput A does not enter KV until a later forward consumes it.",
        stage,
        6,
    )
    text(d, "Prompt", 28, 155, 130, 32, bold=True)
    strip(d, ["P1", "P2", "P3", "P4"], 182, 149, [BLUE if stage == 1 else PALE] * 4)
    text(d, "Stored KV", 28, 246, 145, 32, bold=True)
    n = [0, 4, 4, 5, 5, 6][stage]
    strip(
        d,
        ["P1", "P2", "P3", "P4", "A", "B"],
        182,
        232,
        [GREEN if i < n else WHITE for i in range(6)],
    )
    text(d, "Output", 28, 336, 130, 32, bold=True)
    emitted = [0, 0, 1, 1, 2, 3][stage]
    strip(
        d, ["A", "B", "C"], 182, 320, [BLUE if i < emitted else WHITE for i in range(3)]
    )
    if stage == 1:
        dot(d, (211, 208), (409, 208), t)
    if stage in (3, 5):
        ix = 4 if stage == 3 else 5
        dot(d, (211 + (ix - 4) * 66, 312), (211 + ix * 66, 289), t)
    text(
        d,
        "Green = saved KV     Blue = current computation or emitted output",
        28,
        386,
        784,
        30,
        18,
    )
    return im


def continuous_batching(stage, t):
    rows = [
        [("A", "D", 1), ("B", "D", 1), ("C", "P", 4)],
        [("A", "D", 1), ("B", "D", 1), ("C", "P", 4)],
        [("A", "D", 1), ("C", "P", 4), ("D", "P", 1)],
        [("A", "D", 1), ("C", "D", 1), ("D", "P", 3)],
        [("C", "D", 1), ("D", "D", 1), ("E", "P", 4)],
    ]
    notes = [
        "Round 1: A and B decode; C processes prompt positions 0–3.",
        "Round 2: C processes positions 4–7; B then finishes.",
        "Round 3: D enters; C finishes its 12-token prompt.",
        "Round 4: C now decodes; D finishes its prompt; A finishes.",
        "Round 5: E enters while C and D continue decoding.",
    ]
    im, d = board(
        "Continuous batching: refill free places",
        notes[stage],
        "Toy budget: at most 6 token rows per round. P = prefill; D = decode.\nA request can leave without waiting for the whole batch to finish.",
        stage,
        5,
    )
    packed = []
    for i, (req, kind, n) in enumerate(rows[stage]):
        y = 144 + i * 65
        text(d, f"Request {req}", 28, y + 12, 158, 32, bold=True)
        color = BLUE if kind == "D" else GREEN
        strip(d, [kind] * n, 220, y, [color] * n)
        packed.extend([(req, color)] * n)
    text(d, "Packed rows", 28, 363, 178, 32, bold=True)
    strip(d, [v for v, _ in packed], 220, 350, [c for _, c in packed])
    dot(d, (220, 412), (220 + 66 * len(packed) - 8, 412), t)
    return im


def prefix_reuse(stage, t):
    notes = [
        "Request A computes ten prompt positions and leaves reusable KV.",
        "Request B has the same first seven token IDs and a new suffix.",
        "Match compatible resident prefix state: reuse those seven positions.",
        "Compute the three new suffix positions; retain the shared prefix.",
        "Decode still reads relevant history, including the reused prefix.",
    ]
    im, d = board(
        "Prefix reuse: keep the preparation",
        notes[stage],
        "7 shared positions / 10 prompt positions = 70% potential reuse.\nToy granularity: one token. Real hits depend on blocks and residency.",
        stage,
        5,
    )
    labels = [str(i) for i in range(1, 8)]
    text(d, "A", 30, 169, 36, 30, bold=True)
    strip(d, labels + ["a", "b", "c"], 89, 150, [GREEN] * 10, w=61, gap=10)
    text(d, "B", 30, 269, 36, 30, bold=True)
    colors = ([GREEN] * 7 if stage >= 2 else [PALE] * 7) + (
        [BLUE] * 3 if stage >= 3 else [WHITE] * 3
    )
    strip(d, labels + ["x", "y", "z"], 89, 250, colors, w=61, gap=10)
    text(d, "Same prefix: eligible for reuse", 89, 316, 492, 60, 22, color=GREEN)
    text(d, "New suffix", 600, 316, 197, 60, 22, color=BLUE)
    if stage == 2:
        for i in range(7):
            dot(d, (119 + i * 71, 207), (119 + i * 71, 242), t, GREEN)
    if stage == 3:
        dot(d, (616, 310), (788, 310), t)
    if stage == 4:
        dot(d, (89, 398), (796, 398), t)
        text(d, "Read cached history for the new query", 105, 369, 666, 30, 20)
    return im


def paged_kv(stage, t):
    im, d = board(
        "Paged KV: look up the room number",
        f"Logical block {stage} maps to physical block {[7, 2, 11][stage]}.",
        "35 positions / 16 slots per block → ceil(35 / 16) = 3 blocks.\nThe last block uses 3 slots. Looking up a page does not move its KV.",
        stage,
        3,
    )
    text(d, "Logical blocks", 28, 145, 180, 32, bold=True)
    strip(
        d,
        [0, 1, 2],
        250,
        135,
        [BLUE if i == stage else PALE for i in range(3)],
        w=100,
        gap=50,
    )
    text(d, "Block table", 28, 227, 180, 32, bold=True)
    strip(
        d,
        [7, 2, 11],
        250,
        215,
        [GREEN if i == stage else WHITE for i in range(3)],
        w=100,
        gap=50,
    )
    text(d, "Physical pool", 28, 330, 180, 60, bold=True)
    # Memory is drawn in physical-ID order; the logical request need not be contiguous.
    physical = [2, 7, 11]
    for i, page in enumerate(physical):
        active = page == [7, 2, 11][stage]
        label = {7: "7\n0–15", 2: "2\n16–31", 11: "11\n32–34"}[page]
        box(
            d,
            label,
            (230 + 180 * i, 318, 144, 88),
            GREEN if active else WHITE,
            WHITE if active else INK,
            20,
        )
    source_x = 300 + stage * 150
    target_x = 302 + physical.index([7, 2, 11][stage]) * 180
    d.line([(source_x, 270), (target_x, 311)], fill=MUTED, width=2)
    dot(d, (source_x, 270), (target_x, 311), t)
    return im


def sparse_attention(stage, t):
    scores = [0.2, 0.9, 0.4, 0.1, 0.3, 0.8, 0.2, 0.1]
    notes = [
        "A new query needs information from a long history.",
        "The indexer scores candidate context blocks.",
        "Select the two highest scores in this toy example.",
        "Main attention reads the selected blocks' keys and values.",
        "Combine information from those blocks into the query's update.",
    ]
    im, d = board(
        "Sparse attention: find, then read",
        notes[stage],
        "Index state chooses WHERE; main KV supplies WHAT to read.\nTop-2 is a toy choice, not MiniMax's configured top-k.",
        stage,
        5,
    )
    text(d, "Index scores", 28, 145, 174, 58, bold=True)
    for i, value in enumerate(scores):
        x = 221 + i * 70
        h = value * 100 if stage >= 1 else 10
        color = BLUE if stage >= 2 and i in (1, 5) else PALE
        d.rounded_rectangle((x, 257 - h, x + 48, 257), radius=4, fill=color)
        text(d, str(i), x, 268, 48, 28, 18, center=True)
    text(d, "Main KV\nblocks", 28, 323, 174, 64, bold=True)
    strip(
        d,
        list(range(8)),
        211,
        314,
        [GREEN if stage >= 3 and i in (1, 5) else WHITE for i in range(8)],
        w=59,
        gap=11,
    )
    if stage == 1:
        dot(d, (222, 300), (760, 300), t)
    if stage == 3:
        for i in (1, 5):
            dot(d, (240 + 70 * i, 303), (240 + 70 * i, 312), t, GREEN)
    if stage == 4:
        text(
            d,
            "Read selected history → weighted context update",
            210,
            388,
            595,
            32,
            20,
            color=GREEN,
        )
    return im


def graph_replay(stage, t):
    notes = [
        "Without a graph, the host submits each kernel separately.",
        "Capture a compatible execution structure during setup.",
        "Refresh input values and metadata at the expected addresses.",
        "Replay submits the structure once; kernels compute fresh results.",
    ]
    im, d = board(
        "Graph replay saves repeated launch work",
        notes[stage],
        "Replay saves a launch plan; the GPU still computes the answer.\nToy widths show launch gaps, not a measured speedup.",
        stage,
        4,
    )
    text(d, "Separate\nlaunches", 28, 153, 154, 66, bold=True)
    text(d, "Graph\nreplay", 28, 279, 154, 66, bold=True)
    for i, name in enumerate(["K1", "K2", "K3"]):
        box(d, name, (235 + i * 175, 150, 110, 48), PALE)
        if stage >= 1:
            box(
                d,
                name,
                (235 + i * 115, 278, 110, 48),
                BLUE if stage == 3 else PALE,
                WHITE if stage == 3 else INK,
            )
    for x in (215, 390, 565):
        d.line([(x, 128), (x, 147)], fill=ORANGE, width=6)
    text(
        d,
        "Host launch markers; gaps may be exposed",
        207,
        217,
        600,
        30,
        20,
        color=ORANGE,
    )
    if stage >= 1:
        d.line([(215, 256), (215, 276)], fill=ORANGE, width=6)
    if stage == 0:
        dot(d, (235, 207), (695, 207), t)
    if stage == 2:
        text(d, "Fresh input + stable buffers", 208, 373, 600, 32, 22, color=GREEN)
    if stage == 3:
        dot(d, (235, 350), (575, 350), t)
        text(
            d, "Same three computations; fewer host submissions", 208, 373, 600, 32, 20
        )
    return im


def cpu_gpu_overlap(stage, t):
    notes = [
        "Serial: prepare each batch, then execute it, then prepare the next.",
        "Overlap: prepare eligible future work while the current batch executes.",
    ]
    im, d = board(
        "Overlap: prepare the next order early",
        notes[stage],
        "Toy: 2 ms CPU prep + 8 ms GPU work. Three rounds: 30 vs 26 ms.\nOnly independent preparation overlaps; dependencies still apply.",
        stage,
        2,
    )
    scale, left = 18, 202
    for i, name in enumerate(
        ["Serial CPU", "Serial GPU", "Overlap CPU", "Overlap GPU"]
    ):
        text(d, name, 24, 154 + 64 * i, 168, 34, 20, bold=True)
    for i in range(3):
        x = left + i * 10 * scale
        box(d, str(i + 1), (x, 144, 2 * scale, 38), ORANGE, WHITE, 18)
        box(d, str(i + 1), (x + 2 * scale, 208, 8 * scale, 38), BLUE, WHITE, 18)
    if stage == 1:
        for i in range(3):
            start_cpu = [0, 2, 10][i]
            start_gpu = 2 + i * 8
            box(
                d,
                str(i + 1),
                (left + start_cpu * scale, 272, 2 * scale, 38),
                ORANGE,
                WHITE,
                18,
            )
            box(
                d,
                str(i + 1),
                (left + start_gpu * scale, 336, 8 * scale, 38),
                BLUE,
                WHITE,
                18,
            )
    for ms in (0, 10, 20, 30):
        text(d, str(ms), left + ms * scale - 15, 391, 50, 28, 18)
    text(d, "ms", 776, 391, 40, 28, 18)
    dot(
        d,
        (left, 132 if stage == 0 else 260),
        (left + (30 if stage == 0 else 26) * scale, 132 if stage == 0 else 260),
        t,
    )
    return im


def speculative_decoding(stage, t):
    notes = [
        "Draft proposes four tokens. None are committed yet.",
        "The target verifies the proposed positions together.",
        "Greedy toy case: accept A and B; reject X and its suffix Y.",
        "Commit A, B and target correction C; discard rejected reservations.",
    ]
    im, d = board(
        "Speculation: draft, check, commit",
        notes[stage],
        "Greedy example: commit 3 tokens. Stochastic rules differ.\nSimulated acceptance cannot establish model quality.",
        stage,
        4,
    )
    text(d, "Draft", 28, 159, 145, 34, bold=True)
    colors = [PALE] * 4 if stage < 2 else [GREEN, GREEN, RED, RED]
    strip(d, ["A", "B", "X", "Y"], 226, 142, colors, w=100, gap=30)
    text(d, "Target\ncheck", 28, 246, 172, 70, bold=True)
    if stage >= 1:
        strip(
            d,
            ["A", "B", "C", "—"],
            226,
            236,
            [GREEN, GREEN, BLUE, PALE] if stage >= 2 else [PALE] * 4,
            w=100,
            gap=30,
        )
    text(d, "Committed", 28, 360, 185, 32, bold=True)
    strip(
        d,
        ["A", "B", "C"],
        226,
        344,
        [GREEN if stage == 3 else WHITE] * 3,
        w=100,
        gap=30,
    )
    if stage == 1:
        dot(d, (226, 306), (720, 306), t)
    if stage == 3:
        dot(d, (276, 398), (536, 398), t, GREEN)
    return im


def decoder_update(stage, t):
    notes = [
        "Keep the incoming representation; call one toy coordinate x = 10.",
        "Attention computes an update: +2 for this coordinate.",
        "First residual addition: h = x + update = 10 + 2 = 12.",
        "The FFN computes its update from h: -1 in this example.",
        "Second residual addition: y = h + update = 12 - 1 = 11.",
    ]
    im, d = board(
        "A decoder block revises, then revises again",
        notes[stage],
        "Residual = old value + update. Real states are vectors.\nToy updates summarize normalization and attention/FFN math.",
        stage,
        5,
    )
    for x, value, color in [
        (80, "x = 10", BLUE),
        (335, "h = 12", GREEN),
        (590, "y = 11", GREEN),
    ]:
        visible = x == 80 or (x == 335 and stage >= 2) or (x == 590 and stage >= 4)
        box(
            d,
            value if visible else "?",
            (x, 190, 170, 95),
            color if visible else WHITE,
            WHITE if visible else INK,
            28,
        )
    if stage >= 1:
        text(d, "+2", 260, 217, 65, 46, 29, bold=True, center=True)
        text(d, "Attention update", 60, 337, 305, 66, 23, color=BLUE, center=True)
    if stage >= 3:
        text(d, "-1", 517, 217, 65, 46, 29, bold=True, center=True)
        text(d, "FFN update", 474, 337, 305, 66, 23, color=GREEN, center=True)
    if stage == 2:
        dot(d, (80, 307), (505, 307), t)
    if stage == 4:
        dot(d, (335, 307), (760, 307), t, GREEN)
    return im


def main():
    for name, count, render in [
        ("prefill-decode", 6, prefill_decode),
        ("continuous-batching", 5, continuous_batching),
        ("prefix-reuse", 5, prefix_reuse),
        ("paged-kv", 3, paged_kv),
        ("sparse-attention", 5, sparse_attention),
        ("graph-replay", 4, graph_replay),
        ("cpu-gpu-overlap", 2, cpu_gpu_overlap),
        ("speculative-decoding", 4, speculative_decoding),
        ("decoder-update", 5, decoder_update),
    ]:
        save(name, count, render)


if __name__ == "__main__":
    main()
