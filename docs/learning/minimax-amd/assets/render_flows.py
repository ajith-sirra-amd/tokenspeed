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
"""Render the guide's GitHub-compatible PNG/GIF illustrations.

Requires Pillow 11.3 and DejaVu Sans (the usual Linux font package).
Run: python docs/learning/minimax-amd/assets/render_flows.py
Pipeline card heights come from wrapped text measurements. Every card checks
that its label fits before drawing.
These are teaching sequences, not measured GPU timelines.
Still diagrams use a compact 480-pixel width; animations retain 640 pixels.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
FONTS = Path("/usr/share/fonts/truetype/dejavu")
WIDTH = 640
BG = "#f5f8fc"
INK = "#172b45"
BLUE = "#145cc5"
LINE = "#62758d"
GREEN = "#087866"


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(FONTS / name), size)


def wrap(text, face, width):
    lines = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split():
            if face.getlength(word) > width:
                raise ValueError(f"Word is wider than its box: {word}")
            candidate = f"{line} {word}".strip()
            if face.getlength(candidate) > width:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
    return lines


def label(draw, text, x, y, width, size=28, color=INK, bold=False):
    face = font(size, bold)
    lines = wrap(text, face, width)
    height = size + 10
    for line in lines:
        draw.text((x + width / 2, y), line, font=face, fill=color, anchor="mt")
        y += height
    return len(lines) * height


def card_height(text, width):
    return len(wrap(text, font(28), width - 32)) * 38 + 26


def card(draw, text, box, active):
    x, y, width, height = box
    if height < card_height(text, width):
        raise ValueError(f"Card is too short for its label: {text}")
    draw.rounded_rectangle(
        (x, y, x + width, y + height),
        radius=14,
        fill=BLUE if active else "white",
        outline=BLUE if active else LINE,
        width=3,
    )
    label(draw, text, x + 16, y + 15, width - 32, color="white" if active else INK)


def arrow(draw, points, color=LINE):
    draw.line(points, fill=color, width=4, joint="curve")
    x, y = points[-1]
    px, py = points[-2]
    if x == px:
        direction = 1 if y > py else -1
        triangle = [(x, y), (x - 8, y - direction * 12), (x + 8, y - direction * 12)]
    else:
        direction = 1 if x > px else -1
        triangle = [(x, y), (x - direction * 12, y - 8), (x - direction * 12, y + 8)]
    draw.polygon(triangle, fill=color)


def save(name, poster, frames):
    poster = poster.resize(
        (480, round(poster.height * 480 / poster.width)), Image.Resampling.LANCZOS
    )
    poster = poster.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    poster.save(OUT / f"{name}.png", optimize=True)
    if frames:
        frames[0].save(
            OUT / f"{name}.gif",
            save_all=True,
            append_images=frames[1:],
            duration=[2000] * (len(frames) - 1) + [3500],
            loop=0,
            disposal=2,
            optimize=True,
        )
    print(f"Rendered {name}: {poster.width} × {poster.height}")


def pipeline(name, title, texts, order, kind):
    boxes = []
    y = 150
    for text in texts:
        height = card_height(text, 480)
        boxes.append((80, y, 480, height))
        y += height + 40

    def render(active):
        image = Image.new("RGB", (WIDTH, y + 16), BG)
        draw = ImageDraw.Draw(image)
        label(draw, title, 20, 20, 600, size=32, bold=True)
        caption = (
            "Read from top to bottom" if active is None else "Blue = the current stage"
        )
        label(draw, caption, 20, 104, 600)
        for i, (text, box) in enumerate(zip(texts, boxes)):
            card(draw, text, box, i == active)
        edges = [(i, i + 1) for i in range(len(boxes) - 1)]
        if kind == "serving":
            edges = [(0, 1), (1, 2), (2, 3)]
        for a, b in edges:
            arrow(draw, [(320, boxes[a][1] + boxes[a][3]), (320, boxes[b][1] - 4)])
        if kind == "decoder":
            # The residual bypasses normalization/attention or normalization/FFN.
            for a, b, side, variable in [(0, 2, 32, "x"), (2, 4, 608, "h")]:
                start = boxes[a][1] + boxes[a][3] / 2
                end = boxes[b][1] + boxes[b][3] / 2
                edge = 80 if side < 320 else 560
                arrow(draw, [(edge, start), (side, start), (side, end), (edge, end)])
                draw.rectangle(
                    (
                        side - 16,
                        (start + end) / 2 - 24,
                        side + 16,
                        (start + end) / 2 + 24,
                    ),
                    fill=BG,
                )
                label(draw, variable, side - 16, (start + end) / 2 - 15, 32, bold=True)
        if kind == "serving":
            sample_y = boxes[2][1] + boxes[2][3] / 2
            decode_y = boxes[3][1] + boxes[3][3] / 2
            finish_y = boxes[4][1] + boxes[4][3] / 2
            arrow(
                draw, [(80, decode_y), (36, decode_y), (36, sample_y), (80, sample_y)]
            )
            arrow(
                draw,
                [(560, sample_y), (604, sample_y), (604, finish_y), (560, finish_y)],
            )
        return image

    save(name, render(None), [render(i) for i in order])


def experts():
    selected = {5, 34, 79, 117}
    titles = [
        "One token's vector arrives",
        "Router scores 128 experts",
        "Choose 4 routed experts",
        "Compute 4 + 1 outputs",
        "Mix routed + shared outputs",
    ]

    def render(stage):
        image = Image.new("RGB", (640, 864), BG)
        draw = ImageDraw.Draw(image)
        label(draw, "One MoE block", 20, 20, 600, size=32, bold=True)
        label(draw, titles[stage], 20, 78, 600)
        card(draw, "Input: 6144 numbers", (80, 138, 480, 68), stage == 0)
        card(draw, "Router: score → select", (80, 244, 480, 68), stage in (1, 2))
        arrow(draw, [(320, 206), (320, 240)])
        label(draw, "128 routed experts", 20, 340, 600, bold=True)
        for i in range(128):
            x, y = 83 + (i % 16) * 30, 398 + (i // 16) * 30
            chosen = stage >= 2 and i in selected
            draw.rounded_rectangle(
                (x, y, x + 24, y + 24),
                radius=4,
                fill=BLUE if chosen else "#d4deeb",
                outline=BLUE if chosen else LINE,
            )
        label(draw, "Each square = one expert", 20, 654, 600)
        card(draw, "+ 1 shared expert (always)", (40, 710, 560, 68), stage >= 3)
        label(
            draw,
            "Weighted routed sum + shared",
            20,
            804,
            600,
            color=GREEN if stage == 4 else INK,
        )
        return image

    save("expert-routing", render(4), [render(i) for i in range(5)])


def main():
    pipeline(
        "model-overview",
        "From prompt to next token",
        [
            "Token IDs → embedding\n6144 numbers per position",
            "Blocks 1–3\nSparse attention + dense FFN",
            "Blocks 4–60\nSparse attention + MoE FFN",
            "Final norm + projection\nScores for 200064 token IDs",
            "Choose the next token",
        ],
        [],
        "model",
    )
    pipeline(
        "decoder-block",
        "One decoder block",
        [
            "Incoming vector: x",
            "a = Attention(Norm(x))",
            "Add: h = x + a",
            "f = FFN(Norm(h))",
            "Add: y = h + f",
            "Send y to the next block",
        ],
        list(range(6)),
        "decoder",
    )
    experts()
    pipeline(
        "serving-loop",
        "One request, ordinary decode",
        [
            "Tokenize + match prefix\nReuse stored prefix KV",
            "Prefill uncached prompt\nProduce first-token scores",
            "Choose + stream a token\nStop? Exit on the right",
            "Continue? Decode that token\nLoop left to choose the next",
            "Finished or cancelled\nRelease request resources",
        ],
        [0, 1, 2, 3, 2, 3, 2, 4],
        "serving",
    )


if __name__ == "__main__":
    main()
