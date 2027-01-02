"""Draw the README banner (assets/banner.png): a fox drawn as a scene graph, the title and the model families.

Everything is drawn from code, in the style of the OCRZoo banner. The only third-party asset is the DejaVu
font shipped with matplotlib (Bitstream Vera / DejaVu licence, free to use in images).

    python scripts/make_banner.py
"""

from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

S = 2  # supersampling factor
W, H = 1600, 520
FONTS = Path(matplotlib.get_data_path()) / "fonts/ttf"
BG, BG2 = (20, 44, 74), (26, 54, 90)
CREAM, SAND, AMBER, INK = (243, 234, 215), (196, 205, 216), (232, 163, 61), (13, 28, 48)
RUST, DARK = (190, 112, 44), (150, 84, 36)
FAMILIES = ["One-stage", "Two-stage", "Temporal", "Debiasing"]

# Fox head as a graph: nodes in head units (x right, y down); L/R nodes are mirrored.
HALF = {"ear": (0.80, -1.10), "in": (0.24, -0.52), "out": (0.88, -0.22), "cheek": (1.02, 0.22),
        "eye": (0.44, -0.04), "jaw": (0.58, 0.58), "muz": (0.24, 0.42)}
NODES = {"top": (0.0, -0.44), "bridge": (0.0, 0.10), "nose": (0.0, 0.92)}
for _n, (_x, _y) in HALF.items():
    NODES[_n + "L"], NODES[_n + "R"] = (-_x, _y), (_x, _y)
FACES = [(("ear", "in", "out"), RUST), (("in", "out", "eye"), AMBER), (("top", "in", "eye"), (222, 150, 56)),
         (("top", "eye", "bridge"), AMBER), (("out", "cheek", "eye"), RUST), (("cheek", "jaw", "eye"), CREAM),
         (("eye", "jaw", "muz"), (228, 218, 198)), (("eye", "muz", "bridge"), (222, 150, 56)),
         (("jaw", "nose", "muz"), CREAM), (("bridge", "muz", "nose"), DARK)]


def font(name, size):
    return ImageFont.truetype(str(FONTS / name), size * S)


def fox(img, cx, cy, r):
    d = ImageDraw.Draw(img)
    pos = {n: ((cx + x * r) * S, (cy + y * r) * S) for n, (x, y) in NODES.items()}
    edges = set()
    for names, col in FACES:
        for side in "LR":
            tri = [n if n in pos else n + side for n in names]
            d.polygon([pos[n] for n in tri], fill=col)
            edges |= {tuple(sorted((tri[i], tri[(i + 1) % 3]))) for i in range(3)}
    for a, b in sorted(edges):
        d.line([pos[a], pos[b]], fill=INK, width=4 * S)
    for n, (x, y) in pos.items():
        if n.startswith("eye"):  # eyes are detection boxes, as in OCRZoo
            for rad, fill, line, width in ((38, BG, CREAM, 6), (24, None, AMBER, 4)):
                q = rad * S
                d.ellipse([x - q, y - q, x + q, y + q], fill=fill, outline=line, width=width * S)
            q = 11 * S
            d.rectangle([x - q, y - q, x + q, y + q], outline=AMBER, width=4 * S)
            q = 5 * S
            d.ellipse([x - q, y - q, x + q, y + q], fill=CREAM)
        else:
            q = (17 if n == "nose" else 10) * S
            d.ellipse([x - q, y - q, x + q, y + q], fill=INK if n == "nose" else CREAM, outline=AMBER, width=4 * S)


def detection_corners(img, box, label):
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = (v * S for v in box)
    n = 34 * S
    for x, sx in ((x0, 1), (x1, -1)):
        for y, sy in ((y0, 1), (y1, -1)):
            d.line([(x + sx * n, y), (x, y), (x, y + sy * n)], fill=SAND, width=4 * S, joint="curve")
    d.text((x0 + 46 * S, y1 - 12 * S), label, font=font("DejaVuSansMono.ttf", 19), fill=SAND)


def text_block(img, x0):
    d = ImageDraw.Draw(img)
    title = font("DejaVuSans-Bold.ttf", 132)
    d.text((x0 * S, 96 * S), "M3", font=title, fill=CREAM)
    d.text((x0 * S + d.textlength("M3", font=title), 96 * S), "SGG", font=title, fill=AMBER)
    d.text((x0 * S, 262 * S), "Watch the video. Graph every relation.", font=font("DejaVuSans.ttf", 34), fill=SAND)
    f, x, y = font("DejaVuSansMono-Bold.ttf", 26), x0 * S, 350 * S
    for name in FAMILIES:
        w = d.textlength(name, font=f) + 44 * S
        d.rounded_rectangle([x, y, x + w, y + 58 * S], radius=12 * S, fill=CREAM, outline=AMBER, width=3 * S)
        d.text((x + 22 * S, y + 13 * S), name, font=f, fill=INK)
        x += w + 18 * S


def main(out=Path(__file__).resolve().parents[1] / "assets/banner.png"):
    img = Image.new("RGB", (W * S, H * S), BG)
    bg = ImageDraw.Draw(img)
    for i in range(0, W, 200):  # faint frame borders of the film strip
        bg.rectangle([i * S, 0, (i + 6) * S, H * S], fill=BG2)
    for y in (0, H - 36):  # perforated edges
        bg.rectangle([0, y * S, W * S, (y + 36) * S], fill=INK)
        for x in range(14, W, 40):
            bg.rounded_rectangle([x * S, (y + 10) * S, (x + 20) * S, (y + 26) * S], radius=4 * S, fill=BG2)
    fox(img, 300, 268, 168)
    detection_corners(img, (100, 62, 500, 448), "fox 0.99")
    text_block(img, 600)
    img.resize((W, H), Image.LANCZOS).save(out, optimize=True)
    print(out)


if __name__ == "__main__":
    main()
