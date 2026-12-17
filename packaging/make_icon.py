"""Draw the Spoletta icon: a loom shuttle crossing coloured scan lines.

python packaging/make_icon.py  ->  spoletta/icon.png, packaging/icon.ico
"""

import math
import os

from PIL import Image, ImageDraw

S = 1024                      # drawn large, then scaled down (antialiasing)
HERE = os.path.dirname(os.path.abspath(__file__))


def draw():
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    pad, r = 40, 190
    d.rounded_rectangle([pad, pad, S - pad, S - pad], r, fill=(22, 30, 52, 255))
    # scan lines: the colours of an SSTV picture forming
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([pad, pad, S - pad, S - pad], r, fill=255)
    lines = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ld = ImageDraw.Draw(lines)
    cols = [(64, 196, 255), (80, 220, 170), (250, 210, 80), (250, 140, 70),
            (235, 90, 110), (170, 110, 230)]
    top, h, gap = 230, 58, 34
    for i, c in enumerate(cols):
        y = top + i * (h + gap)
        ld.rectangle([pad, y, S - pad, y + h], fill=c + (255,))
    im.alpha_composite(Image.composite(lines, Image.new("RGBA", (S, S)), mask))
    # the thread left behind by the shuttle
    d = ImageDraw.Draw(im)
    d.line([(pad + 10, 820), (300, 700), (520, 520)], fill=(245, 240, 225, 255), width=14,
           joint="curve")
    # the shuttle: a pointed spindle, rotated
    ang = math.radians(-32)
    cx, cy, L, Wd = 560, 500, 360, 92
    pts = []
    for k in range(64):
        t = k / 63 * 2 - 1                       # -1..1 along the shuttle
        w = Wd * (1 - t * t) ** 0.8
        pts.append((t * L, w))
    pts += [(x, -y) for x, y in reversed(pts)]
    rot = [(cx + x * math.cos(ang) - y * math.sin(ang),
            cy + x * math.sin(ang) + y * math.cos(ang)) for x, y in pts]
    d.polygon(rot, fill=(196, 140, 82, 255), outline=(92, 58, 30, 255), width=10)
    # the bobbin window
    win = []
    for k in range(32):
        t = k / 31 * 2 - 1
        win.append((t * 150, 30 * (1 - t * t) ** 0.6))
    win += [(x, -y) for x, y in reversed(win)]
    d.polygon([(cx + x * math.cos(ang) - y * math.sin(ang),
                cy + x * math.sin(ang) + y * math.cos(ang)) for x, y in win],
              fill=(245, 240, 225, 255), outline=(92, 58, 30, 255), width=6)
    return im


if __name__ == "__main__":
    im = draw()
    png = im.resize((512, 512), Image.LANCZOS)
    png.save(os.path.join(HERE, "..", "spoletta", "icon.png"))
    im.resize((256, 256), Image.LANCZOS).save(
        os.path.join(HERE, "icon.ico"), sizes=[(16, 16), (24, 24), (32, 32), (48, 48),
                                                (64, 64), (128, 128), (256, 256)])
