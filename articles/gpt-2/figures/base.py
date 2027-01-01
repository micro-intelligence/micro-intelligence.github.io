"""Shared drawing helpers for the GPT-2 article figures: theme colours, fonts, a Canvas."""
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent.parent / "image"
W = 1600  # pixels; shown at 800 CSS px, so 2 image px = 1 CSS px

THEMES = {
    "light": dict(bg=(255, 255, 255), fg=(10, 10, 10), muted=(107, 107, 107), grid=(236, 236, 236), red=(255, 59, 0)),
    "dark": dict(bg=(11, 11, 11), fg=(242, 242, 242), muted=(138, 138, 138), grid=(27, 27, 27), red=(255, 77, 20)),
}
WHITE = (255, 255, 255)

FONTS = {
    "black": "/usr/share/fonts/redhat/RedHatDisplay-Black.otf",
    "bold": "/usr/share/fonts/redhat/RedHatDisplay-Bold.otf",
    "text": "/usr/share/fonts/redhat/RedHatText-Regular.otf",
    "mono": "/usr/share/fonts/google-noto/NotoSansMono-Medium.ttf",
}
_cache = {}


def font(kind, size):
    key = (kind, size)
    if key not in _cache:
        _cache[key] = ImageFont.truetype(FONTS[kind], size)
    return _cache[key]


def mix(a, b, t):
    """Blend colour a toward b by t in [0, 1]."""
    t = max(0.0, min(1.0, t))
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


class Canvas:
    def __init__(self, h, c):
        self.c = c
        self.im = Image.new("RGB", (W, h), c["bg"])
        self.d = ImageDraw.Draw(self.im)

    def text(self, xy, s, kind="mono", size=24, fill="fg", anchor="la"):
        col = self.c[fill] if isinstance(fill, str) else fill
        self.d.text(xy, s, font=font(kind, size), fill=col, anchor=anchor)

    def width(self, s, kind="mono", size=24):
        return self.d.textlength(s, font=font(kind, size))

    def box(self, x0, y0, x1, y1, fill=None, line="fg", w=4):
        f = None if fill is None else (self.c[fill] if isinstance(fill, str) else fill)
        o = None if line is None else (self.c[line] if isinstance(line, str) else line)
        self.d.rectangle([x0, y0, x1, y1], fill=f, outline=o, width=w if o else 0)

    def line(self, pts, fill="fg", w=4):
        self.d.line(pts, fill=self.c[fill] if isinstance(fill, str) else fill, width=w)

    def arrow(self, x0, y0, x1, y1, fill="fg", w=4, head=18):
        col = self.c[fill] if isinstance(fill, str) else fill
        ang = math.atan2(y1 - y0, x1 - x0)
        bx, by = x1 - head * math.cos(ang), y1 - head * math.sin(ang)
        self.d.line([(x0, y0), (bx, by)], fill=col, width=w)
        px, py = -math.sin(ang) * head * 0.55, math.cos(ang) * head * 0.55
        self.d.polygon([(x1, y1), (bx + px, by + py), (bx - px, by - py)], fill=col)

    def label(self, xy, s, fill="muted", size=22, anchor="la"):
        """Mono caps label in [ BRACKETS ]."""
        self.text(xy, f"[ {s} ]", "mono", size, fill, anchor)

    def rule(self, y, w=6):
        self.box(0, y, W - 1, y + w - 1, fill="fg", line=None)

    def save(self, name, theme):
        OUT.mkdir(exist_ok=True)
        self.im.save(OUT / f"{name}-{theme}.png", optimize=True)


def show(piece):
    """Make a token's leading space visible."""
    return piece.replace(" ", "\u00b7")
