"""Figures 5-8: the block stack, one block, one attention head, the MLP."""
from PIL import Image, ImageDraw

from base import W, WHITE, Canvas, font, mix, show


def fig_stack(c):
    k = Canvas(640, c)
    k.rule(0)
    k.label((0, 48), "GPT-2 SMALL, END TO END")
    y = 330  # the residual stream
    k.line([(150, y), (1390, y)], "fg", 10)
    k.box(0, y - 90, 150, y + 90, w=4)
    k.text((75, y - 24), "TOKENS", "mono", 20, anchor="mm")
    k.text((75, y + 16), "+ POS", "mono", 20, anchor="mm")
    x = 200
    for i in range(12):
        k.box(x, y - 150, x + 66, y + 150, fill="bg", w=4)
        k.text((x + 33, y), f"{i + 1:02d}", "mono", 22, anchor="mm")
        x += 82
    k.box(1200, y - 60, 1280, y + 60, fill="bg", w=4)
    k.text((1240, y), "NORM", "mono", 20, anchor="mm")
    k.arrow(1390, y, 1440, y, w=10, head=30)
    k.box(1450, y - 90, W - 1, y + 90, fill="red", line=None)
    k.text((1525, y - 20), "NEXT", "mono", 22, WHITE, "mm")
    k.text((1525, y + 18), "TOKEN", "mono", 22, WHITE, "mm")
    k.text((200, y - 190), "12 IDENTICAL BLOCKS, EACH WITH ITS OWN WEIGHTS", "mono", 20, "muted")
    k.text((1240, y + 90), "FINAL", "mono", 18, "muted", "mm")
    k.text((1240, y + 114), "NORM", "mono", 18, "muted", "mm")
    k.text((200, y + 190), "THICK LINE = THE RESIDUAL STREAM: 768 NUMBERS PER TOKEN, CARRIED LEFT TO RIGHT", "mono", 20, "muted")
    k.text((200, y + 224), "EACH BLOCK READS FROM IT AND ADDS ITS RESULT BACK", "mono", 20, "muted")
    return k


def fig_block(c):
    k = Canvas(600, c)
    k.rule(0)
    k.label((0, 48), "INSIDE ONE BLOCK")
    y = 470
    k.line([(0, y), (W - 40, y)], "fg", 10)
    k.arrow(W - 60, y, W - 1, y, w=10, head=30)
    k.text((0, y + 40), "IN: 768 PER TOKEN", "mono", 20, "muted")
    k.text((W - 1, y + 40), "OUT: 768 PER TOKEN", "mono", 20, "muted", "ra")

    def branch(x0, name, hot):
        top = 170
        k.line([(x0, y), (x0, top + 50)], w=4)
        k.box(x0 - 20, top, x0 + 170, top + 100, fill="bg", w=4)
        k.text((x0 + 75, top + 50), "NORM", "mono", 22, anchor="mm")
        k.arrow(x0 + 170, top + 50, x0 + 230, top + 50)
        k.box(x0 + 230, top, x0 + 530, top + 100, fill="red" if hot else "fg", line=None)
        k.text((x0 + 380, top + 50), name, "bold", 36, WHITE if hot else "bg", "mm")
        k.line([(x0 + 530, top + 50), (x0 + 600, top + 50)], w=4)
        k.arrow(x0 + 600, top + 48, x0 + 600, y - 34)
        k.d.ellipse([x0 + 570, y - 30, x0 + 630, y + 30], fill=k.c["bg"], outline=k.c["fg"], width=4)
        k.text((x0 + 600, y - 2), "+", "black", 44, anchor="mm")

    branch(80, "ATTENTION", True)
    branch(830, "MLP", False)
    k.text((310, 310), "TOKENS LOOK AT EARLIER TOKENS", "mono", 18, "muted")
    k.text((1060, 310), "EACH TOKEN THINKS ALONE", "mono", 18, "muted")
    return k


ATT_TOKENS = ["The", " animal", " didn", "'t", " cross", " the", " street", " because", " it", " was", " too", " tired"]
ATT = [[1.0], [0.9, 0.1], [0.1, 0.89, 0.01], [0.16, 0.8, 0.04, 0.01], [0.09, 0.87, 0.02, 0.0, 0.01],
       [0.62, 0.28, 0.03, 0.01, 0.06, 0.01], [0.59, 0.28, 0.03, 0.02, 0.04, 0.03, 0.01],
       [0.12, 0.2, 0.07, 0.02, 0.48, 0.06, 0.02, 0.03], [0.09, 0.85, 0.02, 0.0, 0.01, 0.01, 0.0, 0.01, 0.02],
       [0.15, 0.56, 0.01, 0.0, 0.01, 0.01, 0.01, 0.04, 0.17, 0.05],
       [0.29, 0.17, 0.01, 0.0, 0.02, 0.01, 0.01, 0.07, 0.21, 0.15, 0.05],
       [0.06, 0.34, 0.0, 0.0, 0.01, 0.0, 0.01, 0.01, 0.47, 0.06, 0.01, 0.03]]


def rotated_text(k, s, size, fill):
    f = font("mono", size)
    w = int(k.width(s, "mono", size)) + 4
    tile = Image.new("RGBA", (w, size + 10), (0, 0, 0, 0))
    ImageDraw.Draw(tile).text((0, 0), s, font=f, fill=k.c[fill])
    return tile.rotate(90, expand=True)


def fig_attention(c):
    n, cell = len(ATT_TOKENS), 78
    left, top = 300, 330
    k = Canvas(top + n * cell + 110, c)
    k.rule(0)
    k.label((0, 48), "ONE ATTENTION HEAD (LAYER 5, HEAD 4) - REAL WEIGHTS")
    for j, t in enumerate(ATT_TOKENS):
        tile = rotated_text(k, show(t), 26, "red" if j == 1 else "fg")
        k.im.paste(tile, (left + j * cell + cell // 2 - tile.width // 2, top - 20 - tile.height), tile)
    for i, t in enumerate(ATT_TOKENS):
        y = top + i * cell
        k.text((left - 24, y + cell / 2), show(t), "mono", 26, "red" if i == 8 else "fg", "rm")
        for j in range(n):
            x = left + j * cell
            if j > i:
                k.line([(x + 14, y + cell - 14), (x + cell - 14, y + 14)], "grid", 3)
                continue
            v = ATT[i][j]
            hot = i == 8 and j == 1
            fill = k.c["red"] if hot else mix(k.c["bg"], k.c["fg"], v ** 0.6)
            k.box(x + 3, y + 3, x + cell - 3, y + cell - 3, fill=fill, line=None)
            if v >= 0.3:
                k.text((x + cell / 2, y + cell / 2), "1.0" if v > .995 else f"{v:.2f}"[1:], "mono", 20, WHITE if hot else "bg", "mm")
    k.box(left - 3, top - 3, left + n * cell + 3, top + n * cell + 3, w=4)
    y = top + n * cell + 34
    k.text((0, y), "ROWS = THE WORD DOING THE LOOKING     COLUMNS = THE WORD BEING LOOKED AT", "mono", 20, "muted")
    k.text((0, y + 36), "/ = MASKED: NO TOKEN MAY LOOK AT ONE THAT COMES AFTER IT", "mono", 20, "muted")
    return k


def fig_mlp(c):
    k = Canvas(640, c)
    k.rule(0)
    k.label((0, 48), "THE MLP (MULTI-LAYER PERCEPTRON): WIDEN, BEND, NARROW")
    rows = [("IN", 768, "fg"), ("WIDEN", 3072, "red"), ("OUT", 768, "fg")]
    unit = 1200 / 3072
    y = 140
    for i, (name, n, col) in enumerate(rows):
        k.text((0, y + 40), name, "mono", 22, "muted", "lm")
        k.box(200, y, 200 + n * unit, y + 80, fill=col, line=None)
        k.text((200 + n * unit + 24, y + 40), f"{n:,}", "bold", 40, anchor="lm")
        if i < 2:
            k.arrow(240, y + 90, 240, y + 140)
            k.text((270, y + 115), "\u00d7 768 \u00d7 3,072 WEIGHTS + GELU" if i == 0 else "\u00d7 3,072 \u00d7 768 WEIGHTS", "mono", 18, "muted", "lm")
        y += 150
    k.text((0, 590), "GELU (GAUSSIAN ERROR LINEAR UNIT) IS THE BEND BETWEEN THE TWO LAYERS", "mono", 20, "muted")
    return k
