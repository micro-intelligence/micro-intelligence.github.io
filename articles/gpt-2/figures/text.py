"""Figures 1-4: the black box, tokens, byte pair merges, embeddings."""
from base import W, WHITE, Canvas, mix, show


def fig_black_box(c):
    k = Canvas(560, c)
    k.rule(0)
    k.label((0, 56), "TEXT IN")
    k.text((0, 130), "The cat sat", "bold", 56)
    k.text((0, 200), "on the", "bold", 56)
    k.arrow(410, 250, 560, 250, w=6, head=26)
    k.box(590, 90, 1010, 410, fill="fg", line=None)
    k.text((800, 230), "GPT-2", "black", 96, "bg", "mm")
    k.text((800, 320), "124,439,808 NUMBERS", "mono", 22, "bg", "mm")
    k.arrow(1040, 250, 1190, 250, w=6, head=26)
    k.label((1230, 56), "TEXT OUT")
    k.text((1230, 130), "floor", "black", 72, "red")
    k.text((1230, 230), "7.6% LIKELY", "mono", 22, "muted")
    k.line([(0, 500), (W, 500)], w=2)
    k.text((0, 520), "THE BOX IS OPAQUE FROM OUTSIDE - WHAT FOLLOWS OPENS IT", "mono", 20, "muted")
    return k


TOKENS = [(32065, "Language"), (4981, " models"), (1100, " read"), (2420, " text"),
          (355, " as"), (16326, " tokens"), (13, ".")]


def fig_tokens(c):
    k = Canvas(420, c)
    k.rule(0)
    k.label((0, 48), "ONE SENTENCE, SEVEN TOKENS")
    x, y = 0, 130
    for tid, piece in TOKENS:
        s = show(piece)
        w = max(k.width(s, "bold", 44) + 44, 110)
        k.box(x, y, x + w, y + 110, w=4)
        k.text((x + w / 2, y + 55), s, "bold", 44, anchor="mm")
        k.text((x + w / 2, y + 150), str(tid), "mono", 24, "red", "mm")
        x += w + 14
    k.text((0, 340), "\u00b7 = A SPACE, KEPT AS PART OF THE TOKEN     RED = THE NUMBER THE MODEL ACTUALLY SEES", "mono", 20, "muted")
    return k


BPE_TRACE = [
    ["\u0120", "t", "o", "k", "e", "n", "i", "z", "a", "t", "i", "o", "n"],
    ["\u0120t", "o", "k", "e", "n", "i", "z", "a", "t", "i", "o", "n"],
    ["\u0120t", "o", "k", "e", "n", "i", "z", "a", "t", "i", "on"],
    ["\u0120t", "o", "k", "e", "n", "i", "z", "at", "i", "on"],
    ["\u0120t", "o", "k", "en", "i", "z", "at", "i", "on"],
    ["\u0120to", "k", "en", "i", "z", "at", "i", "on"],
    ["\u0120to", "k", "en", "i", "z", "at", "ion"],
    ["\u0120to", "k", "en", "i", "z", "ation"],
    ["\u0120to", "k", "en", "iz", "ation"],
    ["\u0120to", "k", "en", "ization"],
    ["\u0120to", "ken", "ization"],
    ["\u0120token", "ization"],
]


def fig_bpe(c):
    rows = BPE_TRACE
    rh, top = 66, 120
    k = Canvas(top + rh * len(rows) + 70, c)
    k.rule(0)
    k.label((0, 48), "BYTE PAIR ENCODING, ONE MERGE PER ROW")
    for r, pieces in enumerate(rows):
        y = top + r * rh
        new = None
        if r:
            prev = rows[r - 1]
            new = next(i for i in range(len(pieces)) if i >= len(prev) or pieces[i] != prev[i])
        k.text((0, y + 26), f"{r:02d}", "mono", 22, "muted", "lm")
        x = 80
        for i, p in enumerate(pieces):
            s = p.replace("\u0120", "\u00b7")
            w = k.width(s, "mono", 30) + 30
            if i == new:
                k.box(x, y, x + w, y + 52, fill="red", line=None)
                k.text((x + w / 2, y + 26), s, "mono", 30, WHITE, "mm")
            else:
                k.box(x, y, x + w, y + 52, w=3)
                k.text((x + w / 2, y + 26), s, "mono", 30, anchor="mm")
            x += w + 8
    y = top + rh * len(rows) + 10
    k.text((0, y), "13 SYMBOLS BECOME 2 TOKENS: \u00b7token (11241) + ization (1634)", "mono", 20, "muted")
    return k


# first 40 of 768 numbers: the " cat" row of the token table, and the row for position 1
CAT = [0.01, 0.037, 0.164, -0.219, 0.029, -0.098, -0.336, -0.075, 0.113, -0.095, -0.036, -0.197, -0.018, 0.034,
       0.098, -0.175, 0.052, -0.065, 0.01, 0.194, 0.268, 0.017, 0.003, -0.124, -0.04, 0.029, 0.029, 0.049, 0.045,
       -0.158, 0.021, 0.027, 0.125, -0.012, 0.069, 0.188, -0.315, 0.093, 0.022, -0.074]
POS1 = [0.024, -0.054, -0.095, -0.013, -0.01, 0.031, 0.051, 0.185, 0.044, 0.019, -0.042, -0.009, -0.039, 0.017,
        0.019, 0.042, -0.068, -0.035, 0.009, 0.683, 0.006, 0.015, -0.029, 0.125, 0.009, 0.006, 0.005, -0.023,
        -0.008, 0.021, 0.023, 0.044, 0.014, -0.044, 0.029, 0.089, 0.165, -0.0, 0.011, -0.045]


def strip(k, x, y, vals, cell=22, gap=3, h=70):
    """Draw a vector as cells: dark = large positive, light = large negative."""
    for i, v in enumerate(vals):
        t = 0.5 + max(-1, min(1, v / 0.35)) / 2
        cx = x + i * (cell + gap)
        k.box(cx, y, cx + cell, y + h, fill=mix(k.c["bg"], k.c["fg"], t), line=None)
    k.box(x - 6, y - 6, x + len(vals) * (cell + gap) + 3, y + h + 6, w=3)


def fig_embedding(c):
    k = Canvas(700, c)
    k.rule(0)
    k.label((0, 48), "TOKEN 3797 (\u00b7cat) BECOMES A LIST OF 768 NUMBERS")
    # the token table
    k.box(0, 130, 260, 640, w=4)
    for yy in range(150, 640, 24):
        k.line([(12, yy), (248, yy)], "grid", 2)
    k.box(0, 330, 260, 352, fill="red", line=None)
    k.text((130, 112), "50,257 ROWS", "mono", 20, "muted", "mm")
    k.text((130, 665), "768 COLUMNS", "mono", 20, "muted", "mm")
    k.arrow(270, 341, 350, 200, w=4)
    x0 = 380
    k.text((x0, 150), "\u00b7cat  (ROW 3797 OF THE TOKEN TABLE)", "mono", 22)
    strip(k, x0, 190, CAT)
    k.text((x0 + 540, 300), "+", "black", 64, anchor="mm")
    k.text((x0, 360), "POSITION 1  (ROW 1 OF THE POSITION TABLE, 1,024 ROWS)", "mono", 22)
    strip(k, x0, 400, POS1)
    k.line([(x0 - 6, 512), (W - 8, 512)], w=4)
    summed = [a + b for a, b in zip(CAT, POS1)]
    k.text((x0, 540), "WHAT ENTERS THE FIRST BLOCK", "mono", 22, "red")
    strip(k, x0, 580, summed, h=50)
    return k
