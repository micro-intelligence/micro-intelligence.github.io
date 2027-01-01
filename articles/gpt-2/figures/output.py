"""Figures 9-13: next-token odds, layer-by-layer guesses, the loop, model sizes, parameters."""
from base import W, WHITE, Canvas, mix, show


NEXT = [(" floor", .0764), (" bed", .0653), (" couch", .0541), (" ground", .0521), (" edge", .0478),
        (" bench", .0316), (" table", .0315), (" sofa", .0288), (" other", .0199), (" back", .019)]


def fig_next(c):
    rh, top = 64, 130
    k = Canvas(top + rh * len(NEXT) + 90, c)
    k.rule(0)
    k.label((0, 48), "\"The cat sat on the\" - TOP 10 OF 50,257 NEXT-TOKEN PROBABILITIES")
    unit = 1000 / 0.08
    for i, (t, p) in enumerate(NEXT):
        y = top + i * rh
        k.text((250, y + 24), show(t), "bold", 34, "red" if i == 0 else "fg", "rm")
        k.box(290, y, 290 + p * unit, y + 48, fill="red" if i == 0 else "fg", line=None)
        k.text((290 + p * unit + 20, y + 24), f"{p * 100:.1f}%", "mono", 24, "fg", "lm")
    y = top + rh * len(NEXT) + 20
    k.text((0, y), "THESE TEN ADD UP TO 44%. THE OTHER 50,247 TOKENS SHARE THE REST.", "mono", 20, "muted")
    return k


LENS = [("EMBED", " destro", .622), ("01", " same", .703), ("02", " same", .887), ("03", " same", .954),
        ("04", " same", .932), ("05", " same", .879), ("06", " same", .75), ("07", " same", .528),
        ("08", " floor", .248), ("09", " ground", .233), ("10", " floor", .463), ("11", " floor", .333),
        ("12", " floor", .076)]


def fig_lens(c):
    rh, top = 58, 130
    k = Canvas(top + rh * len(LENS) + 110, c)
    k.rule(0)
    k.label((0, 48), "TOP GUESS AFTER EACH BLOCK, IF WE STOPPED THERE")
    k.text((0, top - 24), "AFTER", "mono", 18, "muted", "ls")
    k.text((170, top - 24), "TOP GUESS", "mono", 18, "muted", "ls")
    k.text((560, top - 24), "ITS PROBABILITY", "mono", 18, "muted", "ls")
    for i, (name, t, p) in enumerate(LENS):
        y = top + i * rh
        hot = t in (" floor", " ground")
        k.line([(0, y - 6), (W, y - 6)], "grid", 2)
        k.text((0, y + 22), name, "mono", 22, "muted", "lm")
        k.text((170, y + 22), show(t), "bold", 32, "red" if hot else "fg", "lm")
        k.box(560, y + 4, 560 + p * 900, y + 40, fill="red" if hot else "fg", line=None)
        k.text((560 + p * 900 + 16, y + 22), f"{p * 100:.0f}%", "mono", 22, "fg", "lm")
    y = top + rh * len(LENS) + 20
    k.text((0, y), "\"The cat sat on the ...\" - THE ANSWER SETTLES IN THE LAST THIRD OF THE STACK.", "mono", 20, "muted")
    k.text((0, y + 36), "THE FINAL ROW IS THE REAL OUTPUT. THE FINAL BLOCK SPREADS THE BET ACROSS MORE WORDS.", "mono", 20, "muted")
    return k


LOOP = ["The cat sat on the", " floor", ",", " and", " the", " cat", " was", " still", " asleep", "."]
LOOP_P = [None, .076, .261, .048, .128, .08, .086, .035, .124, .617]


def fig_loop(c):
    rh, top = 66, 130
    rows = len(LOOP) - 1
    k = Canvas(top + rh * rows + 80, c)
    k.rule(0)
    k.label((0, 48), "ONE TOKEN AT A TIME: EACH OUTPUT IS FED BACK IN")
    for r in range(rows):
        y = top + r * rh
        k.text((0, y + 24), f"{r + 1:02d}", "mono", 22, "muted", "lm")
        old = "".join(LOOP[: r + 1])
        new = LOOP[r + 1]
        k.text((80, y + 24), old, "bold", 32, "fg", "lm")
        x = 80 + k.width(old, "bold", 32) + 6
        w = k.width(show(new), "bold", 32) + 20
        k.box(x, y, x + w, y + 48, fill="red", line=None)
        k.text((x + w / 2, y + 24), show(new), "bold", 32, WHITE, "mm")
        k.text((W - 1, y + 24), f"{LOOP_P[r + 1] * 100:.1f}%", "mono", 22, "muted", "rm")
    k.text((0, top + rh * rows + 20), "ALWAYS TAKING THE TOP GUESS (GREEDY DECODING), GPT-2 SMALL, REAL OUTPUT", "mono", 20, "muted")
    return k


SIZES = [("SMALL", 12, 768, 12, "117M", "124M"), ("MEDIUM", 24, 1024, 16, "345M", "355M"),
         ("LARGE", 36, 1280, 20, "762M", "774M"), ("XL", 48, 1600, 25, "1,542M", "1,558M")]


def fig_sizes(c):
    k = Canvas(900, c)
    k.rule(0)
    k.label((0, 48), "THE FOUR GPT-2 MODELS, DRAWN TO SCALE")
    colw, base = 400, 660
    for i, (name, L, d, h, paper, code) in enumerate(SIZES):
        x = i * colw
        bw = d / 1600 * (colw - 40)
        lh = 10
        for j in range(L):
            yy = base - (j + 1) * lh
            k.box(x, yy, x + bw, yy + lh - 3, fill="red" if i == 3 else "fg", line=None)
        k.text((x, base + 40), name, "black", 44)
        k.text((x, base + 110), f"{L} LAYERS \u00b7 {d:,} WIDE", "mono", 20, "fg")
        k.text((x, base + 144), f"{h} HEADS", "mono", 20, "muted")
        k.text((x, base + 178), f"PAPER {paper} \u00b7 CODE {code}", "mono", 20, "muted")
    k.line([(0, base + 14), (W, base + 14)], w=4)
    return k


PARTS = [("TOKEN TABLE", 38597376, "red"), ("POSITIONS", 786432, "muted"), ("ATTENTION", 28348416, "fg"),
         ("MLP", 56669184, "fg"), ("NORMS", 38400, "muted")]


def fig_params(c):
    k = Canvas(520, c)
    k.rule(0)
    k.label((0, 48), "WHERE GPT-2 SMALL'S 124,439,808 NUMBERS LIVE")
    total = sum(p[1] for p in PARTS)
    x, y = 0, 140
    spans = []
    for name, n, col in PARTS:
        w = n / total * W
        fill = k.c["fg"] if name == "ATTENTION" else (mix(k.c["fg"], k.c["bg"], .35) if name == "MLP" else k.c[col])
        k.box(x, y, x + w, y + 120, fill=fill, line=None)
        spans.append((name, n, x, w))
        x += w
    # labels for the three big parts under their spans, the two tiny ones to the right margin
    for name, n, x0, w in spans:
        if w > 100:
            k.line([(x0 + 2, y + 130), (x0 + 2, y + 170)], w=3)
            k.text((x0 + 14, y + 180), name, "mono", 22, "fg")
            k.text((x0 + 14, y + 216), f"{n:,}", "bold", 34)
            k.text((x0 + 14, y + 262), f"{n / total * 100:.1f}%", "mono", 22, "muted")
    k.text((0, 470), "POSITION TABLE 786,432 (0.6%) \u00b7 LAYER NORMS 38,400 (<0.1%) - TOO THIN TO SEE", "mono", 20, "muted")
    return k
