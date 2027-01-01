"""The reveal: one pipeline diagram drawn at nine stages, from a closed black box to every part named.

Parts not yet explained merge into one filled box. The part named at the current step is red.
From stage 4 a panel below opens up one of the twelve blocks.
"""
from base import W, WHITE, Canvas

# key, label, width, what flows out of it for "The cat sat on the" (5 tokens)
PARTS = [
    ("text_in", "TEXT", 80, "5 WORDS"),
    ("tok", "TOKENIZE", 130, "5 NUMBERS"),
    ("emb", "EMBED", 110, "5 \u00d7 768"),
    ("blocks", "12 BLOCKS", 260, "5 \u00d7 768"),
    ("norm", "NORM", 90, "5 \u00d7 768"),
    ("unemb", "UNEMBED", 130, "50,257"),
    ("soft", "SOFTMAX", 130, "ODDS"),
    ("samp", "SAMPLE", 110, "1 NUMBER"),
    ("dec", "DECODE", 110, "\u00b7floor"),
    ("text_out", "TEXT", 80, ""),
]
GAP = (W - sum(p[2] for p in PARTS)) / (len(PARTS) - 1)

# stage: (title, parts revealed so far, parts new at this stage)
STAGES = [
    ("THE BLACK BOX", {"text_in", "text_out"}, set()),
    ("STEP 1 - TOKENIZE AND DECODE", {"tok", "dec"}, {"tok", "dec"}),
    ("STEP 2 - EMBED", {"emb"}, {"emb"}),
    ("STEP 3 - THE STACK OF BLOCKS", {"blocks"}, {"blocks"}),
    ("STEP 4 - ATTENTION", set(), {"attn"}),
    ("STEP 5 - THE MLP", set(), {"mlp"}),
    ("STEP 6 - BACK TO SCORES", {"norm", "unemb", "soft"}, {"norm", "unemb", "soft"}),
    ("STEP 7 - PICK ONE, REPEAT", {"samp"}, {"samp", "loop"}),
    ("THE BOX, OPENED", set(), set()),
]

Y0, Y1 = 190, 330  # the row of parts


def layout():
    x, out = 0.0, {}
    for key, label, w, flow in PARTS:
        out[key] = (x, x + w, label, flow)
        x += w + GAP
    return out


def draw_blocks(k, x0, x1, inside_known, hot):
    k.box(x0, Y0, x1, Y1, fill="red" if hot else None, line=None if hot else "fg", w=4)
    ink = WHITE if hot else "fg"
    n, pad = 12, 14
    bw = (x1 - x0 - 2 * pad) / n
    mid = (Y0 + Y1) / 2
    k.line([(x0 + 4, mid), (x1 - 4, mid)], ink, 6)
    for i in range(n):
        bx = x0 + pad + i * bw
        fill = k.c["bg"] if inside_known or hot else k.c["fg"]
        if hot:
            fill = k.c["red"]
        k.box(bx + 3, Y0 + 22, bx + bw - 3, Y1 - 22, fill=fill, line=ink, w=3)


def panel(k, pos, stage, attn_state, mlp_state):
    """One block, opened: norm, attention, add; norm, MLP, add."""
    bx0, bx1 = pos["blocks"][0], pos["blocks"][1]
    top, bot = 470, 800
    px0, px1 = 60, W - 60
    k.line([(bx0, Y1), (px0, top)], "muted", 2)
    k.line([(bx1, Y1), (px1, top)], "muted", 2)
    k.box(px0, top, px1, bot, w=3)
    k.text((px0 + 24, top + 24), "ONE BLOCK OF 12, OPENED", "mono", 18, "muted")
    y = bot - 90
    k.line([(px0 + 24, y), (px1 - 60, y)], "fg", 8)
    k.arrow(px1 - 70, y, px1 - 24, y, w=8, head=24)

    def half(x, name, state, note):
        t = top + 110
        k.line([(x, y), (x, t + 45)], w=4)
        k.box(x - 10, t, x + 140, t + 90, fill="bg", w=4)
        k.text((x + 65, t + 45), "NORM", "mono", 20, anchor="mm")
        k.arrow(x + 140, t + 45, x + 190, t + 45)
        col = {"hidden": "fg", "new": "red", "known": None}[state]
        k.box(x + 190, t, x + 470, t + 90, fill=col, line="fg" if col is None else None, w=4)
        ink = {"hidden": "bg", "new": WHITE, "known": "fg"}[state]
        k.text((x + 330, t + 45), "?" if state == "hidden" else name, "bold", 32, ink, "mm")
        if state != "hidden":
            k.text((x + 190, t - 14), note, "mono", 18, "muted", "ls")
        k.line([(x + 470, t + 45), (x + 540, t + 45)], w=4)
        k.arrow(x + 540, t + 45, x + 540, y - 28)
        k.d.ellipse([x + 514, y - 26, x + 566, y + 26], fill=k.c["bg"], outline=k.c["fg"], width=4)
        k.text((x + 540, y - 2), "+", "black", 38, anchor="mm")

    half(px0 + 90, "ATTENTION", attn_state, "12 HEADS \u00d7 64 \u00b7 LOOKS BACK ONLY")
    half(px0 + 770, "MLP", mlp_state, "768 \u2192 3,072 \u2192 768 \u00b7 GELU")


def fig_reveal(stage):
    def draw(c):
        title, _, new = STAGES[stage]
        shown = set().union(*(s[1] for s in STAGES[: stage + 1]))
        if stage == len(STAGES) - 1:
            shown = {p[0] for p in PARTS}
        has_panel = stage >= 4
        k = Canvas(840 if has_panel else 420, c)
        k.rule(0)
        k.label((0, 48), title, fill="red" if new else "muted")
        k.text((W - 1, 48), f"{stage} / {len(STAGES) - 1}", "mono", 22, "muted", "ra")
        pos = layout()
        keys = [p[0] for p in PARTS]
        # runs of hidden parts become one box
        i = 0
        while i < len(keys):
            if keys[i] in shown:
                i += 1
                continue
            j = i
            while j + 1 < len(keys) and keys[j + 1] not in shown:
                j += 1
            x0, x1 = pos[keys[i]][0], pos[keys[j]][1]
            k.box(x0, Y0, x1, Y1, fill="fg", line=None)
            k.text(((x0 + x1) / 2, (Y0 + Y1) / 2), "BLACK BOX" if x1 - x0 > 300 else "?", "black" if x1 - x0 > 300 else "bold", 48, "bg", "mm")
            i = j + 1
        for idx, key in enumerate(keys):
            if key not in shown:
                continue
            x0, x1, label, flow = pos[key]
            hot = key in new
            if key == "blocks":
                draw_blocks(k, x0, x1, stage >= 5, hot)
                k.text(((x0 + x1) / 2, Y0 - 20), label, "mono", 18, "red" if hot else "fg", "ms")
            elif key.startswith("text"):
                k.text(((x0 + x1) / 2, (Y0 + Y1) / 2), label, "bold", 30, "fg", "mm")
            else:
                k.box(x0, Y0, x1, Y1, fill="red" if hot else None, line=None if hot else "fg", w=4)
                k.text(((x0 + x1) / 2, (Y0 + Y1) / 2), label, "mono", 18, WHITE if hot else "fg", "mm")
            if flow and (idx + 1 < len(keys) and keys[idx + 1] in shown or key == "dec"):
                k.text((x1 + GAP / 2, Y1 + 34), flow, "mono", 16, "muted", "mm")
        for a, b in zip(keys, keys[1:]):
            if a in shown or b in shown:
                k.arrow(pos[a][1] + 6, (Y0 + Y1) / 2, pos[b][0] - 6, (Y0 + Y1) / 2, w=4, head=14)
        if "loop" in new or stage == len(STAGES) - 1:
            col = "red" if "loop" in new else "fg"
            lx0, lx1, ly = (pos["tok"][0] + pos["tok"][1]) / 2, (pos["dec"][0] + pos["dec"][1]) / 2, 120
            k.line([(lx1, Y0), (lx1, ly), (lx0, ly)], col, 4)
            k.arrow(lx0, ly, lx0, Y0 - 6, fill=col, w=4, head=16)
            k.text(((lx0 + lx1) / 2, ly - 16), "THE NEW TOKEN IS ADDED TO THE INPUT, AND THE WHOLE THING RUNS AGAIN", "mono", 16, col, "ms")
        if has_panel:
            attn = "new" if "attn" in new else "known"
            mlp = "hidden" if stage == 4 else ("new" if "mlp" in new else "known")
            panel(k, pos, stage, attn, mlp)
        return k
    return draw


REVEAL = {f"reveal-{i}": fig_reveal(i) for i in range(len(STAGES))}
