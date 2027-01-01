"""Draws the figures for the GPT-2 article in the site's "Grid" style.

Run from anywhere: python3 articles/gpt-2/figures/make.py [name ...]
Writes <name>-light.png and <name>-dark.png to articles/gpt-2/image/.

Every number drawn here was measured on the released GPT-2 small weights
(124M: openaipublic.blob.core.windows.net/gpt-2/models/124M) with a plain
numpy forward pass and the official byte-level BPE (Byte Pair Encoding) files,
or comes from the four official hparams.json files.
"""
import sys

from text import fig_black_box, fig_tokens, fig_bpe, fig_embedding
from model import fig_stack, fig_block, fig_attention, fig_mlp
from output import fig_next, fig_lens, fig_loop, fig_sizes, fig_params
from reveal import REVEAL
from base import THEMES

FIGURES = {
    "black-box": fig_black_box, "tokens": fig_tokens, "bpe": fig_bpe, "embedding": fig_embedding,
    "stack": fig_stack, "block": fig_block, "attention": fig_attention, "mlp": fig_mlp,
    "next-token": fig_next, "lens": fig_lens, "loop": fig_loop, "sizes": fig_sizes, "params": fig_params,
    **REVEAL,
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGURES)
    for name in names:
        for theme, c in THEMES.items():
            FIGURES[name](c).save(name, theme)
        print("wrote", name)
