// PyTorch building blocks emitted by the exporter. Each class is included only
// when the model uses it. Kept as Python source in one place so it reads as code.
(() => {
  const py = String.raw;
  window.Lab.PY = {
    head: py`import math
import torch
import torch.nn as nn
import torch.nn.functional as F

ACT = {"gelu": F.gelu, "relu": F.relu, "silu": F.silu, "tanh": torch.tanh, "sigmoid": torch.sigmoid}
`,
    posenc: py`
class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len, learned):
        super().__init__()
        if learned:
            self.pe = nn.Parameter(torch.randn(max_len, d) * 0.02)
        else:
            pos = torch.arange(max_len).float()[:, None]
            div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
            pe = torch.zeros(max_len, d)
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)[:, : d // 2]
            self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        return x + self.pe[: x.shape[1]]
`,
    attention: py`
class Attention(nn.Module):
    def __init__(self, d, heads, kv_heads, head_dim, causal, position, window, rope_base, dropout, bias, qk_norm, max_len):
        super().__init__()
        self.h, self.kv, self.hd = heads, kv_heads, head_dim
        self.causal, self.position, self.window, self.dropout = causal, position, window, dropout
        self.q = nn.Linear(d, heads * head_dim, bias=bias)
        self.k = nn.Linear(d, kv_heads * head_dim, bias=bias)
        self.v = nn.Linear(d, kv_heads * head_dim, bias=bias)
        self.o = nn.Linear(heads * head_dim, d, bias=bias)
        self.qn = nn.RMSNorm(head_dim, elementwise_affine=True) if qk_norm else nn.Identity()
        self.kn = nn.RMSNorm(head_dim, elementwise_affine=True) if qk_norm else nn.Identity()
        if position == "rope":
            inv = 1.0 / rope_base ** (torch.arange(0, head_dim, 2).float() / head_dim)
            f = torch.outer(torch.arange(max_len).float(), inv)
            self.register_buffer("cos", f.cos(), persistent=False)
            self.register_buffer("sin", f.sin(), persistent=False)
        if position == "alibi":
            self.register_buffer("slopes", 2.0 ** (-8.0 * torch.arange(1, heads + 1) / heads), persistent=False)

    def rope(self, x):
        c, s = self.cos[: x.shape[2]], self.sin[: x.shape[2]]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).flatten(-2)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.qn(self.q(x).view(B, T, self.h, self.hd).transpose(1, 2))
        k = self.kn(self.k(x).view(B, T, self.kv, self.hd).transpose(1, 2))
        v = self.v(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        if self.position == "rope":
            q, k = self.rope(q), self.rope(k)
        if self.kv != self.h:
            k, v = k.repeat_interleave(self.h // self.kv, 1), v.repeat_interleave(self.h // self.kv, 1)
        i = torch.arange(T, device=x.device)
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device)
        if self.causal:
            mask &= i[:, None] >= i[None, :]
        if self.window:
            mask &= (i[:, None] - i[None, :]).abs() < self.window
        bias = torch.zeros(T, T, device=x.device).masked_fill(~mask, float("-inf"))
        if self.position == "alibi":
            bias = bias - self.slopes[:, None, None] * (i[:, None] - i[None, :]).abs()
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype), dropout_p=self.dropout if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(B, T, self.h * self.hd))
`,
    mlp: py`
class FeedForward(nn.Module):
    def __init__(self, d, hidden, act, bias, dropout=0.0):
        super().__init__()
        self.gated = act in ("swiglu", "geglu")
        self.act = ACT["silu" if act == "swiglu" else "gelu" if act == "geglu" else act]
        self.up = nn.Linear(d, hidden, bias=bias)
        self.gate = nn.Linear(d, hidden, bias=bias) if self.gated else None
        self.down = nn.Linear(hidden, d, bias=bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.act(self.gate(x)) * self.up(x) if self.gated else self.act(self.up(x))
        return self.drop(self.down(h))
`,
    moe: py`
class MixtureOfExperts(nn.Module):
    def __init__(self, d, hidden, act, bias, experts, top_k, shared):
        super().__init__()
        self.top_k = top_k
        self.router = nn.Linear(d, experts, bias=False)
        self.experts = nn.ModuleList(FeedForward(d, hidden, act, bias) for _ in range(experts))
        self.shared = nn.ModuleList(FeedForward(d, hidden, act, bias) for _ in range(shared))

    def forward(self, x):
        w, idx = self.router(x).softmax(-1).topk(self.top_k, -1)
        w = w / w.sum(-1, keepdim=True)
        y = sum(e(x) for e in self.shared) if len(self.shared) else torch.zeros_like(x)
        for j, expert in enumerate(self.experts):
            hit = idx == j
            tok = hit.any(-1)
            if tok.any():
                y[tok] = y[tok] + (w * hit).sum(-1)[tok][:, None] * expert(x[tok])
        return y
`,
    conv: py`
class CausalConv(nn.Module):
    def __init__(self, d, out, kernel, groups, bias):
        super().__init__()
        self.pad = kernel - 1
        self.conv = nn.Conv1d(d, out, kernel, groups=groups, bias=bias)

    def forward(self, x):
        return self.conv(F.pad(x.transpose(1, 2), (self.pad, 0))).transpose(1, 2)
`,
    sample: py`

def sample(logits, idx, strategy, temperature, top_k, top_p, repeat_penalty):
    if repeat_penalty != 1:
        seen = torch.gather(logits, 1, idx)
        logits = logits.scatter(1, idx, torch.where(seen > 0, seen / repeat_penalty, seen * repeat_penalty))
    if strategy == "greedy":
        return logits.argmax(-1, keepdim=True)
    logits = logits / max(temperature, 1e-5)
    if strategy == "top-k" and top_k:
        kth = logits.topk(min(top_k, logits.shape[-1]), -1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if strategy == "top-p":
        p, i = logits.softmax(-1).sort(-1, descending=True)
        drop = p.cumsum(-1) - p > top_p
        logits = logits.masked_fill(drop.scatter(1, i, drop), float("-inf"))
    return torch.multinomial(logits.softmax(-1), 1)
`,
  };
})();
