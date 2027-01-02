// Component library: every block a model can be built from.
// Each spec lists its input ports, its settings (with defaults; adv = advanced),
// how it transforms tensor shapes (infer) and how many parameters it holds (count).
// Tensors are { kind: "ids" | "float" | "scalar", shape: ["B", T, D?], vocab }.
(() => {
  const int = (key, label, def, o = {}) => ({ key, label, kind: "int", def, min: 0, ...o });
  const num = (key, label, def, o = {}) => ({ key, label, kind: "num", def, ...o });
  const sel = (key, label, options, def, o = {}) => ({ key, label, kind: "sel", options, def: def ?? options[0], ...o });
  const bool = (key, label, def, o = {}) => ({ key, label, kind: "bool", def, ...o });
  const adv = { adv: true };

  const ACTS = ["gelu", "relu", "silu", "tanh", "sigmoid"];
  const FF_ACTS = ["gelu", "relu", "silu", "swiglu", "geglu"];
  const gated = a => a === "swiglu" || a === "geglu";

  const dim = t => t.shape[t.shape.length - 1];
  const float = (t, D) => ({ kind: "float", shape: ["B", t.shape[1], D], vocab: t.vocab });
  function want(t, kind) {
    const names = { ids: "token ids", float: "a float tensor", scalar: "a scalar" };
    if (t.kind !== kind) throw new Error(`expects ${names[kind]}, got ${names[t.kind]}`);
  }
  function same(a, b) {
    if (a.kind !== b.kind || a.shape.join() !== b.shape.join())
      throw new Error(`shapes differ: ${shape(a)} vs ${shape(b)}`);
  }
  const shape = t => t.kind === "scalar" ? "scalar" : t.shape.join("×");
  const through = ([t]) => { want(t, "float"); return t; };

  function heads(d, p) {
    const h = p.heads, kv = p.kv_heads || h, hd = p.head_dim || d / h;
    if (h < 1) throw new Error("needs at least 1 head");
    if (!p.head_dim && d % h) throw new Error(`width ${d} is not divisible by ${h} heads`);
    if (h % kv) throw new Error(`${h} heads not divisible by ${kv} key/value heads`);
    return { h, kv, hd };
  }
  // byte-level vocabularies are 256 bytes plus any special tokens; others count specials in the size
  const vocabOf = p => p.method === "byte" ? 256 + p.bos + p.eos + p.pad : p.vocab;
  const hidden = (d, p) => p.hidden || Math.round(d * p.hidden_mult);
  function ffCount(d, hd, act, bias) {
    return gated(act) ? 3 * d * hd + (bias ? 2 * hd + d : 0) : 2 * d * hd + (bias ? hd + d : 0);
  }

  const specs = [
    // ---- input
    { type: "tokenizer", name: "Tokenizer", cat: "input", inputs: [],
      desc: "Turns text into token ids. The start of every model.",
      params: [
        sel("method", "Method", ["bpe", "byte", "char", "unigram", "wordpiece"]),
        int("vocab", "Vocabulary size", 8192, { min: 2, help: "Byte-level is fixed at 256 plus special tokens." }),
        int("context", "Context length", 256, { min: 1 }),
        bool("bos", "Begin-of-text token", true, adv), bool("eos", "End-of-text token", true, adv),
        bool("pad", "Padding token", false, adv), bool("lower", "Lowercase input", false, adv),
        sel("norm", "Unicode normalization", ["none", "NFC", "NFKC"], "none", adv)],
      summary: p => `${p.method.toUpperCase()} · ${vocabOf(p)} · ctx ${p.context}`,
      infer: (_, p) => ({ kind: "ids", shape: ["B", p.context], vocab: vocabOf(p) }) },
    { type: "embedding", name: "Token Embedding", cat: "input", inputs: ["ids"],
      desc: "Looks up a learned vector for each token id.",
      params: [int("d_model", "Width (d_model)", 256, { min: 1 }),
        num("init_std", "Init std", 0.02, adv), bool("scale", "Scale by sqrt(width)", false, adv)],
      summary: p => `width ${p.d_model}`,
      infer([t], p) { want(t, "ids"); return float(t, p.d_model); },
      count: ([t], p) => t.vocab * p.d_model },
    { type: "posenc", name: "Positional Encoding", cat: "input", inputs: ["x"],
      desc: "Adds position information to each token vector.",
      params: [sel("method", "Method", ["learned", "sinusoidal"]),
        int("max_len", "Max length (0 = context)", 0, adv)],
      summary: p => p.method,
      infer([t], p) {
        want(t, "float");
        if (p.max_len && p.max_len < t.shape[1]) throw new Error(`max length ${p.max_len} < context ${t.shape[1]}`);
        return t;
      },
      count: ([t], p) => p.method === "learned" ? (p.max_len || t.shape[1]) * dim(t) : 0 },

    // ---- layers
    { type: "attention", name: "Attention", cat: "layers", inputs: ["x"],
      desc: "Multi-head self-attention. Tokens read from each other.",
      params: [int("heads", "Heads", 8, { min: 1 }), bool("causal", "Causal mask", true),
        sel("position", "Position scheme", ["none", "rope", "alibi"]),
        int("kv_heads", "Key/value heads (0 = all)", 0, adv), int("head_dim", "Head size (0 = auto)", 0, adv),
        int("window", "Sliding window (0 = full)", 0, adv), num("rope_base", "RoPE base", 10000, adv),
        num("dropout", "Dropout", 0, { ...adv, step: 0.05, max: 1 }),
        bool("bias", "Bias", false, adv), bool("qk_norm", "Query/key norm", false, adv)],
      summary: p => `${p.heads} heads${p.causal ? " · causal" : ""}${p.position !== "none" ? " · " + p.position : ""}`,
      infer([t], p) { want(t, "float"); heads(dim(t), p); return t; },
      count([t], p) {
        const d = dim(t), { h, kv, hd } = heads(d, p);
        return 2 * d * h * hd + 2 * d * kv * hd + (p.bias ? h * hd + 2 * kv * hd + d : 0) + (p.qk_norm ? 2 * hd : 0);
      },
      acts([t], p) { const T = t.shape[1]; return p.heads * T * Math.min(T, p.window || T); } },
    { type: "mlp", name: "Feed-Forward", cat: "layers", inputs: ["x"],
      desc: "Two linear layers with an activation between. Per-token.",
      params: [num("hidden_mult", "Hidden size multiplier", 4, { step: 0.25 }), sel("act", "Activation", FF_ACTS),
        int("hidden", "Hidden size (0 = multiplier)", 0, adv), bool("bias", "Bias", true, adv),
        num("dropout", "Dropout", 0, { ...adv, step: 0.05, max: 1 })],
      summary: p => `×${p.hidden_mult} · ${p.act}`,
      infer: through,
      count: ([t], p) => ffCount(dim(t), hidden(dim(t), p), p.act, p.bias),
      acts: ([t], p) => t.shape[1] * hidden(dim(t), p) * (gated(p.act) ? 2 : 1) },
    { type: "moe", name: "Mixture of Experts", cat: "layers", inputs: ["x"],
      desc: "Several feed-forward experts; a router picks a few per token.",
      params: [int("experts", "Experts", 8, { min: 1 }), int("top_k", "Experts per token", 2, { min: 1 }),
        num("hidden_mult", "Hidden size multiplier", 4, { step: 0.25 }), sel("act", "Activation", FF_ACTS),
        int("hidden", "Hidden size (0 = multiplier)", 0, adv), int("shared", "Always-on shared experts", 0, adv),
        bool("bias", "Bias", false, adv)],
      summary: p => `${p.experts} experts · top ${p.top_k}`,
      infer([t], p) { want(t, "float"); if (p.top_k > p.experts) throw new Error("top k exceeds experts"); return t; },
      count([t], p) { const d = dim(t); return d * p.experts + (p.experts + p.shared) * ffCount(d, hidden(d, p), p.act, p.bias); },
      active([t], p) { const d = dim(t); return d * p.experts + (p.top_k + p.shared) * ffCount(d, hidden(d, p), p.act, p.bias); },
      acts: ([t], p) => t.shape[1] * (p.top_k + p.shared) * hidden(dim(t), p) },
    { type: "linear", name: "Linear", cat: "layers", inputs: ["x"],
      desc: "A learned matrix multiply. Changes the width.",
      params: [int("out", "Output width", 256, { min: 1 }), bool("bias", "Bias", true)],
      summary: p => `→ ${p.out}`,
      infer([t], p) { want(t, "float"); return float(t, p.out); },
      count: ([t], p) => dim(t) * p.out + (p.bias ? p.out : 0) },
    { type: "conv", name: "Causal Conv1D", cat: "layers", inputs: ["x"],
      desc: "Mixes each token with the few before it.",
      params: [int("kernel", "Kernel size", 4, { min: 1 }), int("out", "Output width (0 = same)", 0),
        int("groups", "Groups (0 = depthwise)", 1, adv), bool("bias", "Bias", true, adv)],
      summary: p => `kernel ${p.kernel}`,
      infer([t], p) {
        want(t, "float");
        const d = dim(t), out = p.out || d, g = p.groups || d;
        if (d % g || out % g) throw new Error(`widths ${d}→${out} not divisible by ${g} groups`);
        return float(t, out);
      },
      count([t], p) { const d = dim(t), out = p.out || d, g = p.groups || d; return out * (d / g) * p.kernel + (p.bias ? out : 0); } },
    { type: "norm", name: "Normalization", cat: "layers", inputs: ["x"],
      desc: "Rescales each token vector to a steady size.",
      params: [sel("method", "Method", ["layernorm", "rmsnorm"]), num("eps", "Epsilon", 1e-5, adv),
        bool("affine", "Learned scale", true, adv), bool("bias", "Learned shift (layernorm)", true, adv)],
      summary: p => p.method,
      infer: through,
      count: ([t], p) => p.affine ? dim(t) * (p.method === "layernorm" && p.bias ? 2 : 1) : 0 },
    { type: "activation", name: "Activation", cat: "layers", inputs: ["x"],
      desc: "An elementwise nonlinearity.",
      params: [sel("fn", "Function", ACTS)], summary: p => p.fn, infer: through },
    { type: "dropout", name: "Dropout", cat: "layers", inputs: ["x"],
      desc: "Randomly zeroes values during training.",
      params: [num("p", "Probability", 0.1, { step: 0.05, max: 1 })], summary: p => `p ${p.p}`, infer: through },

    // ---- structure
    { type: "add", name: "Residual Add", cat: "structure", inputs: ["a", "b"],
      desc: "Adds two paths. The join of a residual connection.",
      params: [num("scale", "Scale branch b", 1, adv)], summary: () => "a + b",
      infer([a, b]) { want(a, "float"); same(a, b); return a; } },
    { type: "multiply", name: "Gate", cat: "structure", inputs: ["a", "b"],
      desc: "Multiplies two paths elementwise.",
      params: [], summary: () => "a × b",
      infer([a, b]) { want(a, "float"); same(a, b); return a; } },
    { type: "concat", name: "Concat", cat: "structure", inputs: ["a", "b"],
      desc: "Joins two paths side by side along the width.",
      params: [], summary: () => "[a, b]",
      infer([a, b]) {
        want(a, "float"); want(b, "float");
        if (a.shape[1] !== b.shape[1]) throw new Error("lengths differ");
        return float(a, dim(a) + dim(b));
      } },
    { type: "repeat_start", name: "Repeat Start", cat: "structure", inputs: ["x"],
      desc: "Everything up to the Repeat End runs N times.",
      params: [int("times", "Times", 12, { min: 1 }),
        bool("share", "Share weights (recursion)", false, { help: "Reuse one set of weights each time round." })],
      summary: p => `×${p.times}${p.share ? " · shared" : ""}`, infer: through },
    { type: "repeat_end", name: "Repeat End", cat: "structure", inputs: ["x"],
      desc: "Closes the nearest Repeat Start above it.",
      params: [], summary: () => "loop back", infer: through },

    // ---- output
    { type: "lmhead", name: "LM Head", cat: "output", inputs: ["x"],
      desc: "Projects each vector to a score per vocabulary token.",
      params: [bool("tie", "Tie to token embedding", true, { help: "Reuse the embedding matrix; adds no parameters." }),
        bool("bias", "Bias", false, adv)],
      summary: p => p.tie ? "tied" : "untied",
      infer([t], p, ctx) {
        want(t, "float");
        if (!t.vocab) throw new Error("no tokenizer upstream");
        if (p.tie && !ctx.embedWidths.has(dim(t))) throw new Error(`can't tie: no embedding of width ${dim(t)}`);
        return float(t, t.vocab);
      },
      count: ([t], p) => (p.tie ? 0 : dim(t) * t.vocab) + (p.bias ? t.vocab : 0) },
    { type: "loss", name: "Cross-Entropy Loss", cat: "output", inputs: ["logits"], terminal: true,
      desc: "Scores predictions against the next token. Used in training.",
      params: [num("smoothing", "Label smoothing", 0, { step: 0.05, max: 1 }), num("z_loss", "Z-loss weight", 0, adv)],
      summary: p => p.smoothing ? `smoothing ${p.smoothing}` : "next token",
      infer([t]) { want(t, "float"); if (dim(t) !== t.vocab) throw new Error("needs logits from an LM Head"); return { kind: "scalar", shape: [] }; } },
    { type: "sampler", name: "Sampler", cat: "output", inputs: ["logits"], terminal: true,
      desc: "Picks the next token from the scores. Used in inference.",
      params: [sel("strategy", "Strategy", ["top-p", "top-k", "temperature", "greedy"]),
        num("temperature", "Temperature", 0.8, { step: 0.1 }), int("top_k", "Top k", 40), num("top_p", "Top p", 0.9, { step: 0.05, max: 1 }),
        num("repeat_penalty", "Repetition penalty", 1, adv), int("max_new", "Max new tokens", 128, adv)],
      summary: p => p.strategy,
      infer([t]) { want(t, "float"); if (dim(t) !== t.vocab) throw new Error("needs logits from an LM Head"); return { kind: "ids", shape: ["B", 1], vocab: t.vocab }; } },
  ];

  const CATS = [["input", "Input"], ["layers", "Layers"], ["structure", "Structure"], ["output", "Output"]];
  const byType = Object.fromEntries(specs.map(s => [s.type, s]));
  const defaults = spec => Object.fromEntries(spec.params.map(q => [q.key, q.def]));

  window.Lab = { ...window.Lab, specs, byType, CATS, defaults, shape };
})();
