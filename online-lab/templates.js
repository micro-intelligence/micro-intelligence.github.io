// Starting points for the Project view. The lab always opens blank; these are
// optional, built from the same components anyone can drag in.
(() => {
  const L = window.Lab;

  function build(name, fn) {
    const p = L.blank(name);
    const add = (type, params = {}, from = []) => {
      const id = "n" + p.nextId++;
      p.nodes.push({ id, type, x: 0, y: 0, p: { ...L.defaults(L.byType[type]), ...params } });
      from.forEach((f, port) => f && p.edges.push({ from: f, to: id, port }));
      return id;
    };
    fn(add);
    return p;
  }

  // a pre-norm transformer block: x + attn(norm(x)), then + ff(norm(.))
  function block(add, x, attn, ff, norm) {
    const a = add("add", {}, [x, add("attention", attn, [add("norm", norm, [x])])]);
    const { type = "mlp", ...ffParams } = ff;
    return add("add", {}, [a, add(type, ffParams, [add("norm", norm, [a])])]);
  }

  const templates = [
    { name: "GPT-2 small", note: "124M parameters. Learned positions, LayerNorm, GELU, 12 blocks.",
      make: () => build("GPT-2 small", add => {
        const t = add("tokenizer", { vocab: 50257, context: 1024 });
        const x = add("posenc", {}, [add("embedding", { d_model: 768 }, [t])]);
        const s = add("repeat_start", { times: 12 }, [x]);
        const e = add("repeat_end", {}, [block(add, s, { heads: 12, bias: true }, {}, {})]);
        add("loss", {}, [add("lmhead", {}, [add("norm", {}, [e])])]);
      }) },
    { name: "Tiny GPT", note: "About 0.8M parameters. Byte-level, 4 small blocks - laptop-sized.",
      make: () => build("Tiny GPT", add => {
        const t = add("tokenizer", { method: "byte", context: 128 });
        const x = add("posenc", {}, [add("embedding", { d_model: 128 }, [t])]);
        const s = add("repeat_start", { times: 4 }, [x]);
        const e = add("repeat_end", {}, [block(add, s, { heads: 4 }, {}, {})]);
        const h = add("lmhead", {}, [add("norm", {}, [e])]);
        add("loss", {}, [h]); add("sampler", {}, [h]);
      }) },
    { name: "Llama-style", note: "RMSNorm, rotary positions, SwiGLU and grouped key/value heads.",
      make: () => build("Llama-style", add => {
        const t = add("tokenizer", { vocab: 32000, context: 2048 });
        const s = add("repeat_start", { times: 16 }, [add("embedding", { d_model: 1024 }, [t])]);
        const n = { method: "rmsnorm", eps: 1e-6 };
        const b = block(add, s, { heads: 16, kv_heads: 4, position: "rope" }, { act: "swiglu", hidden_mult: 2.6875, bias: false }, n);
        const e = add("repeat_end", {}, [b]);
        add("loss", {}, [add("lmhead", { tie: false }, [add("norm", n, [e])])]);
      }) },
    { name: "Recurrent depth", note: "One shared block run 8 times: deep compute, few parameters.",
      make: () => build("Recurrent depth", add => {
        const t = add("tokenizer", { vocab: 8192, context: 512 });
        const s = add("repeat_start", { times: 8, share: true }, [add("embedding", { d_model: 384 }, [t])]);
        const e = add("repeat_end", {}, [block(add, s, { heads: 6, position: "rope" }, {}, { method: "rmsnorm" })]);
        add("loss", {}, [add("lmhead", {}, [add("norm", { method: "rmsnorm" }, [e])])]);
      }) },
    { name: "Sparse experts", note: "Mixture-of-experts feed-forward: 8 experts, 2 active per token.",
      make: () => build("Sparse experts", add => {
        const t = add("tokenizer", { vocab: 16384, context: 1024 });
        const s = add("repeat_start", { times: 8 }, [add("embedding", { d_model: 512 }, [t])]);
        const e = add("repeat_end", {}, [block(add, s, { heads: 8, position: "rope" }, { type: "moe", act: "swiglu", hidden_mult: 2 }, { method: "rmsnorm" })]);
        add("loss", {}, [add("lmhead", {}, [add("norm", { method: "rmsnorm" }, [e])])]);
      }) },
  ];

  L.templates = templates;
})();
