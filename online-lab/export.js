// Export view: the project as JSON, and the model as a standalone PyTorch file.
// Each component becomes a module named after its id (self.n4 is component n4),
// and forward() follows the canvas in dependency order, with Repeat as a loop.
(() => {
  const L = window.Lab;
  const py = v => typeof v === "boolean" ? (v ? "True" : "False") : typeof v === "string" ? JSON.stringify(v) : String(v);
  const dict = o => "{" + Object.entries(o).map(([k, v]) => `"${k}": ${py(v)}`).join(", ") + "}";

  function pytorch({ project, report }) {
    const blocking = report.issues.filter(i => i.status !== "warn");
    if (!project.nodes.length) return { error: "The canvas is empty." };
    if (blocking.length) return { error: `Fix the ${blocking.length} issue${blocking.length > 1 ? "s" : ""} on the canvas first.` };

    const node = Object.fromEntries(project.nodes.map(n => [n.id, n])), res = report.res;
    const src = (id, i) => project.edges.find(e => e.to === id && e.port === i).from;
    const loopsOf = id => report.loops.filter(lp => lp.body.includes(id)).sort((a, b) => b.body.length - a.body.length);
    const copies = id => loopsOf(id).filter(lp => !lp.share).reduce((m, lp) => m * lp.times, 1);
    const tok = project.nodes.find(n => n.type === "tokenizer");
    const embedFor = d => project.nodes.find(n => n.type === "embedding" && n.p.d_model === d && !n.share);
    const T = tok ? tok.p.context : 0;
    const used = new Set(["head"]), init = [], body = [];

    function ctor(n) {
      const p = n.p, r = res[n.id], d = r.ins?.[0]?.shape[2];
      switch (n.type) {
        case "embedding": return `nn.Embedding(${r.ins[0].vocab}, ${p.d_model})`;
        case "posenc": used.add("posenc"); return `PositionalEncoding(${d}, ${p.max_len || r.out.shape[1]}, ${py(p.method === "learned")})`;
        case "attention": used.add("attention");
          return `Attention(${d}, ${p.heads}, ${p.kv_heads || p.heads}, ${p.head_dim || d / p.heads}, ${py(p.causal)}, "${p.position}", ${p.window}, ${p.rope_base}, ${p.dropout}, ${py(p.bias)}, ${py(p.qk_norm)}, ${r.out.shape[1]})`;
        case "mlp": used.add("mlp"); return `FeedForward(${d}, ${p.hidden || Math.round(d * p.hidden_mult)}, "${p.act}", ${py(p.bias)}, ${p.dropout})`;
        case "moe": used.add("mlp"); used.add("moe");
          return `MixtureOfExperts(${d}, ${p.hidden || Math.round(d * p.hidden_mult)}, "${p.act}", ${py(p.bias)}, ${p.experts}, ${p.top_k}, ${p.shared})`;
        case "linear": return `nn.Linear(${d}, ${p.out}, bias=${py(p.bias)})`;
        case "conv": used.add("conv"); return `CausalConv(${d}, ${p.out || d}, ${p.kernel}, ${p.groups || d}, ${py(p.bias)})`;
        case "norm": return p.method === "layernorm"
          ? `nn.LayerNorm(${d}, eps=${p.eps}, elementwise_affine=${py(p.affine)}, bias=${py(p.affine && p.bias)})`
          : `nn.RMSNorm(${d}, eps=${p.eps}, elementwise_affine=${py(p.affine)})`;
        case "dropout": return `nn.Dropout(${p.p})`;
        case "lmhead": return p.tie ? (p.bias ? `nn.Parameter(torch.zeros(${r.out.shape[2]}))` : null) : `nn.Linear(${d}, ${r.out.shape[2]}, bias=${py(p.bias)})`;
        default: return null;
      }
    }
    for (const n of project.nodes) {
      const c = !n.share && ctor(n);
      if (!c) continue;
      const k = copies(n.id), note = n.label ? `  # ${n.label}` : "";
      init.push(k > 1 ? `self.${n.id} = nn.ModuleList(${c} for _ in range(${k}))${note}` : `self.${n.id} = ${c}${note}`);
      if (n.type === "embedding") init.push(`nn.init.normal_(self.${n.id}.weight, std=${n.p.init_std})`);
    }

    // module reference, indexed by the enclosing unshared loop counters when copied
    function mod(id, stack) {
      const loops = loopsOf(id).filter(lp => !lp.share);
      if (!loops.length) return `self.${id}`;
      const inScope = loops.every(lp => stack.includes(lp));
      const idx = inScope ? loops.reduce((e, lp, i) => i ? `(${e}) * ${lp.times} + ${lp.var}` : lp.var, "") : "0";
      return `self.${id}[${idx}]`;
    }
    function expr(n, stack) {
      const p = n.p, a = n.type === "tokenizer" ? "idx" : src(n.id, 0), b = L.byType[n.type].inputs[1] && src(n.id, 1);
      const m = mod(n.share || n.id, stack);
      switch (n.type) {
        case "tokenizer": return "idx";
        case "embedding": return p.scale ? `${m}(${a}) * ${Math.sqrt(p.d_model)}` : `${m}(${a})`;
        case "activation": return `ACT["${p.fn}"](${a})`;
        case "add": return p.scale === 1 ? `${a} + ${b}` : `${a} + ${p.scale} * ${b}`;
        case "multiply": return `${a} * ${b}`;
        case "concat": return `torch.cat([${a}, ${b}], -1)`;
        case "repeat_start": case "repeat_end": return a;
        case "lmhead": {
          if (!p.tie) return `${m}(${a})`;
          const e = embedFor(res[n.id].ins[0].shape[2]);
          return `F.linear(${a}, ${mod(e.id, stack)}.weight${p.bias ? `, ${m}` : ""})`;
        }
        case "loss": return `None if targets is None else F.cross_entropy(${a}.flatten(0, 1), targets.flatten(), label_smoothing=${p.smoothing})` +
          (p.z_loss ? ` + ${p.z_loss} * ${a}.logsumexp(-1).pow(2).mean()` : "");
        case "sampler": return null;
        default: return `${m}(${a})`;
      }
    }

    const done = new Set(), order = report.order;
    function emit(id, pad, stack) {
      if (done.has(id)) return;
      done.add(id);
      const n = node[id], e = expr(n, stack);
      if (e !== null) body.push(`${pad}${id} = ${e}${n.label ? `  # ${n.label}` : ""}`);
      const lp = report.loops.find(l => l.start === id);
      if (!lp) return;
      lp.var = `i${stack.length}`;
      body.push(`${pad}for ${lp.var} in range(${lp.times}):${lp.share ? "  # shared weights" : ""}`);
      const inner = [...stack, lp], set = new Set(lp.body);
      for (const x of order) if (set.has(x)) emit(x, pad + "    ", inner);
      body.push(`${pad}    ${id} = ${src(lp.end, 0)}`, `${pad}${lp.end} = ${id}`);
      done.add(lp.end);
    }
    for (const id of order) emit(id, "        ", []);

    const head = project.nodes.find(n => n.type === "lmhead"), loss = project.nodes.find(n => n.type === "loss");
    const last = [...order].reverse().find(id => res[id].out?.kind === "float");
    const sampler = project.nodes.find(n => n.type === "sampler");
    const sp = sampler ? sampler.p : L.defaults(L.byType.sampler);
    const classes = ["head", "posenc", "mlp", "moe", "attention", "conv"].filter(k => used.has(k)).map(k => L.PY[k]).join("");
    const code = `# ${project.name} - exported from micro-intelligence Online Lab
# ${report.params.toLocaleString()} parameters. Needs PyTorch 2.4 or newer.
${classes}${head ? L.PY.sample : ""}
TOKENIZER = ${tok ? dict(tok.p) : "{}"}
TRAINING = ${dict({ ...project.training, optimizer: project.settings.optimizer, precision: project.settings.precision })}
SAMPLER = ${dict({ strategy: sp.strategy, temperature: sp.temperature, top_k: sp.top_k, top_p: sp.top_p, repeat_penalty: sp.repeat_penalty })}
VOCAB = ${tok ? res[tok.id].out.vocab : 0}
CONTEXT = ${T}


class Model(nn.Module):
    def __init__(self):
        super().__init__()
${init.map(l => "        " + l).join("\n") || "        pass"}

    def forward(self, idx, targets=None):
${body.join("\n")}
        return ${head ? head.id : last}, ${loss ? loss.id : "None"}
${head ? `
    @torch.no_grad()
    def generate(self, idx, max_new_tokens=${sp.max_new}):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -CONTEXT:])
            idx = torch.cat([idx, sample(logits[:, -1], idx, **SAMPLER)], 1)
        return idx
` : ""}

if __name__ == "__main__":
    model = Model()
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters (the lab counted ${report.params.toLocaleString("en-US")})")
    idx, targets = torch.randint(0, max(VOCAB, 1), (2, 2, CONTEXT))
    out, loss = model(idx, targets)
    print("output", tuple(out.shape), "loss", None if loss is None else round(loss.item(), 3), f"(random guessing: {math.log(max(VOCAB, 2)):.3f})")
`;
    return { code };
  }

  function download(name, text, type) {
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(new Blob([text], { type })), download: name });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  const slug = s => s.project.name.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "") || "model";
  let last = { json: "", code: "" };

  L.pages.export = s => {
    const out = pytorch(s), json = JSON.stringify(s.project, null, 2);
    last = { json, code: out.code || "" };
    return `<p class="mono muted">[ EXPORT ]</p><h1>Export.</h1>
      <div class="grid"><div>
        <h3 class="mono">[ PYTORCH ]</h3>
        <p class="muted">A standalone Python file: one module per component, a forward pass that follows the canvas, and a quick self-test.</p>
        ${out.error ? `<p class="note mono">${L.esc(out.error).toUpperCase()}</p>` : `<button class="btn mono red" data-x="py">DOWNLOAD ${slug(s)}.py</button><button class="btn mono" data-x="copy-py">COPY</button><pre>${L.esc(out.code)}</pre>`}
      </div><div>
        <h3 class="mono">[ PROJECT JSON ]</h3>
        <p class="muted">Everything on the canvas and every setting. Import it again from the Project tab.</p>
        <button class="btn mono" data-x="json">DOWNLOAD ${slug(s)}.json</button><button class="btn mono" data-x="copy-json">COPY</button>
        <pre>${L.esc(json)}</pre>
      </div></div>`;
  };

  document.getElementById("page").addEventListener("click", e => {
    const x = e.target.closest("[data-x]")?.dataset.x, s = L.state;
    if (!x) return;
    if (x === "py") download(slug(s) + ".py", last.code, "text/x-python");
    if (x === "json") download(slug(s) + ".json", last.json, "application/json");
    if (x.startsWith("copy")) {
      navigator.clipboard?.writeText(x === "copy-py" ? last.code : last.json).then(() => { e.target.textContent = "COPIED"; });
    }
  });

  L.pytorch = pytorch;
})();
