// Graph analysis: walks the model in dependency order, checks that every tensor
// fits the next component, pairs Repeat Start/End, applies weight sharing and
// totals parameters and memory. Pure: reads a project, returns a report.
(() => {
  const { byType, shape } = window.Lab;
  const BYTES = { fp32: 4, bf16: 2, fp16: 2, int8: 1 };

  function analyze(project) {
    const { nodes, edges, settings } = project;
    const node = Object.fromEntries(nodes.map(n => [n.id, n]));
    const res = Object.fromEntries(nodes.map(n => [n.id, { status: "ok", msg: "", params: 0, active: 0, acts: 0, mult: 1, actMult: 1 }]));
    const inEdges = {}, outs = {};
    for (const n of nodes) { inEdges[n.id] = []; outs[n.id] = []; }
    for (const e of edges) {
      if (!node[e.from] || !node[e.to]) continue;
      inEdges[e.to][e.port] = e;
      outs[e.from].push(e.to);
    }

    // dependency order (Kahn); anything left over sits in a cycle
    const deg = Object.fromEntries(nodes.map(n => [n.id, inEdges[n.id].filter(Boolean).length]));
    const order = nodes.filter(n => !deg[n.id]).map(n => n.id);
    for (let i = 0; i < order.length; i++)
      for (const to of outs[order[i]]) if (!--deg[to]) order.push(to);
    const rank = Object.fromEntries(order.map((id, i) => [id, i]));
    for (const n of nodes) if (!(n.id in rank))
      Object.assign(res[n.id], { status: "error", msg: "part of a loop - use Repeat Start/End for recursion" });

    // shapes and parameters
    const embedWidths = new Set(nodes.filter(n => n.type === "embedding").map(n => n.p.d_model));
    const ctx = { embedWidths };
    for (const id of order) {
      const n = node[id], spec = byType[n.type], r = res[id];
      const ins = spec.inputs.map((_, i) => inEdges[id][i] && res[inEdges[id][i].from].out);
      const missing = spec.inputs.filter((_, i) => !inEdges[id][i]);
      if (missing.length) { Object.assign(r, { status: "open", msg: `connect ${missing.join(", ")}` }); continue; }
      if (ins.some(t => !t)) { Object.assign(r, { status: "blocked", msg: "waiting on an earlier component" }); continue; }
      try {
        r.ins = ins;
        r.out = spec.infer(ins, n.p, ctx);
        r.params = spec.count ? spec.count(ins, n.p, ctx) : 0;
        r.active = spec.active ? spec.active(ins, n.p) : r.params;
        r.acts = elems(r.out) + (spec.acts ? spec.acts(ins, n.p) : 0);
      } catch (err) { Object.assign(r, { status: "error", msg: err.message, out: undefined }); }
    }

    // weight sharing: a node that borrows another's weights adds none of its own
    for (const n of nodes) {
      const r = res[n.id], src = n.share && node[n.share];
      if (!src || r.status !== "ok") continue;  // a dangling reference just means no sharing
      if (src.type !== n.type || res[src.id].params !== r.params)
        Object.assign(r, { status: "error", msg: `can't share weights with ${label(src)}: sizes differ` });
      else { r.shared = true; r.params = r.active = 0; }
    }

    // repeats: each End closes the latest unclosed Start above it
    const ancestors = id => walk(id, x => inEdges[x].filter(Boolean).map(e => e.from));
    const descendants = id => walk(id, x => outs[x]);
    const closed = new Set(), loops = [];
    for (const id of order.filter(id => node[id].type === "repeat_end")) {
      const up = ancestors(id);
      const start = [...up].filter(a => node[a].type === "repeat_start" && !closed.has(a)).sort((a, b) => rank[b] - rank[a])[0];
      if (!start) { Object.assign(res[id], { status: "error", msg: "no Repeat Start above" }); continue; }
      closed.add(start);
      const down = descendants(start), body = [...up].filter(x => down.has(x) && x !== start);
      const p = node[start].p;
      for (const x of body) { res[x].actMult *= p.times; if (!p.share) res[x].mult *= p.times; }
      loops.push({ start, end: id, body, times: p.times, share: p.share });
      const a = res[start].out, b = res[id].ins?.[0];
      if (a && b && shape(a) !== shape(b))
        Object.assign(res[id], { status: "error", msg: `repeated section must keep its shape: ${shape(a)} in, ${shape(b)} out` });
    }
    for (const n of nodes) if (n.type === "repeat_start" && !closed.has(n.id) && res[n.id].status === "ok")
      Object.assign(res[n.id], { status: "warn", msg: "no Repeat End below - runs once" });

    // totals
    const bp = BYTES[settings.precision], batch = settings.batch;
    let params = 0, active = 0, acts = 0, kv = 0, context = 0;
    for (const n of nodes) {
      const r = res[n.id];
      params += r.params * r.mult; active += r.active * r.mult; acts += r.acts * r.actMult;
      if (n.type === "tokenizer") context = Math.max(context, n.p.context);
      if (n.type === "attention" && r.out) {
        const d = r.out.shape[2], kvh = n.p.kv_heads || n.p.heads, hd = n.p.head_dim || d / n.p.heads;
        kv += 2 * kvh * hd * r.out.shape[1] * r.actMult;
      }
    }
    const optBytes = { adamw: 8, sgd: 4, none: 0 }[settings.optimizer];
    const memory = {
      weights: params * bp,
      inference: params * bp + kv * batch * bp,
      training: params * (2 * bp + optBytes + (bp < 4 ? 4 : 0)) + acts * batch * bp,
    };
    // "blocked" nodes only wait on an upstream problem, which is already listed
    const issues = nodes.filter(n => !["ok", "blocked"].includes(res[n.id].status)).map(n => ({ id: n.id, status: res[n.id].status, msg: res[n.id].msg }));
    return { res, order, loops, params, active, acts, kv, context, memory, issues };
  }

  function walk(id, next) {
    const seen = new Set(), stack = [id];
    while (stack.length) for (const x of next(stack.pop())) if (!seen.has(x)) { seen.add(x); stack.push(x); }
    return seen;
  }
  const elems = t => t && t.kind !== "scalar" ? t.shape.slice(1).reduce((a, b) => a * b, 1) : 0;
  const label = n => n.label || byType[n.type].name;

  function fmtCount(n) {
    if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
    return String(Math.round(n));
  }
  function fmtBytes(b) {
    const u = ["B", "KB", "MB", "GB", "TB"];
    let i = 0;
    while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; }
    return (i ? b.toFixed(b < 10 ? 2 : 1) : b) + " " + u[i];
  }

  Object.assign(window.Lab, { analyze, label, fmtCount, fmtBytes, BYTES });
})();
