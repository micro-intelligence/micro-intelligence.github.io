// Plain-JavaScript forward pass of the reader -> reasoner -> writer trio. The model was trained in PyTorch; its weights are in model.js.
//   const t = new Trio(window.TRIO_MODEL);
//   t.latents(ids128) -> latents (4 notecards)
//   st = t.writerStart(latents); st.logits = odds for letter 1; t.writerFeed(st, null, "letter", id) adds a
//     letter and updates st.logits (KV cache: only the new position is computed)
//   t.writerLogits(latents, [BOS, ...ids]) -> the same odds by recomputing everything (kept for checks)
//   new TrioStepper(t, seedIds).next() -> one playback step: { kind: "read" | "char", char, ops, ms }
// Tracing: set t.trace = [] before a call and every operation that uses parameters pushes
//   { label, parts: [{ name, act }] }   act[i] in 0..1 = how much parameter i took part (|w*x|, scaled).
(function trioModule(root) {
  "use strict";

  let TRACE = null, STAGE = "";
  const rec = (label, parts) => { if (TRACE) TRACE.push({ label: STAGE + " / " + label, parts }); };

  function decode(b64) {
    const bin = typeof atob === "function" ? atob(b64) : Buffer.from(b64, "base64").toString("binary");
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return new Float32Array(u8.buffer);
  }

  function scaled(a) {                       // -> 0..1 by the max, sqrt for visibility
    let mx = 0;
    for (let i = 0; i < a.length; i++) if (a[i] > mx) mx = a[i];
    if (mx > 0) for (let i = 0; i < a.length; i++) a[i] = Math.sqrt(a[i] / mx);
    return a;
  }
  const absAct = (v) => scaled(Float32Array.from(v, Math.abs));

  function linear(X, T, n, W, b, m, tr) {    // X [T,n] * W[m,n]^T + b -> [T,m]; tr = [label, wName, bName]
    const Y = new Float32Array(T * m);
    for (let t = 0; t < T; t++) {
      const xo = t * n;
      for (let o = 0; o < m; o++) {
        let s = b ? b[o] : 0;
        const wo = o * n;
        for (let i = 0; i < n; i++) s += X[xo + i] * W[wo + i];
        Y[t * m + o] = s;
      }
    }
    if (TRACE && tr) {
      const xb = new Float32Array(n), act = new Float32Array(m * n);
      for (let t = 0; t < T; t++) for (let i = 0; i < n; i++) xb[i] += Math.abs(X[t * n + i]);
      for (let o = 0; o < m; o++) for (let i = 0; i < n; i++) act[o * n + i] = Math.abs(W[o * n + i]) * xb[i];
      const parts = [{ name: tr[1], act: scaled(act) }];
      if (b) parts.push({ name: tr[2], act: absAct(b) });
      rec(tr[0], parts);
    }
    return Y;
  }

  function layerNorm(X, T, d, g, b, tr) {
    const Y = new Float32Array(T * d);
    for (let t = 0; t < T; t++) {
      let mu = 0, v = 0;
      for (let i = 0; i < d; i++) mu += X[t * d + i];
      mu /= d;
      for (let i = 0; i < d; i++) { const z = X[t * d + i] - mu; v += z * z; }
      const r = 1 / Math.sqrt(v / d + 1e-5);
      for (let i = 0; i < d; i++) Y[t * d + i] = (X[t * d + i] - mu) * r * g[i] + b[i];
    }
    if (TRACE && tr) rec(tr, [{ name: tr.name + ".weight", act: absAct(g) }, { name: tr.name + ".bias", act: absAct(b) }]);
    return Y;
  }

  function erf(x) {                          // Abramowitz-Stegun 7.1.26, |error| < 1.5e-7
    const s = x < 0 ? -1 : 1; x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  }

  // nq: only the first nq rows ask questions (get an output); all T rows still supply keys and values.
  function attention(X, T, d, heads, p, causal, nq = T) {
    const qkv = linear(X, T, d, p.inW, p.inB, 3 * d, [`${p.tag} attention q k v`, `${p.pre}.attn.in_proj_weight`, `${p.pre}.attn.in_proj_bias`]);
    const hd = d / heads, sc = 1 / Math.sqrt(hd);
    const O = new Float32Array(nq * d), w = new Float32Array(T);
    for (let h = 0; h < heads; h++) {
      for (let t = 0; t < nq; t++) {
        const last = causal ? t : T - 1;
        let mx = -Infinity;
        for (let s = 0; s <= last; s++) {
          let dot = 0;
          for (let j = 0; j < hd; j++) dot += qkv[t * 3 * d + h * hd + j] * qkv[s * 3 * d + d + h * hd + j];
          w[s] = dot * sc; if (w[s] > mx) mx = w[s];
        }
        let z = 0;
        for (let s = 0; s <= last; s++) { w[s] = Math.exp(w[s] - mx); z += w[s]; }
        for (let s = 0; s <= last; s++) {
          const a = w[s] / z;
          for (let j = 0; j < hd; j++) O[t * d + h * hd + j] += a * qkv[s * 3 * d + 2 * d + h * hd + j];
        }
      }
    }
    return linear(O, nq, d, p.outW, p.outB, d, [`${p.tag} attention out`, `${p.pre}.attn.out_proj.weight`, `${p.pre}.attn.out_proj.bias`]);
  }

  function lnTag(label, name) { const s = new String(label); s.name = name; return s; }

  // nq < T: only the first nq rows are updated (the rest of X is left stale). Used for the reasoner's
  // last block, where only the 4 notecard rows are kept. Each row's arithmetic is unchanged.
  function block(X, T, d, heads, p, causal, nq = T) {
    const a = attention(layerNorm(X, T, d, p.n1w, p.n1b, lnTag(`${p.tag} norm 1`, `${p.pre}.n1`)), T, d, heads, p, causal, nq);
    for (let i = 0; i < nq * d; i++) X[i] += a[i];
    const h = linear(layerNorm(X, nq, d, p.n2w, p.n2b, lnTag(`${p.tag} norm 2`, `${p.pre}.n2`)), nq, d, p.f0w, p.f0b, p.ff,
      [`${p.tag} feed-forward in`, `${p.pre}.ff.0.weight`, `${p.pre}.ff.0.bias`]);
    for (let i = 0; i < h.length; i++) h[i] = 0.5 * h[i] * (1 + erf(h[i] / Math.SQRT2));
    const f = linear(h, nq, p.ff, p.f2w, p.f2b, d, [`${p.tag} feed-forward out`, `${p.pre}.ff.2.weight`, `${p.pre}.ff.2.bias`]);
    for (let i = 0; i < nq * d; i++) X[i] += f[i];
  }

  // One new position through a causal block, reusing the cached keys and values of all earlier
  // positions (a KV cache). Same arithmetic in the same order as block(), so results are identical.
  function blockStep(x, d, heads, p, cache) {    // x: Float32Array(d), updated in place
    const qkv = linear(layerNorm(x, 1, d, p.n1w, p.n1b, lnTag(`${p.tag} norm 1`, `${p.pre}.n1`)), 1, d, p.inW, p.inB, 3 * d,
      [`${p.tag} attention q k v`, `${p.pre}.attn.in_proj_weight`, `${p.pre}.attn.in_proj_bias`]);
    cache.k.push(qkv.slice(d, 2 * d)); cache.v.push(qkv.slice(2 * d, 3 * d));
    const T = cache.k.length, hd = d / heads, sc = 1 / Math.sqrt(hd);
    const O = new Float32Array(d), w = new Float32Array(T);
    for (let h = 0; h < heads; h++) {
      let mx = -Infinity;
      for (let s = 0; s < T; s++) {
        const k = cache.k[s];
        let dot = 0;
        for (let j = 0; j < hd; j++) dot += qkv[h * hd + j] * k[h * hd + j];
        w[s] = dot * sc; if (w[s] > mx) mx = w[s];
      }
      let z = 0;
      for (let s = 0; s < T; s++) { w[s] = Math.exp(w[s] - mx); z += w[s]; }
      for (let s = 0; s < T; s++) {
        const a = w[s] / z, v = cache.v[s];
        for (let j = 0; j < hd; j++) O[h * hd + j] += a * v[h * hd + j];
      }
    }
    const a = linear(O, 1, d, p.outW, p.outB, d, [`${p.tag} attention out`, `${p.pre}.attn.out_proj.weight`, `${p.pre}.attn.out_proj.bias`]);
    for (let i = 0; i < d; i++) x[i] += a[i];
    const h = linear(layerNorm(x, 1, d, p.n2w, p.n2b, lnTag(`${p.tag} norm 2`, `${p.pre}.n2`)), 1, d, p.f0w, p.f0b, p.ff,
      [`${p.tag} feed-forward in`, `${p.pre}.ff.0.weight`, `${p.pre}.ff.0.bias`]);
    for (let i = 0; i < h.length; i++) h[i] = 0.5 * h[i] * (1 + erf(h[i] / Math.SQRT2));
    const f = linear(h, 1, p.ff, p.f2w, p.f2b, d, [`${p.tag} feed-forward out`, `${p.pre}.ff.2.weight`, `${p.pre}.ff.2.bias`]);
    for (let i = 0; i < d; i++) x[i] += f[i];
  }

  class Trio {
    constructor(model) {
      this.m = model;
      this.chars = model.chars; this.BOS = model.chars.length; this.V = this.BOS + 1;
      this.CH = model.chunk; this.CTX = model.chunk * model.nchunk; this.P = model.P;
      // Speed-ups that don't change any output: reuse the reader's work on unchanged chunks, and compute only the
      // 4 notecard rows in the reasoner's last layer. Switch off to check against the full computation.
      this.cacheReader = true; this.readCache = new Map(); this.skipUnused = true;
      this.trace = null;
      const W = {};
      for (const [k, v] of Object.entries(model.tensors)) W[k] = { shape: v.shape, x: decode(v.b64) };
      this.W = W;
      const blocks = (pre, heads) => {
        const out = [];
        for (let i = 0; W[`${pre}.blocks.${i}.n1.weight`]; i++) {
          const g = (n) => W[`${pre}.blocks.${i}.${n}`].x;
          out.push({ heads, pre: `${pre}.blocks.${i}`, tag: `block ${i}`, ff: W[`${pre}.blocks.${i}.ff.0.weight`].shape[0],
            n1w: g("n1.weight"), n1b: g("n1.bias"), n2w: g("n2.weight"), n2b: g("n2.bias"),
            inW: g("attn.in_proj_weight"), inB: g("attn.in_proj_bias"),
            outW: g("attn.out_proj.weight"), outB: g("attn.out_proj.bias"),
            f0w: g("ff.0.weight"), f0b: g("ff.0.bias"), f2w: g("ff.2.weight"), f2b: g("ff.2.bias") });
        }
        return out;
      };
      this.lm = (pre) => ({ pre, emb: W[`${pre}.emb.weight`].x, pos: W[`${pre}.pos.weight`].x, d: W[`${pre}.emb.weight`].shape[1],
        blocks: blocks(pre, model.heads[pre]), nw: W[`${pre}.norm.weight`].x, nb: W[`${pre}.norm.bias`].x });
      this.reader = this.lm("reader"); this.writer = this.lm("writer");
      this.rs = { blocks: blocks("reasoner", model.heads.reasoner), d: W["reasoner.slots"].shape[1] };
    }

    enc(s) { return [...s].map((c) => this.chars.indexOf(c)).filter((i) => i >= 0); }

    rowsAct(lm, name, rows, nRows) {         // embedding / position rows that were looked up
      if (!TRACE) return;
      const d = lm.d, act = new Float32Array(nRows * d);
      rows.forEach((r, k) => { for (let i = 0; i < d; i++) act[r * d + i] = Math.max(act[r * d + i], k === rows.length - 1 ? 1 : 0.35); });
      return act;
    }

    runLM(lm, X, T) {                        // X [T,d] input embeddings -> final hidden
      const d = lm.d;
      for (let t = 0; t < T; t++) for (let i = 0; i < d; i++) X[t * d + i] += lm.pos[t * d + i];
      if (TRACE) rec("add positions", [{ name: `${lm.pre}.pos.weight`, act: this.rowsAct(lm, "", [...Array(T).keys()], this.W[`${lm.pre}.pos.weight`].shape[0]) }]);
      for (const b of lm.blocks) block(X, T, d, b.heads, b, true);
      return layerNorm(X, T, d, lm.nw, lm.nb, lnTag("final norm", `${lm.pre}.norm`));
    }

    embed(lm, ids, X, off) {
      for (let t = 0; t < ids.length; t++) for (let i = 0; i < lm.d; i++) X[(off + t) * lm.d + i] = lm.emb[ids[t] * lm.d + i];
      if (TRACE) rec("look up characters", [{ name: `${lm.pre}.emb.weight`, act: this.rowsAct(lm, "", ids, this.V) }]);
    }

    latents(ctxIds) {                        // 128 ids -> [P, d_writer]
      TRACE = this.trace;
      const R = this.reader, d = R.d, CH = this.CH, W = this.W, D = this.rs.d, P = this.P;
      const feats = new Float32Array(this.CTX * 2 * d), F = CH * 2 * d;
      for (let c = 0; c < this.CTX / CH; c++) {        // each chunk read on its own
        const ids = ctxIds.slice(c * CH, (c + 1) * CH), key = ids.join(",");
        // Reader cache: the reader starts fresh on every chunk, so the same 32 letters always give the
        // same features. After each round the window moves one chunk, so 3 of the 4 are already known.
        const hit = this.cacheReader ? this.readCache.get(key) : null;
        if (hit) { feats.set(hit, c * F); this.readCache.delete(key); this.readCache.set(key, hit); continue; }
        STAGE = `READER / chunk ${c + 1} of ${this.CTX / CH}`;
        const e = new Float32Array(CH * d);
        this.embed(R, ids, e, 0);
        const h = this.runLM(R, e.slice(), CH);
        for (let t = 0; t < CH; t++) for (let i = 0; i < d; i++) {
          feats[(c * CH + t) * 2 * d + i] = e[t * d + i];
          feats[(c * CH + t) * 2 * d + d + i] = h[t * d + i];
        }
        if (this.cacheReader) {
          this.readCache.set(key, feats.slice(c * F, (c + 1) * F));
          if (this.readCache.size > 8) this.readCache.delete(this.readCache.keys().next().value);   // drop the oldest
        }
      }
      STAGE = "REASONER";
      const x = linear(feats, this.CTX, 2 * d, W["reasoner.inp.weight"].x, W["reasoner.inp.bias"].x, D,
        ["read the reader's features", "reasoner.inp.weight", "reasoner.inp.bias"]);
      const T = P + this.CTX, X = new Float32Array(T * D), pe = W["reasoner.pe"].x;
      X.set(W["reasoner.slots"].x, 0);
      rec("add 4 latent slots", [{ name: "reasoner.slots", act: absAct(W["reasoner.slots"].x) }]);
      for (let i = 0; i < this.CTX * D; i++) X[P * D + i] = x[i] + pe[i];
      // Last block: only the 4 notecard rows are kept, so only they are computed (the letter rows still
      // supply keys and values). Same notecards as computing all 132 rows.
      this.rs.blocks.forEach((b, i) => block(X, T, D, b.heads, b, false,
        this.skipUnused && i === this.rs.blocks.length - 1 ? P : T));
      const n = layerNorm(X.subarray(0, P * D), P, D, W["reasoner.norm.weight"].x, W["reasoner.norm.bias"].x, lnTag("final norm", "reasoner.norm"));
      const out = linear(n, P, D, W["reasoner.out.weight"].x, W["reasoner.out.bias"].x, this.writer.d,
        ["latents -> writer", "reasoner.out.weight", "reasoner.out.bias"]);
      TRACE = null;
      return out;
    }

    writerLogits(lat, prev) {                // next-char logits after prev (starts with BOS)
      TRACE = this.trace; STAGE = "WRITER";
      const L = this.writer, d = L.d, T = this.P + prev.length, X = new Float32Array(T * d);
      X.set(lat, 0);
      this.embed(L, prev, X, this.P);
      const h = this.runLM(L, X, T), out = new Float32Array(this.V), o = (T - 1) * d;
      for (let v = 0; v < this.V; v++) { let s = 0; for (let i = 0; i < d; i++) s += h[o + i] * L.emb[v * d + i]; out[v] = s; }
      if (TRACE) {
        const act = new Float32Array(this.V * d);
        for (let v = 0; v < this.V; v++) for (let i = 0; i < d; i++) act[v * d + i] = Math.abs(L.emb[v * d + i] * h[o + i]);
        rec("score every character (tied embedding)", [{ name: "writer.emb.weight", act: scaled(act) }]);
      }
      TRACE = null;
      return out;
    }

    // KV-cached writer. writerStart feeds the 4 notecards and the start marker; writerFeed adds one
    // letter. Each call processes only the new position. st.logits = odds for the next letter.
    writerStart(lat) {
      const d = this.writer.d, st = { caches: this.writer.blocks.map(() => ({ k: [], v: [] })), pos: 0, logits: null };
      for (let i = 0; i < this.P; i++) this.writerFeed(st, lat.subarray(i * d, (i + 1) * d), `notecard ${i + 1}`, -1, false);
      this.writerFeed(st, null, "start marker", this.BOS, true);
      return st;
    }

    writerFeed(st, vec, label, id, wantLogits = true) {
      TRACE = this.trace; STAGE = `WRITER / ${label}`;
      const L = this.writer, d = L.d, x = new Float32Array(d);
      if (vec) x.set(vec);
      else this.embed(L, [id], x, 0);
      for (let i = 0; i < d; i++) x[i] += L.pos[st.pos * d + i];
      if (TRACE) rec("add position", [{ name: `${L.pre}.pos.weight`, act: this.rowsAct(L, "", [st.pos], this.W[`${L.pre}.pos.weight`].shape[0]) }]);
      L.blocks.forEach((b, i) => blockStep(x, d, b.heads, b, st.caches[i]));
      st.pos++;
      if (wantLogits) {
        const h = layerNorm(x, 1, d, L.nw, L.nb, lnTag("final norm", `${L.pre}.norm`)), out = new Float32Array(this.V);
        for (let v = 0; v < this.V; v++) { let s = 0; for (let i = 0; i < d; i++) s += h[i] * L.emb[v * d + i]; out[v] = s; }
        if (TRACE) {
          const act = new Float32Array(this.V * d);
          for (let v = 0; v < this.V; v++) for (let i = 0; i < d; i++) act[v * d + i] = Math.abs(L.emb[v * d + i] * h[i]);
          rec("score every character (tied embedding)", [{ name: "writer.emb.weight", act: scaled(act) }]);
        }
        st.logits = out;
      }
      TRACE = null;
      return st.logits;
    }

    sample(logits, temp, rand) {
      let mx = -Infinity;
      for (let v = 0; v < this.BOS; v++) mx = Math.max(mx, logits[v] / temp);
      const p = []; let z = 0;
      for (let v = 0; v < this.BOS; v++) { p.push(Math.exp(logits[v] / temp - mx)); z += p[v]; }
      let r = rand() * z, v = 0;
      while (v < this.BOS - 1 && (r -= p[v]) > 0) v++;
      return v;
    }

    nextChunk(ids, temp, rand) {             // ids: everything so far; returns 32 new ids
      const st = this.writerStart(this.latents(ids.slice(-this.CTX))), out = [];
      for (let k = 0; k < this.CH; k++) {
        out.push(this.sample(st.logits, temp, rand));
        if (k < this.CH - 1) this.writerFeed(st, null, "letter", out[k]);
      }
      return out;
    }
  }

  // Generation as a sequence of steps, for playback: a "read" step (reader + reasoner + loading the
  // notecards into the writer) every 32 letters, then one "char" step per letter (pick it, then feed it
  // to the writer). Each step carries its trace (ops) and how long it took to compute (ms).
  // sampleMs > 0: time-based glow sampling. A letter is traced only if at least sampleMs have passed
  // since the last traced letter; the others come with no ops. Read steps are always traced.
  // Tracing only observes, so the letters are the same either way.
  class TrioStepper {
    constructor(trio, seedIds, opts = {}) {
      this.t = trio; this.ids = seedIds.slice(); this.temp = opts.temp ?? 0.8;
      this.rand = opts.rand || Math.random; this.trace = opts.trace !== false; this.st = null; this.k = 0;
      this.sampleMs = opts.sampleMs || 0; this.lastTraced = -Infinity;
    }
    next() {
      const t = this.t, now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());
      const t0 = now(), isRead = !this.st;
      const traced = this.trace && (isRead || !this.sampleMs || t0 - this.lastTraced >= this.sampleMs);
      t.trace = traced ? [] : null;
      let step;
      if (!this.st) {
        this.st = t.writerStart(t.latents(this.ids.slice(-t.CTX))); this.k = 0;
        step = { kind: "read" };
      } else {
        const v = t.sample(this.st.logits, this.temp, this.rand);
        this.ids.push(v); this.k++;
        if (this.ids.length > 4 * t.CTX) this.ids = this.ids.slice(-t.CTX);
        if (this.k < t.CH) t.writerFeed(this.st, null, "letter", v); else this.st = null;
        step = { kind: "char", char: t.chars[v] };
      }
      step.ms = now() - t0; step.ops = t.trace || []; t.trace = null;
      if (!isRead && step.ops.length) this.lastTraced = t0;   // only a letter that recorded something uses up the slot
      return step;
    }
  }

  root.Trio = Trio;
  root.TrioStepper = TrioStepper;
  root.trioModule = trioModule;
})(typeof window !== "undefined" ? window : globalThis);
