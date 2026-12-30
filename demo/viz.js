// Every parameter of the trio as one square, one grid per tensor, in three panels.
// Colour = the weight (red positive, foreground colour negative, faint when small).
// Brightness = how much the weight just took part in the computation (fed by Trio traces).
// Two canvases: squares at 1 image pixel per CSS pixel (scaled up crisp), labels on a high-DPI overlay.
(function (root) {
  "use strict";

  const PANELS = [["reader", "READER"], ["reasoner", "REASONER"], ["writer", "WRITER"]];
  const hex = (s) => {
    s = s.trim().replace("#", "");
    if (s.length === 3) s = [...s].map((c) => c + c).join("");
    const n = parseInt(s, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  };

  class Viz {
    constructor(cells, overlay, trio) {
      this.cv = cells; this.ctx = cells.getContext("2d");
      this.ov = overlay; this.octx = overlay.getContext("2d");
      this.tensors = []; this.byName = {}; this.active = new Set(); this.tau = 200;
      const dims = { reader: trio.reader.d, writer: trio.writer.d, reasoner: trio.rs.d };
      for (const [name, t] of Object.entries(trio.W)) {
        if (name === "reasoner.pe") continue;               // fixed sin/cos table, not a parameter
        const panel = name.split(".")[0], w = t.x, sh = t.shape, n = w.length;
        const xs = new Uint16Array(n), ys = new Uint16Array(n);
        let dc, dr;
        if (sh.length === 2) {                               // matrices drawn landscape
          const [R, C] = sh, tr = R > C;
          dc = tr ? R : C; dr = tr ? C : R;
          for (let i = 0; i < n; i++) { const r = (i / C) | 0, c = i % C; xs[i] = tr ? r : c; ys[i] = tr ? c : r; }
        } else {
          dc = Math.min(n, dims[panel]); dr = Math.ceil(n / dc);
          for (let i = 0; i < n; i++) { xs[i] = i % dc; ys[i] = (i / dc) | 0; }
        }
        let mx = 0;
        for (let i = 0; i < n; i++) mx = Math.max(mx, Math.abs(w[i]));
        const m = name.match(/blocks\.(\d+)/);
        const T = { name, panel, shape: sh, w, dc, dr, xs, ys, mx: mx || 1, vec: sh.length === 1,
          group: m ? `block ${m[1]}` : /emb|pos|inp|slots/.test(name) ? "input" : "output", disp: new Float32Array(n) };
        this.tensors.push(T); this.byName[name] = T;
      }
      this.count = this.tensors.reduce((s, t) => s + t.w.length, 0);
      this.readColors();
    }

    readColors() {
      const cs = getComputedStyle(document.documentElement), g = (k) => cs.getPropertyValue(k).trim();
      this.col = { bg: hex(g("--bg")), fg: hex(g("--fg")), red: hex(g("--red")), muted: g("--muted"), fgs: g("--fg"), reds: g("--red") };
      const pack = (c) => (255 << 24) | (c[2] << 16) | (c[1] << 8) | c[0], { bg, fg, red } = this.col;
      this.lut = new Uint32Array(512);                       // intensity 0..255 -> colour, for + and -
      for (let k = 0; k < 256; k++) {
        const a = k / 255;
        this.lut[k] = pack(red.map((v, j) => Math.round(bg[j] + (v - bg[j]) * a)));
        this.lut[256 + k] = pack(fg.map((v, j) => Math.round(bg[j] + (v - bg[j]) * a)));
      }
      this.bgPx = pack(bg);
      this.full = true;                                      // colours changed: repaint everything
    }

    layout(cssW, maxH) {                       // maxH (optional): tallest the squares may be, in css px
      const wide = cssW >= 900, gap = 14, tg = 3, title = 18, glab = 12;   // compact spacing
      const widths = wide ? [0.24, 0.52, 0.24].map((f) => Math.floor((cssW - 2 * gap) * f)) : [cssW, cssW, cssW];
      let best;
      for (const cell of maxH ? [4, 3, 2, 1] : [4, 3, 2]) {   // 1px squares only when a height limit asks for them
        const heights = [], place = [];
        PANELS.forEach(([key], p) => {
          const pw = widths[p], labels = [];
          let y = title;
          const groups = [...new Set(this.tensors.filter((t) => t.panel === key).map((t) => t.group))];
          for (const g of groups) {
            const ts = this.tensors.filter((t) => t.panel === key && t.group === g);
            const items = ts.filter((t) => !t.vec).map((t) => ({ w: t.dc * cell, h: t.dr * cell, sub: [[t, 0, 0]] }));
            const vecs = ts.filter((t) => t.vec);
            if (vecs.length) {                               // all of a group's vectors in one column
              const st = { w: 0, h: 0, sub: [] };
              for (const t of vecs) { st.sub.push([t, 0, st.h]); st.h += t.dr * cell + 2; st.w = Math.max(st.w, t.dc * cell); }
              st.h -= 2; items.push(st);
            }
            labels.push([g, y]); y += glab;
            let x = 0, rowH = 0;
            for (const it of items) {
              if (x > 0 && x + it.w > pw) { x = 0; y += rowH + tg; rowH = 0; }
              for (const [t, sx, sy] of it.sub) place.push([t, p, x + sx, y + sy]);
              x += it.w + tg; rowH = Math.max(rowH, it.h);
            }
            y += rowH + 8;
          }
          heights.push({ h: y - 8, labels });
        });
        const H = wide ? Math.max(...heights.map((o) => o.h)) : heights.reduce((s, o) => s + o.h + gap, -gap);
        best = { cell, place, heights, H };
        if (H <= (maxH || (wide ? 560 : 1400))) break;
      }
      this.cell = best.cell; this.H = best.H; this.W = cssW;
      let ox = 0, oy = 0;
      this.panels = PANELS.map(([key, label], p) => {
        const o = { key, label, x: wide ? ox : 0, y: wide ? 0 : oy, w: widths[p], labels: best.heights[p].labels };
        ox += widths[p] + gap; oy += best.heights[p].h + gap;
        return o;
      });
      for (const [t, p, x, y] of best.place) {
        const P = this.panels[p];
        t.rect = { x: P.x + x, y: P.y + y, w: t.dc * best.cell, h: t.dr * best.cell };
        t.inv = new Int32Array(t.dc * t.dr).fill(-1);
        for (let i = 0; i < t.w.length; i++) t.inv[t.ys[i] * t.dc + t.xs[i]] = i;
      }
      // Still too tall at the smallest squares (a short window): shrink the whole picture to fit.
      this.scale = maxH && this.H > maxH ? maxH / this.H : 1;
      this.cv.width = cssW; this.cv.height = this.H;
      this.dpr = root.devicePixelRatio || 1;
      this.ov.width = Math.round(cssW * this.dpr); this.ov.height = Math.round(this.H * this.dpr);
      for (const c of [this.cv, this.ov]) { c.style.width = cssW * this.scale + "px"; c.style.height = this.H * this.scale + "px"; }
      this.img = this.ctx.createImageData(cssW, this.H);
      this.px = new Uint32Array(this.img.data.buffer);
      this.full = true;                                      // new layout: repaint everything
    }

    // Only what changed gets redrawn. A tensor is "dirty" when its glow changed since the last draw;
    // "lit" while any of its squares still glows (above the 0.03 the colours ignore).
    needsDraw() { return this.full || this.overlayDirty || this.tensors.some((t) => t.dirty); }

    apply(op) {
      const now = new Set();
      for (const part of op.parts) {
        const t = this.byName[part.name];
        if (!t) continue;
        now.add(t);
        for (let i = 0; i < t.disp.length; i++) if (part.act[i] > t.disp[i]) t.disp[i] = part.act[i];
        t.lit = t.dirty = true;
      }
      this.setActive(now);
    }

    setActive(set) {                           // outlines: redraw the overlay only if the set changed
      const same = set.size === this.active.size && [...set].every((t) => this.active.has(t));
      this.active = set;
      if (!same) this.overlayDirty = true;
    }

    clearGlow() { for (const t of this.tensors) { t.disp.fill(0); t.lit = false; t.dirty = true; } this.setActive(new Set()); }

    decay(dt) {                                // fades the glow; skips tensors with nothing lit
      const f = Math.exp(-dt / this.tau);
      for (const t of this.tensors) {
        if (!t.lit) continue;
        let mx = 0;
        const d = t.disp;
        for (let i = 0; i < d.length; i++) { d[i] *= f; if (d[i] > mx) mx = d[i]; }
        t.dirty = true;                        // its glow changed (incl. the last fade to unlit)
        t.lit = mx > 0.03;
      }
    }

    draw() {
      const px = this.px, W = this.W, cell = this.cell, sq = cell >= 3 ? cell - 1 : cell, lut = this.lut;
      const full = this.full, drawn = [];
      if (full) px.fill(this.bgPx);
      for (const t of this.tensors) {
        if (!full && !t.dirty) continue;       // unchanged tensors keep their pixels
        t.dirty = false; drawn.push(t);
        const { x: x0, y: y0 } = t.rect, w = t.w, disp = t.disp, mx = t.mx;
        for (let i = 0; i < w.length; i++) {
          const v = w[i] / mx, mag = Math.sqrt(v < 0 ? -v : v);
          const d = disp[i], a = d > 0.03 ? Math.max(0.06 + 0.2 * mag, 0.3 + 0.7 * d) : 0.06 + 0.2 * mag;
          const c = lut[(v < 0 ? 256 : 0) + Math.min(255, (a * 255) | 0)];
          const o0 = (y0 + t.ys[i] * cell) * W + x0 + t.xs[i] * cell;
          for (let yy = 0; yy < sq; yy++) { const o = o0 + yy * W; for (let xx = 0; xx < sq; xx++) px[o + xx] = c; }
        }
      }
      if (full) this.ctx.putImageData(this.img, 0, 0);
      else for (const t of drawn) this.ctx.putImageData(this.img, 0, 0, t.rect.x, t.rect.y, t.rect.w, t.rect.h);   // upload only that tensor
      this.full = false;
      if (!full && !this.overlayDirty) return;   // labels and outlines only change with the active set, layout or colours
      this.overlayDirty = false;

      const ctx = this.octx;
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      ctx.clearRect(0, 0, this.W, this.H);
      ctx.textBaseline = "top";
      for (const p of this.panels) {
        const n = this.tensors.filter((t) => t.panel === p.key).reduce((s, t) => s + t.w.length, 0);
        ctx.fillStyle = this.col.fgs; ctx.font = '500 12px "Noto Sans Mono", monospace';
        ctx.fillText(`[ ${p.label} ]`, p.x, p.y);
        ctx.fillStyle = this.col.muted; ctx.font = '500 11px "Noto Sans Mono", monospace';
        const kib = `${(n * 4 / 1024).toFixed(1)} KIB`, lw = 12 + 8 * (p.label.length + 4);   // ~title width
        let right = `${n.toLocaleString("en-US")} PARAMS / ${kib}`;
        if (lw + ctx.measureText(right).width > p.w) right = kib;                             // narrow panel
        ctx.fillText(right, p.x + p.w - ctx.measureText(right).width, p.y + 1);
        ctx.font = '500 10px "Noto Sans Mono", monospace';
        for (const [g, y] of p.labels) ctx.fillText(g.toUpperCase(), p.x, p.y + y);
      }
      ctx.strokeStyle = this.col.reds; ctx.lineWidth = 1.5;
      for (const t of this.active) ctx.strokeRect(t.rect.x - 2, t.rect.y - 2, t.rect.w + 3, t.rect.h + 3);
    }

    hit(x, y) {                                // css px -> { t, idx } or null
      x /= this.scale || 1; y /= this.scale || 1;
      for (const t of this.tensors) {
        const r = t.rect;
        if (x >= r.x && y >= r.y && x < r.x + r.w && y < r.y + r.h) {
          const idx = t.inv[Math.floor((y - r.y) / this.cell) * t.dc + Math.floor((x - r.x) / this.cell)];
          if (idx >= 0) return { t, idx };
        }
      }
      return null;
    }
  }

  root.Viz = Viz;
})(window);
