// Right sidebar: settings for whatever is selected. A component shows its basic
// settings, then advanced ones behind a toggle; nothing selected shows the
// project settings, the model summary and any problems found.
(() => {
  const L = window.Lab, box = document.getElementById("config");
  let quiet = false;  // true while a field edit re-renders: keep the form, refresh the numbers
  let advOpen = false, lastSel = "";  // keep the advanced toggle and scroll position across re-renders

  function field(q, val, scope) {
    const help = q.help ? `<small>${q.help}</small>` : "";
    const attrs = `data-scope="${scope}" data-key="${q.key}" data-kind="${q.kind}"`;
    if (q.kind === "bool")
      return `<label class="field check"><span>${q.label}${help && "<br>" + help}</span><input type="checkbox" ${attrs}${val ? " checked" : ""}></label>`;
    let input;
    if (q.kind === "sel") input = `<select ${attrs}>${q.options.map(o => `<option${o === val ? " selected" : ""}>${o}</option>`).join("")}</select>`;
    else if (q.kind === "text") input = `<input type="text" ${attrs} value="${L.esc(val ?? "")}"${q.placeholder ? ` placeholder="${L.esc(q.placeholder)}"` : ""}>`;
    else input = `<input type="number" ${attrs} value="${val}" step="${q.step ?? (q.kind === "int" ? 1 : "any")}"${q.min != null ? ` min="${q.min}"` : ""}${q.max != null ? ` max="${q.max}"` : ""}>`;
    return `<label class="field"><span class="mono muted">${q.label.toUpperCase()}</span>${input}${help}</label>`;
  }

  function nodeStats(n, r) {
    const rows = [
      ["IN", r.ins ? r.ins.map(L.shape).join(", ") : "-"],
      ["OUT", r.out ? L.shape(r.out) : "-"],
      ["PARAMS", r.shared ? "shared" : L.fmtCount(r.params) + (r.params && r.mult > 1 ? ` ×${r.mult}` : "")],
    ];
    if (r.active !== r.params) rows.push(["ACTIVE", L.fmtCount(r.active)]);
    if (r.actMult > 1) rows.push(["RUNS", `${r.actMult} times`]);
    if (r.msg) rows.push(["STATUS", `<span style="color:var(--red)">${L.esc(r.msg)}</span>`]);
    return `<dl class="kv mono">${rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>`;
  }

  function nodeForm(state, n) {
    const spec = L.byType[n.type], r = state.report.res[n.id];
    const basic = spec.params.filter(q => !q.adv), adv = spec.params.filter(q => q.adv);
    let advanced = adv.map(q => field(q, n.p[q.key], "p")).join("");
    if (spec.count) {
      const peers = state.project.nodes.filter(m => m.type === n.type && m.id !== n.id && !m.share);
      advanced += `<label class="field"><span class="mono muted">SHARE WEIGHTS WITH</span><select data-scope="share">
        <option value="">none</option>${peers.map(m => `<option value="${m.id}"${n.share === m.id ? " selected" : ""}>${L.esc(L.label(m))} (${m.id})</option>`).join("")}
        </select><small>Reuse another component's weights. Sizes must match.</small></label>`;
    }
    return `<p class="mono muted">[ ${spec.cat.toUpperCase()} / ${n.id.toUpperCase()} ]</p>
      <h2>${L.esc(L.label(n))}</h2><p>${spec.desc}</p>
      <h3 class="mono">[ SETTINGS ]</h3>
      ${field({ key: "label", label: "Label", kind: "text", placeholder: spec.name }, n.label, "node")}
      ${basic.map(q => field(q, n.p[q.key], "p")).join("") || ""}
      ${advanced ? `<details class="advanced"${advOpen ? " open" : ""}><summary class="mono">ADVANCED</summary>${advanced}</details>` : ""}
      <h3 class="mono">[ TENSORS ]</h3><div id="stats">${nodeStats(n, r)}</div>
      <button class="btn mono" data-act="duplicate">DUPLICATE</button><button class="btn mono" data-act="delete">DELETE</button>`;
  }

  function projectForm(state) {
    const { project: p, report: r } = state;
    const sets = [
      { key: "name", label: "Project name", kind: "text" },
      { key: "precision", label: "Numerical precision", kind: "sel", options: Object.keys(L.BYTES) },
      { key: "batch", label: "Batch size (for memory)", kind: "int", min: 1 },
      { key: "optimizer", label: "Optimizer (for memory)", kind: "sel", options: ["adamw", "sgd", "none"] },
    ];
    const issues = r.issues.map(i => `<li><button data-go="${i.id}"><b>${i.status.toUpperCase()}</b>${L.esc(L.label(L.find({ kind: "node", id: i.id })))} - ${L.esc(i.msg)}</button></li>`).join("");
    return `<p class="mono muted">[ PROJECT ]</p><h2>${L.esc(p.name)}</h2>
      <p>Nothing selected. Pick a component to configure it.</p>
      <h3 class="mono">[ SETTINGS ]</h3>
      ${sets.map(q => field(q, q.key === "name" ? p.name : p.settings[q.key], q.key === "name" ? "name" : "settings")).join("")}
      <h3 class="mono">[ ESTIMATES ]</h3><div id="stats">${summary(r)}</div>
      <h3 class="mono">[ ISSUES ]</h3>${issues ? `<ul class="issues">${issues}</ul>` : '<p class="mono muted">NONE</p>'}
      <h3 class="mono">[ KEYS ]</h3><dl class="kv mono"><dt>DELETE</dt><dd>remove selected</dd><dt>CTRL+D</dt><dd>duplicate</dd>
      <dt>CTRL+Z</dt><dd>undo</dd><dt>WHEEL</dt><dd>zoom</dd><dt>DRAG INPUT</dt><dd>rewire</dd>
      <dt>TAP LIBRARY</dt><dd>add below selected</dd></dl>`;
  }

  const summary = r => `<dl class="kv mono">
    <dt>PARAMS</dt><dd>${r.params.toLocaleString()}</dd>
    ${r.active !== r.params ? `<dt>ACTIVE / TOKEN</dt><dd>${r.active.toLocaleString()}</dd>` : ""}
    <dt>WEIGHTS</dt><dd>${L.fmtBytes(r.memory.weights)}</dd>
    <dt>INFERENCE</dt><dd>~${L.fmtBytes(r.memory.inference)}</dd>
    <dt>TRAINING</dt><dd>~${L.fmtBytes(r.memory.training)}</dd></dl>
    <p class="mono muted" style="font-size:11px">Inference adds the key/value cache; training adds gradients, optimizer state and activations.</p>`;

  function render(state) {
    if (state.view !== "architecture") return;
    const n = state.sel?.kind === "node" && L.find(state.sel);
    if (quiet) {
      const stats = document.getElementById("stats");
      if (stats) stats.innerHTML = n ? nodeStats(n, state.report.res[n.id]) : summary(state.report);
      return;
    }
    const key = state.sel ? state.sel.kind + state.sel.id : "", y = box.scrollTop;
    if (n) box.innerHTML = nodeForm(state, n);
    else if (state.sel?.kind === "edge") {
      const e = L.find(state.sel), t = state.report.res[e.from].out;
      box.innerHTML = `<p class="mono muted">[ CONNECTION ]</p><h2>${L.esc(L.label(L.find({ kind: "node", id: e.from })))} → ${L.esc(L.label(L.find({ kind: "node", id: e.to })))}</h2>
        <dl class="kv mono"><dt>TENSOR</dt><dd>${t ? L.shape(t) : "-"}</dd><dt>INTO</dt><dd>${L.byType[L.find({ kind: "node", id: e.to }).type].inputs[e.port]}</dd></dl>
        <button class="btn mono" data-act="delete">DELETE</button>`;
    } else box.innerHTML = projectForm(state);
    box.scrollTop = key === lastSel ? y : 0;
    lastSel = key;
  }

  // a field's value, parsed by kind and clamped to its limits (shown back in the field)
  function read(t) {
    const kind = t.dataset.kind;
    if (kind === "bool") return t.checked;
    if (kind !== "int" && kind !== "num") return t.value;
    let v = kind === "int" ? parseInt(t.value, 10) : parseFloat(t.value);
    if (!Number.isFinite(v)) v = 0;
    if (t.min !== "") v = Math.max(+t.min, v);
    if (t.max !== "") v = Math.min(+t.max, v);
    t.value = v;
    return v;
  }

  box.addEventListener("change", e => {
    const t = e.target, { scope, key } = t.dataset, s = L.state;
    if (!scope) return;
    const v = read(t);
    const n = s.sel?.kind === "node" && L.find(s.sel);
    if (scope === "p") n.p[key] = v;
    else if (scope === "node") n.label = v.trim() || undefined;
    else if (scope === "share") n.share = v || null;
    else if (scope === "settings") s.project.settings[key] = v;
    else if (scope === "name") s.project.name = v.trim() || "Untitled model";
    quiet = scope === "p" || scope === "settings";
    L.commit();
    quiet = false;
  });
  box.addEventListener("click", e => {
    const act = e.target.closest("[data-act]")?.dataset.act, go = e.target.closest("[data-go]")?.dataset.go;
    if (act === "delete") L.removeSelected();
    if (act === "duplicate") L.duplicate();
    if (go) L.select({ kind: "node", id: go });
  });

  box.addEventListener("toggle", e => { if (e.target.matches("details.advanced")) advOpen = e.target.open; }, true);

  L.renderers.push(render);
  Object.assign(L, { field, readField: read });
})();
