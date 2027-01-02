// Central workspace: draws components and wires, and handles pan, zoom, drag,
// wiring (output port at the bottom to input port at the top) and layout.
(() => {
  const L = window.Lab;
  const $ = id => document.getElementById(id);
  const stage = $("stage"), world = $("world"), wires = $("wires"), layer = $("nodes");
  const view = { x: 0, y: 0, z: 1 };
  const esc = s => String(s).replace(/[&<>"]/g, c => `&${{ "&": "amp", "<": "lt", ">": "gt", '"': "quot" }[c]};`);
  const node = id => L.state.project.nodes.find(n => n.id === id);
  const el = id => layer.querySelector(`[data-id="${id}"]`);

  function render(state) {
    if (state.view !== "architecture") return;
    const { nodes } = state.project, rep = state.report;
    $("empty").hidden = nodes.length > 0;
    layer.innerHTML = nodes.map(n => {
      const spec = L.byType[n.type], r = rep.res[n.id];
      const sel = state.sel?.kind === "node" && state.sel.id === n.id;
      const right = r.shared ? "SHARED" : r.params ? L.fmtCount(r.params) : "";
      const mult = r.actMult > 1 ? ` ×${r.actMult}` : "";
      const out = r.status === "ok" || r.status === "warn" ? `→ ${L.shape(r.out)}${r.status === "warn" ? ` <em>${esc(r.msg)}</em>` : ""}` : `<em>${esc(r.msg)}</em>`;
      const ins = spec.inputs.map((name, i) => `<span class="port in" data-port="${i}" style="left:${(i + 1) / (spec.inputs.length + 1) * 100}%">${spec.inputs.length > 1 ? `<label class="mono">${name}</label>` : ""}</span>`).join("");
      return `<div class="node ${r.status}${sel ? " selected" : ""}" data-id="${n.id}" style="left:${n.x}px;top:${n.y}px">
        <header class="mono"><span>${spec.cat.toUpperCase()}${mult}</span><span>${right}</span></header>
        <h3>${esc(n.label || spec.name)}</h3><p class="sum mono">${esc(spec.summary(n.p))}</p>
        <p class="out mono">${out}</p>${ins}${spec.terminal ? "" : '<span class="port out"></span>'}</div>`;
    }).join("");
    drawWires();
    transform();
  }

  function portXY(id, port) {
    const n = node(id), e = el(id);
    if (port === "out") return [n.x + e.offsetWidth / 2, n.y + e.offsetHeight];
    const k = L.byType[n.type].inputs.length;
    return [n.x + e.offsetWidth * (port + 1) / (k + 1), n.y];
  }
  function curve([x1, y1], [x2, y2]) {
    const dy = Math.max(40, Math.abs(y2 - y1) / 2);
    const side = y2 - y1 > 260 && Math.abs(x2 - x1) < 120 ? 190 : 0;  // skip connections swing out to the side
    return `M${x1} ${y1}C${x1 + side} ${y1 + dy} ${x2 + side} ${y2 - dy} ${x2} ${y2}`;
  }

  function drawWires(draft) {
    const { project, report, sel } = L.state;
    let svg = "";
    for (const lp of report.loops) {  // a dashed box around each repeated section
      const ids = [lp.start, ...lp.body, lp.end].filter(el);
      const xs = ids.flatMap(id => [node(id).x, node(id).x + el(id).offsetWidth]);
      const ys = ids.flatMap(id => [node(id).y, node(id).y + el(id).offsetHeight]);
      const x = Math.min(...xs) - 24, y = Math.min(...ys) - 24, w = Math.max(...xs) + 64 - x, h = Math.max(...ys) - y + 24;
      svg += `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="none" stroke="var(--red)" stroke-dasharray="8 6" stroke-width="1.5"/>
        <text x="${x + w - 8}" y="${y + 18}" text-anchor="end">×${lp.times}${lp.share ? " SHARED" : ""}</text>`;
    }
    for (const e of project.edges) {
      if (!el(e.from) || !el(e.to)) continue;
      const d = curve(portXY(e.from, "out"), portXY(e.to, e.port)), id = L.edgeId(e);
      const t = report.res[e.from].out;
      svg += `<path d="${d}"${sel?.kind === "edge" && sel.id === id ? ' class="selected"' : ""}/>
        <path class="hit" data-edge="${id}" d="${d}"><title>${t ? L.shape(t) : "no tensor yet"}</title></path>`;
    }
    if (draft) svg += `<path class="draft" d="${curve(draft.a, draft.b)}"/>`;
    wires.innerHTML = svg;
  }

  function transform() {
    world.style.transform = `translate(${view.x}px,${view.y}px) scale(${view.z})`;
    stage.style.backgroundPosition = `${view.x}px ${view.y}px`;
    stage.style.backgroundSize = `${24 * view.z}px ${24 * view.z}px`;
    $("zoom-level").textContent = Math.round(view.z * 100) + "%";
  }
  const toWorld = (cx, cy) => {
    const b = stage.getBoundingClientRect();
    return [(cx - b.left - view.x) / view.z, (cy - b.top - view.y) / view.z];
  };
  function zoomAt(f, cx, cy) {
    const b = stage.getBoundingClientRect(), z = Math.min(2.5, Math.max(0.15, view.z * f));
    const [wx, wy] = toWorld(cx, cy);
    Object.assign(view, { z, x: cx - b.left - wx * z, y: cy - b.top - wy * z });
    transform();
  }
  function fit() {
    const ns = L.state.project.nodes, b = stage.getBoundingClientRect();
    if (!ns.length || !b.width) { Object.assign(view, { x: 40, y: 40, z: 1 }); return transform(); }
    const x0 = Math.min(...ns.map(n => n.x)) - 40, y0 = Math.min(...ns.map(n => n.y)) - 40;
    const x1 = Math.max(...ns.map(n => n.x + 240)) + 240, y1 = Math.max(...ns.map(n => n.y + 160)) + 20;
    // fit the width; for tall models keep text readable (55%+) and start at the top
    const z = Math.min(1, b.width / (x1 - x0), Math.max(0.55, b.height / (y1 - y0)));
    Object.assign(view, { z, x: (b.width - (x1 - x0) * z) / 2 - x0 * z, y: 20 - y0 * z });
    transform();
  }

  // tap-to-add: below the selected component, wired to it; otherwise at the centre
  function place(type) {
    const { sel, view: v } = L.state;
    if (v !== "architecture") return;
    const spec = L.byType[type], from = sel?.kind === "node" && node(sel.id);
    if (from && !L.byType[from.type].terminal && spec.inputs.length) {
      const h = el(from.id)?.offsetHeight || 110;
      return L.addNode(type, from.x, from.y + h + 60, {}, from.id);
    }
    const b = stage.getBoundingClientRect(), [x, y] = toWorld(b.left + b.width / 2 - 100, b.top + b.height / 3);
    const step = (L.state.project.nodes.length % 6) * 24;  // cascade so repeated taps don't stack exactly
    L.addNode(type, x + step, y + step);
  }

  // layered layout: rank by longest path from the inputs, one row per rank
  function tidy(record = true) {
    const { nodes, edges } = L.state.project, rank = {};
    for (const id of L.state.report.order) {
      const ups = edges.filter(e => e.to === id).map(e => rank[e.from] ?? 0);
      rank[id] = ups.length ? Math.max(...ups) + 1 : 0;
    }
    const rows = [];
    for (const n of nodes) (rows[rank[n.id] ?? 0] ||= []).push(n);
    let y = 0;
    for (const row of rows.filter(Boolean)) {
      row.forEach((n, i) => { n.x = (i - (row.length - 1) / 2) * 260; n.y = y; });
      y += Math.max(...row.map(n => el(n.id)?.offsetHeight || 110)) + 56;
    }
    L.commit(record); fit();
  }

  // pointer handling: pan, pinch, drag components, draw wires
  const pts = new Map();
  let act = null;
  stage.addEventListener("pointerdown", e => {
    if (e.button > 0 || e.target.closest(".zoom")) return;
    pts.set(e.pointerId, [e.clientX, e.clientY]);
    try { stage.setPointerCapture(e.pointerId); } catch { /* pointer already gone: carry on uncaptured */ }
    if (pts.size === 2) {  // a second finger turns a pan into a pinch; other gestures carry on
      if (!act || act.kind === "pan") act = { kind: "pinch", d: dist(), z: view.z };
      return;
    }
    if (pts.size > 2) return;
    const port = e.target.closest(".port"), box = e.target.closest(".node"), hit = e.target.closest("[data-edge]");
    const p = L.state.project;
    if (port?.classList.contains("in")) {
      const to = box.dataset.id, i = +port.dataset.port, old = p.edges.find(x => x.to === to && x.port === i);
      if (old) { p.edges.splice(p.edges.indexOf(old), 1); drawWires(); act = { kind: "wire", from: old.from, detached: true }; }
    } else if (port) act = { kind: "wire", from: box.dataset.id };
    else if (box) {
      const id = box.dataset.id;
      if (L.state.sel?.id !== id) L.select({ kind: "node", id });
      const n = node(id), [wx, wy] = toWorld(e.clientX, e.clientY);
      act = { kind: "drag", n, dx: wx - n.x, dy: wy - n.y, moved: false };
    } else if (hit) L.select({ kind: "edge", id: hit.dataset.edge });
    else { act = { kind: "pan", x: e.clientX - view.x, y: e.clientY - view.y, moved: false }; stage.classList.add("panning"); }
  });
  stage.addEventListener("pointermove", e => {
    if (!pts.has(e.pointerId) || !act) return;
    pts.set(e.pointerId, [e.clientX, e.clientY]);
    if (act.kind === "pinch") {
      const [a, b] = [...pts.values()];
      return zoomAt(act.z * dist() / act.d / view.z, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2);
    }
    const [wx, wy] = toWorld(e.clientX, e.clientY);
    if (act.kind === "pan") { view.x = e.clientX - act.x; view.y = e.clientY - act.y; act.moved = true; transform(); }
    else if (act.kind === "drag") {
      act.n.x = Math.round(wx - act.dx); act.n.y = Math.round(wy - act.dy); act.moved = true;
      const box = el(act.n.id); box.style.left = act.n.x + "px"; box.style.top = act.n.y + "px";
      drawWires();
    } else if (act.kind === "wire") {
      for (const t of layer.querySelectorAll(".target")) t.classList.remove("target");
      document.elementFromPoint(e.clientX, e.clientY)?.closest(".port.in")?.classList.add("target");
      drawWires({ a: portXY(act.from, "out"), b: [wx, wy] });
    }
  });
  function end(e) {
    pts.delete(e.pointerId);
    stage.classList.remove("panning");
    const a = act; act = null;
    if (!a || a.kind === "pinch") return;
    if (a.kind === "pan" && !a.moved && L.state.sel) L.select(null);
    if (a.kind === "drag" && a.moved) L.commit();
    if (a.kind === "wire") {
      for (const t of layer.querySelectorAll(".target")) t.classList.remove("target");
      const t = document.elementFromPoint(e.clientX, e.clientY), box = t?.closest(".node");
      const port = t?.closest(".port.in") || box?.querySelector(".port.in");  // dropping on a body uses its first input
      if (port && box && box.dataset.id !== a.from) L.connect(a.from, box.dataset.id, +port.dataset.port);
      else if (a.detached) L.commit();  // the wire was pulled off its input and let go
      else drawWires();
    }
  }
  stage.addEventListener("pointerup", end);
  stage.addEventListener("pointercancel", end);
  const dist = () => { const [a, b] = [...pts.values()]; return Math.hypot(a[0] - b[0], a[1] - b[1]) || 1; };

  stage.addEventListener("wheel", e => { e.preventDefault(); zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX, e.clientY); }, { passive: false });
  stage.addEventListener("dragover", e => { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; });
  stage.addEventListener("drop", e => {
    e.preventDefault();
    const type = e.dataTransfer.getData("text/x-lab");
    if (!L.byType[type]) return;
    const [x, y] = toWorld(e.clientX, e.clientY);
    L.addNode(type, x - 100, y - 20);
  });
  const centre = f => { const b = stage.getBoundingClientRect(); zoomAt(f, b.left + b.width / 2, b.top + b.height / 2); };
  $("zoom-in").addEventListener("click", () => centre(1.2));
  $("zoom-out").addEventListener("click", () => centre(1 / 1.2));
  $("zoom-fit").addEventListener("click", fit);
  $("tidy").addEventListener("click", () => tidy());

  L.renderers.push(render);
  Object.assign(L, { fit, place, tidy, esc });
})();
