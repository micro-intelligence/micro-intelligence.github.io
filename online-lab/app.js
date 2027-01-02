// App core: the project state, undo/redo history, autosave, the tabs and the
// status bar. Other modules register a renderer in Lab.renderers and call
// Lab.commit() after changing the project.
(() => {
  const L = window.Lab;
  const KEY = "lab:current";
  const $ = id => document.getElementById(id);

  const blank = name => ({
    version: 1, name: name || "Untitled model", nextId: 1, nodes: [], edges: [],
    settings: { precision: "fp32", batch: 8, optimizer: "adamw" },
    training: { lr: 3e-4, schedule: "cosine", warmup: 200, steps: 5000, batch: 8, accum: 1, weight_decay: 0.1, clip: 1, seed: 1337 },
  });

  const state = { project: null, sel: null, report: null, view: "architecture" };
  const undo = [], redo = [];
  let last = "";
  const save = json => { try { localStorage.setItem(KEY, json); } catch { /* storage full or blocked: keep working unsaved */ } };

  function refresh() {
    state.report = L.analyze(state.project);
    if (state.sel && !find(state.sel)) state.sel = null;
    for (const r of L.renderers) r(state);
    renderStatus();
    $("project-name").textContent = state.project.name.toUpperCase();
    $("undo").disabled = !undo.length;
    $("redo").disabled = !redo.length;
  }

  // record = false folds the change into the current history step (e.g. laying out a fresh template)
  function commit(record = true) {
    const now = JSON.stringify(state.project);
    if (now === last) return refresh();
    if (record) { undo.push(last); redo.length = 0; }
    last = now;
    if (undo.length > 200) undo.shift();
    save(now);
    refresh();
  }

  function restore(json) {
    state.project = JSON.parse(json); last = json;
    save(json);
    refresh();
  }
  const step = (from, to) => { if (from.length) { to.push(last); restore(from.pop()); } };

  function load(project) {
    const p = { ...blank(), ...project };
    p.settings = { ...blank().settings, ...project.settings };
    p.training = { ...blank().training, ...project.training };
    p.nodes = p.nodes.filter(n => L.byType[n.type]);  // drop anything this version doesn't know
    for (const n of p.nodes) n.p = { ...L.defaults(L.byType[n.type]), ...n.p };
    p.nextId = Math.max(p.nextId || 1, ...p.nodes.map(n => +String(n.id).slice(1) + 1 || 1));
    state.project = p; state.sel = null;
    undo.length = redo.length = 0;
    last = JSON.stringify(p);
    save(last);
    refresh();
    L.fit?.();
  }

  function find(sel) {
    const p = state.project;
    return sel.kind === "node" ? p.nodes.find(n => n.id === sel.id) : p.edges.find(e => edgeId(e) === sel.id);
  }
  const edgeId = e => `${e.to}:${e.port}`;

  function addNode(type, x, y, extra = {}, from = null) {
    const p = state.project, spec = L.byType[type];
    const n = { id: "n" + p.nextId++, type, x: Math.round(x), y: Math.round(y), p: L.defaults(spec), ...extra };
    p.nodes.push(n);
    if (from) p.edges.push({ from, to: n.id, port: 0 });
    state.sel = { kind: "node", id: n.id };
    commit();
    return n;
  }

  function connect(from, to, port) {
    const p = state.project;
    if (from === to) return;
    p.edges = p.edges.filter(e => !(e.to === to && e.port === port));
    p.edges.push({ from, to, port });
    commit();
  }

  function removeSelected() {
    const p = state.project, s = state.sel;
    if (!s) return;
    if (s.kind === "node") {
      p.nodes = p.nodes.filter(n => n.id !== s.id);
      p.edges = p.edges.filter(e => e.from !== s.id && e.to !== s.id);
      for (const n of p.nodes) if (n.share === s.id) n.share = null;
    } else p.edges = p.edges.filter(e => edgeId(e) !== s.id);
    state.sel = null;
    commit();
  }

  function duplicate() {
    const n = state.sel?.kind === "node" && find(state.sel);
    if (!n) return;
    addNode(n.type, n.x + 30, n.y + 30, { p: structuredClone(n.p), label: n.label });
  }

  function select(sel) { state.sel = sel; refresh(); }

  function renderStatus() {
    const r = state.report, s = state.project.settings, n = state.project.nodes.length;
    const bits = [
      ["COMPONENTS", n],
      ["PARAMS", L.fmtCount(r.params) + (r.active !== r.params ? ` (${L.fmtCount(r.active)} ACTIVE)` : "")],
      ["PRECISION", s.precision.toUpperCase()],
      ["CONTEXT", r.context || "-"],
      ["WEIGHTS", L.fmtBytes(r.memory.weights)],
      ["TRAIN MEM", "~" + L.fmtBytes(r.memory.training)],
      ["ISSUES", r.issues.length ? `<b>${r.issues.length}</b>` : "0"],
    ];
    $("statusbar").innerHTML = bits.map(([k, v]) => `<span><span class="muted">${k}</span> ${v}</span>`).join("");
  }

  function setView(view) {
    state.view = view;
    document.querySelector(".workspace").dataset.view = view;
    for (const t of document.querySelectorAll("[role=tab]")) t.setAttribute("aria-selected", String(t.dataset.view === view));
    refresh();
  }

  function start() {
    let saved = null;
    try { saved = JSON.parse(localStorage.getItem(KEY)); } catch { /* corrupt save: start blank */ }
    load(Array.isArray(saved?.nodes) ? saved : blank());
    for (const t of document.querySelectorAll("[role=tab]")) t.addEventListener("click", () => setView(t.dataset.view));
    $("undo").addEventListener("click", () => step(undo, redo));
    $("redo").addEventListener("click", () => step(redo, undo));
    document.addEventListener("keydown", e => {
      const typing = /INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName);
      const mod = e.ctrlKey || e.metaKey;
      if (typing) return;  // leave text fields their own undo and delete keys
      if (mod && e.key.toLowerCase() === "z") { e.preventDefault(); step(e.shiftKey ? redo : undo, e.shiftKey ? undo : redo); }
      else if (mod && e.key.toLowerCase() === "y") { e.preventDefault(); step(redo, undo); }
      else if (state.view !== "architecture") return;
      else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); removeSelected(); }
      else if (mod && e.key.toLowerCase() === "d") { e.preventDefault(); duplicate(); }
      else if (e.key === "Escape") select(null);
    });
  }

  Object.assign(L, { state, renderers: [], blank, refresh, commit, load, addNode, connect, removeSelected, duplicate, select, find, edgeId, start, setView });
})();
