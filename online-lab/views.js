// Full-width views: Project (new, templates, saved, import), Training and
// Inference. Each is a function of the state that returns the page's HTML.
(() => {
  const L = window.Lab, page = document.getElementById("page"), SAVES = "lab:projects";
  const saves = () => { try { return JSON.parse(localStorage.getItem(SAVES)) || {}; } catch { return {}; } };
  const kv = rows => `<dl class="kv mono">${rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>`;
  const sci = n => n ? n.toExponential(2).replace("e+", "e") : "0";
  let dataset = null;  // stats for a text file picked in Training; the text itself is not kept

  L.pages = {
    project(s) {
      const saved = Object.entries(saves()).sort((a, b) => b[1].saved.localeCompare(a[1].saved));
      return `<p class="mono muted">[ PROJECT ]</p><h1>${L.esc(s.project.name)}</h1>
        <div class="grid"><div>
          <h3 class="mono">[ THIS PROJECT ]</h3>
          ${kv([["COMPONENTS", s.project.nodes.length], ["PARAMS", s.report.params.toLocaleString()], ["ISSUES", s.report.issues.length]])}
          <button class="btn mono red" data-do="save">SAVE TO BROWSER</button><button class="btn mono" data-do="new">NEW BLANK</button>
          <label class="btn mono" style="cursor:pointer">IMPORT JSON<input type="file" accept=".json,application/json" data-do="import" hidden></label>
          <p class="muted">Work saves itself as you go. Save a named copy to keep several projects side by side.</p>
          <h3 class="mono">[ SAVED ]</h3>
          ${saved.length ? `<ul class="issues">${saved.map(([name, v]) => `<li><button data-open="${L.esc(name)}"><b>${v.saved.slice(0, 10)}</b>${L.esc(name)}</button></li>`).join("")}</ul>
            <button class="btn mono" data-do="clear">DELETE ALL SAVED</button>` : '<p class="mono muted">NOTHING SAVED YET</p>'}
        </div><div>
          <h3 class="mono">[ START FROM A TEMPLATE ]</h3>
          <ul class="issues">${L.templates.map((t, i) => `<li><button data-tpl="${i}"><b>${String(i + 1).padStart(2, "0")}</b><strong>${t.name}</strong><br><span class="muted">${t.note}</span></button></li>`).join("")}</ul>
          <p class="muted">Templates replace the current canvas. Save first if you want to keep it.</p>
        </div></div>`;
    },

    training(s) {
      const t = s.project.training, r = s.report, T = r.context;
      const tokStep = t.batch * t.accum * T, total = tokStep * t.steps;
      const f = (key, label, kind, o = {}) => L.field({ key, label, kind, ...o }, t[key], "training");
      return `<p class="mono muted">[ TRAINING ]</p><h1>Train.</h1>
        <div class="grid"><div>
          <h3 class="mono">[ OPTIMIZER ]</h3>
          ${L.field({ key: "optimizer", label: "Optimizer", kind: "sel", options: ["adamw", "sgd", "none"] }, s.project.settings.optimizer, "settings")}
          ${f("lr", "Learning rate", "num")}${f("schedule", "Schedule", "sel", { options: ["cosine", "linear", "constant"] })}
          ${f("warmup", "Warmup steps", "int")}${f("weight_decay", "Weight decay", "num", { step: 0.01 })}
          <details class="advanced"><summary class="mono">ADVANCED</summary>${f("clip", "Gradient clip (0 = off)", "num")}${f("seed", "Random seed", "int")}</details>
          <h3 class="mono">[ RUN ]</h3>
          ${f("steps", "Steps", "int", { min: 1 })}${f("batch", "Batch size", "int", { min: 1 })}${f("accum", "Gradient accumulation", "int", { min: 1 })}
        </div><div>
          <h3 class="mono">[ DATA ]</h3>
          <label class="btn mono" style="cursor:pointer">PICK A TEXT FILE<input type="file" accept=".txt,text/plain" data-do="data" hidden></label>
          ${dataset ? kv([["FILE", L.esc(dataset.name)], ["CHARACTERS", dataset.chars.toLocaleString()], ["EST. TOKENS", dataset.tokens.toLocaleString()], ["EPOCHS", dataset.tokens ? (total / dataset.tokens).toFixed(2) : "-"]]) : '<p class="mono muted">NO DATA YET. THE FILE STAYS ON THIS DEVICE.</p>'}
          <h3 class="mono">[ ESTIMATES ]</h3>
          ${kv([["TOKENS / STEP", tokStep.toLocaleString()], ["TOTAL TOKENS", total.toLocaleString()],
            ["COMPUTE", sci(6 * r.active * total) + " FLOP"], ["COMPUTE-OPTIMAL", `~${L.fmtCount(20 * r.params)} tokens`],
            ["MEMORY", "~" + L.fmtBytes(r.memory.training)]])}
          <p class="muted">Compute is the usual 6 × parameters × tokens rule of thumb. Compute-optimal follows the Chinchilla rule of about 20 tokens per parameter.</p>
          <button class="btn mono red" disabled>START TRAINING</button>
          <p class="note mono">TRAINING IN THE BROWSER IS NOT BUILT YET. FOR NOW: DESIGN HERE, EXPORT TO PYTORCH AND TRAIN THERE.</p>
        </div></div>`;
    },

    inference(s) {
      const r = s.report, sampler = s.project.nodes.find(n => n.type === "sampler");
      const bp = L.BYTES[s.project.settings.precision];
      return `<p class="mono muted">[ INFERENCE ]</p><h1>Generate.</h1>
        <div class="grid"><div>
          <h3 class="mono">[ SAMPLING ]</h3>
          ${sampler ? kv(Object.entries(sampler.p).map(([k, v]) => [k.toUpperCase().replace("_", " "), v])) + `<button class="btn mono" data-edit="${sampler.id}">EDIT SAMPLER</button>`
            : '<p class="muted">No Sampler in the model. Add one after the LM Head to set how tokens are picked.</p>'}
          <h3 class="mono">[ PROMPT ]</h3>
          <textarea class="mono" rows="5" placeholder="ONCE UPON A TIME" aria-label="Prompt" disabled></textarea>
          <button class="btn mono red" disabled>GENERATE</button>
          <p class="note mono">GENERATION NEEDS TRAINED WEIGHTS, WHICH COME WITH IN-BROWSER TRAINING.</p>
        </div><div>
          <h3 class="mono">[ ESTIMATES ]</h3>
          ${kv([["COMPUTE / TOKEN", sci(2 * r.active) + " FLOP"], ["KV CACHE / SEQUENCE", L.fmtBytes(r.kv * bp)],
            ["WEIGHTS", L.fmtBytes(r.memory.weights)], ["TOTAL AT BATCH " + s.project.settings.batch, "~" + L.fmtBytes(r.memory.inference)]])}
          <p class="muted">Each new token costs about 2 × parameters in compute. The key/value cache keeps every earlier token's keys and values so they aren't recomputed.</p>
        </div></div>`;
    },
  };

  function render(s) {
    if (s.view === "architecture") return;
    const y = page.scrollTop;
    page.innerHTML = L.pages[s.view](s);
    page.scrollTop = y;
  }

  page.addEventListener("click", e => {
    const d = e.target.closest("[data-do],[data-tpl],[data-open],[data-edit]");
    if (!d || d.tagName === "INPUT") return;
    const s = L.state;
    if (d.dataset.tpl) { L.load(L.templates[+d.dataset.tpl].make()); L.setView("architecture"); L.tidy(false); }
    else if (d.dataset.open) { const v = saves()[d.dataset.open]; if (v) { L.load(v.project); L.setView("architecture"); L.fit(); } }
    else if (d.dataset.edit) { L.setView("architecture"); L.select({ kind: "node", id: d.dataset.edit }); }
    else if (d.dataset.do === "save") {
      const all = saves(); all[s.project.name] = { saved: new Date().toISOString(), project: s.project };
      try { localStorage.setItem(SAVES, JSON.stringify(all)); } catch { alert("Browser storage is full. Export the project as JSON instead."); }
      L.refresh();
    } else if (d.dataset.do === "new" && confirm("Start a blank canvas? Unsaved work on this one is replaced.")) { L.load(L.blank()); L.setView("architecture"); }
    else if (d.dataset.do === "clear" && confirm("Delete every saved project from this browser?")) { localStorage.removeItem(SAVES); L.refresh(); }
  });
  page.addEventListener("change", async e => {
    const t = e.target, s = L.state;
    if (t.dataset.do === "import" && t.files[0]) {
      try { const p = JSON.parse(await t.files[0].text()); if (!Array.isArray(p.nodes)) throw 0; L.load(p); L.setView("architecture"); }
      catch { alert("That file isn't an Online Lab project."); }
    } else if (t.dataset.do === "data" && t.files[0]) {
      // rough token count: one per byte or character, or about four characters per subword token
      const text = await t.files[0].text(), method = s.project.nodes.find(n => n.type === "tokenizer")?.p.method;
      const tokens = method === "byte" ? new TextEncoder().encode(text).length : method === "char" ? text.length : Math.round(text.length / 4);
      dataset = { name: t.files[0].name, chars: text.length, tokens };
      L.refresh();
    } else if (t.dataset.scope === "training" || t.dataset.scope === "settings") {
      (t.dataset.scope === "training" ? s.project.training : s.project.settings)[t.dataset.key] = L.readField(t);
      L.commit();
    }
  });

  L.renderers.push(render);
})();
