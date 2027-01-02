// Left sidebar: searchable component library. Drag an item onto the canvas, or
// click it to add it below the selected component, wired up.
(() => {
  const L = window.Lab;
  const box = document.getElementById("library"), search = document.getElementById("search");

  function render() {
    const q = search.value.trim().toLowerCase();
    const html = L.CATS.map(([cat, title]) => {
      const items = L.specs.filter(s => s.cat === cat && (!q || `${s.name} ${s.desc} ${s.type}`.toLowerCase().includes(q)));
      if (!items.length) return "";
      return `<h2 class="lib-cat mono">[ ${title.toUpperCase()} ]</h2>` + items.map(s =>
        `<button class="lib-item" draggable="true" data-type="${s.type}"><b>${s.name}</b><span>${s.desc}</span></button>`).join("");
    }).join("");
    box.innerHTML = html || `<p class="lib-cat mono muted">NO MATCH</p>`;
  }

  search.addEventListener("input", render);
  box.addEventListener("dragstart", e => {
    const item = e.target.closest(".lib-item");
    if (!item) return;
    e.dataTransfer.setData("text/x-lab", item.dataset.type);
    e.dataTransfer.effectAllowed = "copy";
  });
  box.addEventListener("click", e => {
    const item = e.target.closest(".lib-item");
    if (item) L.place(item.dataset.type);
  });
  render();
})();
