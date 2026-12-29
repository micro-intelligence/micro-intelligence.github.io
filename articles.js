// Filter the article directory by tag.
(() => {
  const buttons = document.querySelectorAll(".filters button");
  const items = document.querySelectorAll(".directory li");

  buttons.forEach((button) => button.addEventListener("click", () => {
    const tag = button.dataset.tag;
    buttons.forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
    items.forEach((li) => { li.hidden = tag !== "all" && li.dataset.tag !== tag; });
  }));
})();
