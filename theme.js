// Light/dark toggle. The initial theme is set inline in <head> to avoid a flash.
(() => {
  const root = document.documentElement;
  const toggle = document.querySelector(".toggle");
  const sync = () => toggle.setAttribute("aria-checked", String(root.dataset.theme === "dark"));

  sync();
  toggle.addEventListener("click", () => {
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    localStorage.setItem("theme", root.dataset.theme);
    sync();
  });
})();
