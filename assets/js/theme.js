(function () {
  var root = document.documentElement;
  var btn = document.getElementById("theme-toggle");
  if (!btn) return;

  var themeColorMeta = document.querySelector('meta[name="theme-color"]');

  function syncButton(theme) {
    var nextLabel = theme === "light" ? "Switch to dark theme" : "Switch to light theme";
    btn.setAttribute("aria-label", nextLabel);
    btn.title = nextLabel;
    if (themeColorMeta) {
      themeColorMeta.setAttribute("content", theme === "light" ? "#ffffff" : "#0d1117");
    }
  }

  syncButton(root.getAttribute("data-theme") === "light" ? "light" : "dark");

  btn.addEventListener("click", function () {
    var next = root.getAttribute("data-theme") === "light" ? "dark" : "light";
    root.setAttribute("data-theme", next);
    try {
      localStorage.setItem("theme", next);
    } catch (e) {}
    syncButton(next);
  });
})();
