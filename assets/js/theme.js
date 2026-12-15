(function () {
  var root = document.documentElement;
  var btn = document.getElementById("theme-toggle");
  if (btn) {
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
  }

  var filterBar = document.querySelector(".vr-filters");
  if (!filterBar) return;

  var buttons = Array.prototype.slice.call(filterBar.querySelectorAll(".vr-filter"));
  var items = Array.prototype.slice.call(document.querySelectorAll(".vr-item"));

  filterBar.addEventListener("click", function (e) {
    var target = e.target.closest(".vr-filter");
    if (!target) return;
    var topic = target.getAttribute("data-filter");

    buttons.forEach(function (b) {
      var active = b === target;
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-pressed", active ? "true" : "false");
    });

    items.forEach(function (item) {
      var match = topic === "all" || item.getAttribute("data-topic") === topic;
      item.hidden = !match;
    });
  });
})();
