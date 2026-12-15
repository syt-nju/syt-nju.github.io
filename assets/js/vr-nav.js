(function () {
  if (document.getElementById("syt-vr-nav")) return;

  var host = document.createElement("div");
  host.id = "syt-vr-nav";
  var shadow = host.attachShadow ? host.attachShadow({ mode: "open" }) : host;

  shadow.innerHTML =
    "<style>" +
    ":host{all:initial;position:fixed;left:16px;bottom:calc(16px + env(safe-area-inset-bottom,0px));z-index:2147483000;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Noto Sans CJK SC',sans-serif;}" +
    ".pill{display:inline-flex;align-items:center;gap:8px;padding:6px 12px;border-radius:999px;background:rgba(13,17,23,0.88);border:1px solid rgba(230,237,243,0.16);box-shadow:0 4px 16px rgba(0,0,0,0.22);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);font-size:12.5px;line-height:1.2;color:#8d96a0;opacity:0.9;transition:opacity 0.15s ease,border-color 0.15s ease;}" +
    ".pill:hover{opacity:1;border-color:rgba(230,237,243,0.3);}" +
    "a{color:#e6edf3;text-decoration:none;font-weight:500;white-space:nowrap;}" +
    "a:hover{color:#58a6ff;}" +
    ".sep{color:#6e7681;user-select:none;}" +
    ".author{color:#b1bac4;font-weight:400;}" +
    "@media (max-width:600px){:host{left:12px;bottom:calc(12px + env(safe-area-inset-bottom,0px));}.pill{padding:5px 10px;font-size:12px;gap:6px;}}" +
    "@media print{:host{display:none!important;}}" +
    "</style>" +
    '<nav class="pill" aria-label="Site navigation">' +
    '<a href="/visual-reading/">&larr; Visual Reading</a>' +
    '<span class="sep" aria-hidden="true">&middot;</span>' +
    '<a class="author" href="/">Yuteng Shen</a>' +
    "</nav>";

  document.body.appendChild(host);
})();
