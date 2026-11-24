// Wallet drawer: the wallet (wallet/) slides in from the right over the trip page instead of
// navigating away. It is the wallet page itself in an iframe (?embed), which opens without a
// password because the trip page unlock left the key in this tab's sessionStorage.
// Links keep href="wallet/" so they still work without JavaScript.
(function () {
  "use strict";

  var SRC = "wallet/?embed";
  var body = document.body;
  var root = document.documentElement;
  var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var drawer, scrim, frame, lastFocus, closeTimer;
  var isOpen = false;

  function build() {
    if (drawer) return;
    scrim = document.createElement("div");
    scrim.className = "wallet-scrim";
    scrim.hidden = true;
    scrim.addEventListener("click", function () { close(); });

    drawer = document.createElement("aside");
    drawer.className = "wallet-drawer";
    drawer.setAttribute("role", "dialog");
    drawer.setAttribute("aria-modal", "true");
    drawer.setAttribute("aria-label", "지갑");
    drawer.hidden = true;

    frame = document.createElement("iframe");
    frame.className = "wallet-frame";
    frame.title = "지갑";
    frame.setAttribute("allow", "screen-wake-lock; clipboard-write; web-share");
    drawer.appendChild(frame);

    body.appendChild(scrim);
    body.appendChild(drawer);
  }

  function load() {
    build();
    if (!frame.getAttribute("src")) frame.setAttribute("src", SRC);
  }

  function open(push) {
    if (isOpen || body.classList.contains("is-locked")) return;
    load();
    isOpen = true;
    lastFocus = document.activeElement;
    window.clearTimeout(closeTimer);
    scrim.hidden = false;
    drawer.hidden = false;
    root.classList.add("wallet-open");
    if (push !== false && location.hash !== "#wallet") {
      history.pushState({ tripWallet: true }, "", "#wallet");
    }
    window.requestAnimationFrame(function () {
      window.requestAnimationFrame(function () {
        scrim.classList.add("is-open");
        drawer.classList.add("is-open");
        frame.focus();
      });
    });
  }

  function hide() {
    if (!isOpen) return;
    isOpen = false;
    scrim.classList.remove("is-open");
    drawer.classList.remove("is-open");
    root.classList.remove("wallet-open");
    closeTimer = window.setTimeout(function () {
      scrim.hidden = true;
      drawer.hidden = true;
    }, reduceMotion ? 0 : 300);
    if (lastFocus && lastFocus.focus) lastFocus.focus();
  }

  function close() {
    if (!isOpen) return;
    if (history.state && history.state.tripWallet) {
      history.back();
    } else {
      hide();
      if (location.hash === "#wallet") history.replaceState(null, "", location.pathname + location.search);
    }
  }

  window.addEventListener("popstate", function () {
    if (location.hash === "#wallet") open(false);
    else hide();
  });

  window.addEventListener("message", function (event) {
    if (event.origin !== location.origin || !event.data) return;
    if (event.data.type === "wallet:close") close();
    if (event.data.type === "wallet:locked") {
      history.replaceState(null, "", location.pathname + location.search);
      location.reload();
    }
  });

  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape" && isOpen) close();
  });

  document.addEventListener("click", function (event) {
    var link = event.target.closest && event.target.closest("a[data-wallet]");
    if (!link || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    open(true);
  });

  function ready() {
    if (body.classList.contains("is-locked")) return;
    if (location.hash === "#wallet") open(false);
    // Load the wallet in the background so the first open is instant.
    window.setTimeout(load, 1200);
  }

  document.addEventListener("trip:unlocked", ready);
  if (!body.classList.contains("is-locked")) ready();
}());
