// Password lock for the trip page.
// The password is checked by decrypting wallet/vault.bin (PBKDF2-SHA256 + AES-GCM), so no fast
// hash of it is published. This lock only hides the page: the itinerary is still in the page
// source and trip-data.js. What is actually encrypted is the wallet under wallet/.
// After unlocking, the AES key stays in sessionStorage for this tab, so the wallet opens
// without asking again (and the wallet unlock opens this page the same way).
(function () {
  "use strict";

  var VAULT = "wallet/vault.bin";
  var SESSION = "egypt-trip-key";
  var body = document.body;

  if (!window.crypto || !window.crypto.subtle) {
    return;
  }

  function toB64(bytes) {
    var view = new Uint8Array(bytes), out = "";
    for (var i = 0; i < view.length; i += 0x8000) out += String.fromCharCode.apply(null, view.subarray(i, i + 0x8000));
    return btoa(out);
  }

  function fromB64(text) {
    var bin = atob(text), out = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  var vaultRequest = null;
  function getVault() {
    if (!vaultRequest) {
      vaultRequest = fetch(VAULT, { cache: "no-cache" }).then(function (res) {
        if (!res.ok) throw new Error("network");
        return res.arrayBuffer();
      }).then(function (buffer) {
        var bytes = new Uint8Array(buffer);
        if (String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]) !== "WLT1") throw new Error("format");
        return {
          iterations: new DataView(buffer).getUint32(4, false),
          salt: bytes.slice(8, 24),
          iv: bytes.slice(24, 36),
          data: bytes.slice(36)
        };
      });
      vaultRequest.catch(function () { vaultRequest = null; });
    }
    return vaultRequest;
  }

  function check(vault, key) {
    return crypto.subtle.decrypt({ name: "AES-GCM", iv: vault.iv }, key, vault.data).then(function () { return key; });
  }

  function fromSession(vault) {
    var saved = null;
    try { saved = JSON.parse(window.sessionStorage.getItem(SESSION) || "null"); } catch (error) { saved = null; }
    if (!saved || saved.salt !== toB64(vault.salt)) return Promise.reject(new Error("none"));
    return crypto.subtle.importKey("raw", fromB64(saved.key), { name: "AES-GCM" }, true, ["encrypt", "decrypt"])
      .then(function (key) { return check(vault, key); });
  }

  function remember(vault, key) {
    return crypto.subtle.exportKey("raw", key).then(function (raw) {
      try {
        window.sessionStorage.setItem(SESSION, JSON.stringify({ salt: toB64(vault.salt), key: toB64(raw) }));
      } catch (error) {
        // Without session storage the wallet asks for the password again.
      }
    });
  }

  var lock = document.createElement("div");
  lock.className = "lock";
  lock.setAttribute("role", "dialog");
  lock.setAttribute("aria-modal", "true");
  lock.setAttribute("aria-labelledby", "lock-title");
  lock.innerHTML =
    "<form class=\"lock-form\" novalidate>" +
    "<h2 id=\"lock-title\">여행 일정 열기</h2>" +
    "<p>비밀번호를 입력하세요. 탑승권·QR 지갑도 같이 열려요.</p>" +
    "<input type=\"text\" name=\"username\" autocomplete=\"username\" value=\"egypt-trip\" hidden>" +
    "<label class=\"sr-only\" for=\"lock-code\">비밀번호</label>" +
    "<input id=\"lock-code\" name=\"password\" type=\"password\" inputmode=\"numeric\" autocomplete=\"current-password\" enterkeyhint=\"go\">" +
    "<button type=\"submit\">열기</button>" +
    "<p class=\"lock-error\" aria-live=\"polite\"></p>" +
    "</form>";
  body.appendChild(lock);
  body.classList.add("is-locked");

  var form = lock.querySelector("form");
  var input = lock.querySelector("#lock-code");
  var button = lock.querySelector("button");
  var error = lock.querySelector(".lock-error");

  function unlock() {
    lock.remove();
    body.classList.remove("is-locked");
    document.dispatchEvent(new CustomEvent("trip:unlocked"));
  }

  getVault().then(fromSession).then(unlock, function () {
    if (document.body.contains(lock)) input.focus();
  });

  input.addEventListener("input", function () {
    error.textContent = "";
  });

  form.addEventListener("submit", function (event) {
    event.preventDefault();
    var password = input.value.trim();
    if (!password) {
      error.textContent = "비밀번호를 입력하세요.";
      return;
    }
    button.disabled = true;
    button.textContent = "여는 중…";
    getVault().then(function (vault) {
      return crypto.subtle.importKey("raw", new TextEncoder().encode(password), "PBKDF2", false, ["deriveKey"])
        .then(function (base) {
          return crypto.subtle.deriveKey(
            { name: "PBKDF2", salt: vault.salt, iterations: vault.iterations, hash: "SHA-256" },
            base,
            { name: "AES-GCM", length: 256 },
            true,
            ["encrypt", "decrypt"]
          );
        })
        .then(function (key) {
          return check(vault, key).catch(function () { throw new Error("password"); });
        })
        .then(function (key) { return remember(vault, key); });
    }).then(unlock).catch(function (problem) {
      error.textContent = problem && problem.message === "password"
        ? "비밀번호가 맞지 않아요."
        : "잠금을 풀려면 인터넷 연결이 한 번 필요해요.";
      input.select();
    }).then(function () {
      button.disabled = false;
      button.textContent = "열기";
    });
  });
}());
