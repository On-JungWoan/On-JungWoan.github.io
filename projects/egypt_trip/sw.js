// Offline copy of the trip page and its wallet (/projects/egypt_trip/).
// Network first, so edits and a rebuilt vault show up whenever there is a connection;
// the cached copy is used offline. The wallet vault stays encrypted in the cache.
var CACHE = "egypt-trip-v1";
var SCOPE = "/projects/egypt_trip/";
var CORE = ["./", "wallet/", "wallet/vault.bin", "wallet/manifest.webmanifest", "wallet/icon-180.png", "wallet/icon-192.png"];

self.addEventListener("install", function (event) {
  event.waitUntil(
    caches.open(CACHE)
      .then(function (cache) { return cache.addAll(CORE); })
      .then(function () { return self.skipWaiting(); })
  );
});

self.addEventListener("activate", function (event) {
  event.waitUntil(
    caches.keys().then(function (keys) {
      return Promise.all(keys.filter(function (key) {
        return key.indexOf("egypt-trip-") === 0 && key !== CACHE;
      }).map(function (key) { return caches.delete(key); }));
    }).then(function () { return self.clients.claim(); })
  );
});

function withTimeout(promise, ms) {
  return new Promise(function (resolve, reject) {
    var timer = setTimeout(function () { reject(new Error("timeout")); }, ms);
    promise.then(function (value) { clearTimeout(timer); resolve(value); }, function (error) { clearTimeout(timer); reject(error); });
  });
}

self.addEventListener("fetch", function (event) {
  var request = event.request;
  if (request.method !== "GET") return;
  var url = new URL(request.url);
  if (url.origin !== self.location.origin || url.pathname.indexOf(SCOPE) !== 0) return;

  event.respondWith(caches.open(CACHE).then(function (cache) {
    var fresh = request.mode === "navigate" ? request : new Request(request, { cache: "no-cache" });
    return withTimeout(fetch(fresh), 8000).then(function (response) {
      if (response && response.ok) cache.put(request, response.clone());
      return response;
    }).catch(function (error) {
      return cache.match(request, { ignoreSearch: true }).then(function (hit) {
        if (hit) return hit;
        if (request.mode === "navigate") {
          return cache.match(url.pathname.indexOf(SCOPE + "wallet/") === 0 ? "wallet/" : "./");
        }
        throw error;
      });
    });
  }));
});
