(function () {
  "use strict";

  var data = window.EGYPT_TRIP_DATA;
  if (!data) {
    return;
  }

  var TZ = data.trip.timezone;
  var BLUE = "#1f3c88";
  var INK = "#1b2142";
  var CITY_ZOOM = 9;
  var MAX_ZOOM = 15;
  var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  var days = data.days;
  var stopById = new Map(data.stops.map(function (stop) { return [stop.id, stop]; }));
  var hubById = new Map(data.hubs.map(function (hub) { return [hub.id, hub]; }));
  var events = [];
  days.forEach(function (day) {
    day.events.forEach(function (event) {
      events.push(Object.assign({ day: day.id }, event));
    });
  });

  var dayMaps = new Map();
  var routeMap = null;

  // ---------- small helpers ----------

  function $(selector, root) {
    return (root || document).querySelector(selector);
  }

  function $all(selector, root) {
    return Array.from((root || document).querySelectorAll(selector));
  }

  function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, function (char) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[char];
    });
  }

  function partsIn(zone, date) {
    var parts = {};
    new Intl.DateTimeFormat("en-GB", {
      timeZone: zone, year: "numeric", month: "2-digit", day: "2-digit",
      hour: "2-digit", minute: "2-digit", hourCycle: "h23",
    }).formatToParts(date).forEach(function (part) { parts[part.type] = part.value; });
    return parts;
  }

  function dateIn(zone, date) {
    var p = partsIn(zone, date);
    return p.year + "-" + p.month + "-" + p.day;
  }

  function timeIn(zone, date) {
    var p = partsIn(zone, date);
    return p.hour + ":" + p.minute;
  }

  function koreanDate(isoDate) {
    var day = days.find(function (d) { return d.date === isoDate; });
    var bits = isoDate.split("-");
    var label = Number(bits[1]) + "월 " + Number(bits[2]) + "일";
    if (day) {
      return label + " " + day.weekday + "요일";
    }
    var weekday = "일월화수목금토".charAt(new Date(isoDate + "T12:00:00Z").getUTCDay());
    return label + " " + weekday + "요일";
  }

  function daysBetween(fromIso, toIso) {
    return Math.round((Date.parse(toIso + "T00:00:00Z") - Date.parse(fromIso + "T00:00:00Z")) / 86400000);
  }

  function durationText(ms) {
    var minutes = Math.max(0, Math.round(ms / 60000));
    if (minutes < 1) {
      return "곧";
    }
    var dayCount = Math.floor(minutes / 1440);
    var hours = Math.floor((minutes % 1440) / 60);
    var mins = minutes % 60;
    if (dayCount > 0) {
      return dayCount + "일" + (hours ? " " + hours + "시간" : "") + " 뒤";
    }
    if (hours > 0) {
      return hours + "시간" + (mins ? " " + mins + "분" : "") + " 뒤";
    }
    return mins + "분 뒤";
  }

  function getPoint(id) {
    return stopById.get(id) || hubById.get(id);
  }

  function getDay(id) {
    return days.find(function (day) { return day.id === Number(id); });
  }

  function searchUrl(stop) {
    return "https://www.google.com/maps/search/?api=1&query=" + encodeURIComponent(stop.query);
  }

  function goUrl(event) {
    var dir = event.directions;
    if (dir && stopById.has(dir.origin) && stopById.has(dir.destination)) {
      var params = new URLSearchParams({
        api: "1",
        origin: stopById.get(dir.origin).query,
        destination: stopById.get(dir.destination).query,
        travelmode: dir.mode || "driving",
      });
      return "https://www.google.com/maps/dir/?" + params.toString();
    }
    if (event.stops && event.stops.length && stopById.has(event.stops[0])) {
      return searchUrl(stopById.get(event.stops[0]));
    }
    return "";
  }

  function announce(text) {
    var live = $("#live-status");
    if (live) {
      live.textContent = text;
    }
  }

  function animate() {
    return !reduceMotion.matches;
  }

  function barHeight() {
    var bar = $(".bar");
    return bar ? bar.offsetHeight : 0;
  }

  function syncBarHeight() {
    document.documentElement.style.setProperty("--bar-h", barHeight() + "px");
  }

  // ---------- the now panel ----------

  var lastAnnounced = "";

  function eventStart(event) {
    return Date.parse(event.start);
  }

  function eventLeave(event) {
    return Date.parse(event.departAt || event.start);
  }

  function updateNow() {
    var now = new Date();
    var t = now.getTime();
    var today = dateIn(TZ, now);
    var todayDay = days.find(function (day) { return day.date === today; });
    var first = events[0];
    var last = events[events.length - 1];
    var current = null;
    events.forEach(function (event) {
      if (t >= eventStart(event) && t < Date.parse(event.end)) {
        current = event;
      }
    });
    var next = events.find(function (event) { return eventStart(event) > t; });

    var dateEl = $("#now-date");
    var labelEl = $("#now-label");
    var timeEl = $("#now-time");
    var titleEl = $("#now-title");
    var countdownEl = $("#now-countdown");
    var goEl = $("#now-go");
    var dayEl = $("#now-day");
    var currentEl = $("#now-current");

    if (t < eventStart(first)) {
      var wait = daysBetween(dateIn(TZ, now), data.trip.start);
      dateEl.textContent = "오늘은 " + koreanDate(dateIn(TZ, now)) + (wait > 0 ? ", 출발까지 " + wait + "일" : ", 오늘 출발");
    } else if (todayDay) {
      dateEl.textContent = koreanDate(today) + ", " + todayDay.id + "일째";
    } else {
      dateEl.textContent = "여행이 끝났어요";
    }

    if (todayDay && t >= eventStart(first)) {
      dayEl.hidden = false;
      dayEl.href = "#day-" + todayDay.id;
    } else {
      dayEl.hidden = true;
    }

    if (next) {
      var nextDate = getDay(next.day).date;
      var sameDay = todayDay && todayDay.date === nextDate;
      var label = t < eventStart(first) ? "첫 일정" : sameDay ? "다음 일정" : "다음 일정, " + koreanDate(nextDate);
      if (next.zone) {
        label += " (" + next.zone + ")";
      }
      labelEl.textContent = label;
      timeEl.hidden = false;
      timeEl.textContent = next.time;
      titleEl.textContent = next.title;

      var leave = eventLeave(next);
      var leaveFirst = next.departAt && leave > t && leave < eventStart(next);
      var countdown = durationText((leaveFirst ? leave : eventStart(next)) - t);
      countdownEl.textContent = (sameDay || t >= eventStart(first) ? "" : koreanDate(nextDate) + ", ") +
        (leaveFirst ? countdown + " 출발" : countdown);

      var url = goUrl(next);
      goEl.hidden = !url;
      if (url) {
        goEl.href = url;
        goEl.textContent = next.directions ? "길찾기" : "지도 앱에서 열기";
      }

      if (lastAnnounced !== next.id) {
        lastAnnounced = next.id;
        announce("다음 일정은 " + next.time + " " + next.title + "입니다.");
      }
    } else {
      labelEl.textContent = "모든 일정을 마쳤어요";
      timeEl.hidden = true;
      titleEl.textContent = "옥스퍼드에서 쉬고 한국행 짐 싸기";
      countdownEl.textContent = "";
      goEl.hidden = true;
    }

    if (current && (!next || current.id !== next.id)) {
      currentEl.hidden = false;
      currentEl.textContent = "지금: " + current.title;
    } else {
      currentEl.hidden = true;
    }

    // River position: days elapsed plus the fraction of today, in Egypt time.
    var progress = 0;
    if (t >= Date.parse(last.end)) {
      progress = 1;
    } else if (todayDay) {
      var clock = timeIn(TZ, now).split(":");
      progress = (todayDay.id - 1 + (Number(clock[0]) * 60 + Number(clock[1])) / 1440) / days.length;
    }
    $("#river-flow").style.width = (progress * 100) + "%";
    $("#river-dot").style.left = (progress * 100) + "%";

    $all("[data-clock]").forEach(function (cell) {
      cell.textContent = timeIn(cell.dataset.clock, now);
    });

    $all(".daynav a").forEach(function (link) {
      var day = getDay(link.dataset.day);
      link.classList.toggle("is-today", Boolean(todayDay) && day.id === todayDay.id);
    });

    // Rows and place cards share the event id, so both get the "now" and "next" marks.
    $all("[data-event]").forEach(function (item) {
      var event = events.find(function (e) { return e.id === item.dataset.event; });
      if (!event) {
        return;
      }
      var isPast = t >= Date.parse(event.end);
      var isCurrent = current && current.id === event.id;
      var isNext = next && next.id === event.id;
      item.classList.toggle("is-past", isPast && !isCurrent);
      item.classList.toggle("is-current", Boolean(isCurrent));
      item.classList.toggle("is-next", Boolean(isNext));
      var heading = item.querySelector("h3");
      var badge = heading && heading.querySelector(".live-badge");
      var text = isCurrent ? "지금" : isNext ? "다음" : "";
      if (!text && badge) {
        badge.remove();
      } else if (text && heading) {
        if (!badge) {
          badge = document.createElement("span");
          badge.className = "live-badge";
          heading.prepend(badge);
        }
        badge.textContent = text;
      }
    });
  }

  // ---------- maps ----------

  function baseMap(element, options) {
    var map = window.L.map(element, Object.assign({
      zoomControl: true,
      scrollWheelZoom: false,
      zoomSnap: 0.5,
    }, options || {}));
    // OpenStreetMap tiles need no key; CSS greys them out so the routes stand out.
    window.L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: "&copy; <a href=\"https://www.openstreetmap.org/copyright\">OpenStreetMap</a> contributors",
    }).addTo(map);
    return map;
  }

  function mapUnavailable(element) {
    element.innerHTML = "<p style=\"padding:20px;margin:0\">지도를 불러오지 못했어요. 일정의 길찾기 링크는 그대로 쓸 수 있어요.</p>";
  }

  function curve(from, to) {
    var dLat = to[0] - from[0];
    var dLng = to[1] - from[1];
    var perp = [-dLng, dLat];
    if (perp[0] < 0) {
      perp = [-perp[0], -perp[1]];
    }
    var control = [(from[0] + to[0]) / 2 + perp[0] * 0.15, (from[1] + to[1]) / 2 + perp[1] * 0.15];
    var points = [];
    for (var i = 0; i <= 40; i += 1) {
      var s = i / 40;
      var u = 1 - s;
      points.push([
        u * u * from[0] + 2 * u * s * control[0] + s * s * to[0],
        u * u * from[1] + 2 * u * s * control[1] + s * s * to[1],
      ]);
    }
    return points;
  }

  function dayLines(day) {
    var group = window.L.featureGroup();
    var ids = day.path && day.path.length ? day.path : day.stops;
    for (var i = 0; i < ids.length - 1; i += 1) {
      var a = getPoint(ids[i]);
      var b = getPoint(ids[i + 1]);
      if (!a || !b) {
        continue;
      }
      var from = [a.lat, a.lng];
      var to = [b.lat, b.lng];
      var via = (data.paths || {})[ids[i] + ">" + ids[i + 1]] || [];
      if (a.kind === "airport" && b.kind === "airport") {
        window.L.polyline(curve(from, to), { color: INK, weight: 2.5, opacity: 0.75, dashArray: "1 7", lineCap: "round", interactive: false }).addTo(group);
      } else if (a.kind === "station" && b.kind === "station") {
        var rail = [from].concat(via, [to]);
        window.L.polyline(rail, { color: BLUE, weight: 5, opacity: 0.9, interactive: false }).addTo(group);
        window.L.polyline(rail, { color: "#ffffff", weight: 2, opacity: 0.95, dashArray: "5 7", interactive: false }).addTo(group);
      } else {
        window.L.polyline([from].concat(via, [to]), { color: BLUE, weight: 3, opacity: 0.85, lineJoin: "round", interactive: false }).addTo(group);
      }
    }
    return group;
  }

  function stopIcon(stop, label, active, small) {
    var classes = ["stop-pin"];
    if (stop.optional) { classes.push("is-optional"); }
    if (active) { classes.push("is-active"); }
    if (small && !active) { classes.push("is-small"); }
    var size = small && !active ? 14 : 26;
    return window.L.divIcon({
      className: "stop-pin-icon",
      html: "<span class=\"" + classes.join(" ") + "\">" + escapeHtml(label) + "</span>",
      iconSize: [size, size],
      iconAnchor: [size / 2, size / 2],
      popupAnchor: [0, -size / 2],
    });
  }

  function cityIcon(hub) {
    var classes = ["city"];
    if (hub.via) { classes.push("is-via"); }
    if (hub.optional) { classes.push("is-optional"); }
    return window.L.divIcon({
      className: "city-icon",
      html: "<span class=\"" + classes.join(" ") + "\" data-side=\"" + escapeHtml(hub.labelSide || "right") + "\">" +
        "<i class=\"city-dot\"></i><span class=\"city-label\">" + escapeHtml(hub.name) + "</span></span>",
      iconSize: [0, 0],
      iconAnchor: [0, 0],
    });
  }

  function popupHtml(stop) {
    var dayText = stop.days.map(function (id) { return id + "일째"; }).join(", ");
    return "<p class=\"popup-name\">" + escapeHtml(stop.name) + "</p>" +
      "<p class=\"popup-note\">" + escapeHtml(dayText) + ", " + escapeHtml(stop.note) + "</p>" +
      "<a class=\"popup-link\" href=\"" + searchUrl(stop) + "\" target=\"_blank\" rel=\"noreferrer\">지도 앱에서 열기</a>";
  }

  // City labels sit beside their dots. Along the Nile the cities are close together,
  // so each label tries its preferred side, then the others, and hides if nothing fits.
  function layoutCities(map) {
    if (!map || !map.tripCities) {
      return;
    }
    var size = map.getSize();
    var visible = map.tripCities.filter(function (entry) { return map.hasLayer(entry.marker) && entry.marker.getElement(); });
    var placed = visible.map(function (entry) {
      var p = map.latLngToContainerPoint([entry.hub.lat, entry.hub.lng]);
      entry.point = p;
      return { left: p.x - 8, right: p.x + 8, top: p.y - 8, bottom: p.y + 8 };
    });
    // Keep labels clear of the zoom buttons in the top-left corner.
    placed.push({ left: 0, right: 50, top: 0, bottom: 80 });
    var order = visible.slice().sort(function (a, b) { return (a.hub.via ? 1 : 0) - (b.hub.via ? 1 : 0); });

    order.forEach(function (entry) {
      var root = entry.marker.getElement().querySelector(".city");
      var label = root.querySelector(".city-label");
      root.classList.remove("is-label-hidden");
      var w = label.offsetWidth;
      var h = label.offsetHeight;
      var preferred = entry.hub.labelSide || "right";
      var sides = [preferred].concat(["right", "left", "top", "bottom"].filter(function (s) { return s !== preferred; }));
      var chosen = "";
      [true, false].some(function (strict) {
        return sides.some(function (side) {
          var p = entry.point;
          var box = side === "left" ? { left: p.x - 12 - w, right: p.x - 12, top: p.y - h / 2, bottom: p.y + h / 2 }
            : side === "top" ? { left: p.x - w / 2, right: p.x + w / 2, top: p.y - 12 - h, bottom: p.y - 12 }
              : side === "bottom" ? { left: p.x - w / 2, right: p.x + w / 2, top: p.y + 12, bottom: p.y + 12 + h }
                : { left: p.x + 12, right: p.x + 12 + w, top: p.y - h / 2, bottom: p.y + h / 2 };
          var inside = box.left > 2 && box.top > 2 && box.right < size.x - 2 && box.bottom < size.y - 2;
          var clash = placed.some(function (o) {
            return box.left < o.right + 3 && box.right + 3 > o.left && box.top < o.bottom + 3 && box.bottom + 3 > o.top;
          });
          if ((strict && !inside) || clash) {
            return false;
          }
          chosen = side;
          placed.push(box);
          return true;
        });
      });
      root.dataset.side = chosen || preferred;
      root.classList.toggle("is-label-hidden", !chosen);
    });
  }

  function addCities(map, hubs, onClick) {
    map.tripCities = hubs.map(function (hub) {
      var marker = window.L.marker([hub.lat, hub.lng], {
        icon: cityIcon(hub),
        title: hub.name + ", 눌러서 확대",
        alt: hub.name,
        keyboard: true,
        zIndexOffset: hub.via ? 0 : 400,
      });
      marker.on("click", function () { onClick(hub); });
      return { hub: hub, marker: marker };
    });
  }

  function zoomIntoHub(map, hub, stopsInHub) {
    var list = stopsInHub.length ? stopsInHub : [hub];
    var bounds = window.L.latLngBounds(list.map(function (p) { return [p.lat, p.lng]; }));
    var zoom = list.length === 1 ? 14 : map.getBoundsZoom(bounds, false, window.L.point(80, 80));
    map.flyTo(bounds.getCenter(), Math.min(Math.max(zoom, CITY_ZOOM), MAX_ZOOM), { animate: animate(), duration: 0.6 });
  }

  function dayHubs(day) {
    var ids = new Set();
    day.stops.concat(day.path || []).forEach(function (id) {
      if (hubById.has(id)) {
        ids.add(id);
      } else if (stopById.has(id)) {
        ids.add(stopById.get(id).hub);
      }
    });
    return Array.from(ids).map(function (id) { return hubById.get(id); });
  }

  // Day maps live in a closed <details> under each day's heading and are built on first open.
  function ensureDayMap(dayId) {
    if (dayMaps.has(dayId)) {
      var existing = dayMaps.get(dayId);
      existing.invalidateSize();
      return existing;
    }
    var element = $("#day-map-" + dayId);
    if (!element) {
      return null;
    }
    if (!window.L) {
      mapUnavailable(element);
      return null;
    }
    var day = getDay(dayId);
    var map = baseMap(element);
    map.tripDay = day;
    map.tripFocused = [];
    map.tripLayer = window.L.layerGroup().addTo(map);
    map.tripStops = new Map();
    dayMaps.set(dayId, map);

    dayLines(day).addTo(map.tripLayer);
    day.stops.forEach(function (id, index) {
      var stop = stopById.get(id);
      var marker = window.L.marker([stop.lat, stop.lng], {
        icon: stopIcon(stop, String(index + 1), false, false),
        title: stop.name,
        alt: stop.name,
        riseOnHover: true,
      });
      marker.tripLabel = String(index + 1);
      marker.bindPopup(popupHtml(stop), { maxWidth: 240 });
      marker.on("click", function () { markFocused(dayId, [id]); });
      map.tripStops.set(id, marker);
    });
    addCities(map, dayHubs(day), function (hub) {
      zoomIntoHub(map, hub, day.stops.map(function (id) { return stopById.get(id); }).filter(function (stop) { return stop.hub === hub.id; }));
    });

    map.on("zoomend", function () { syncDayMarkers(map); });
    map.on("moveend", function () { layoutCities(map); });
    fitDay(map);
    syncDayMarkers(map);
    return map;
  }

  function fitDay(map) {
    var day = map.tripDay;
    var points = day.stops.concat(day.path || []).map(getPoint).filter(Boolean);
    if (!points.length) {
      return;
    }
    var bounds = window.L.latLngBounds(points.map(function (p) { return [p.lat, p.lng]; }));
    map.fitBounds(bounds, { padding: [36, 36], maxZoom: MAX_ZOOM, animate: false });
  }

  function syncDayMarkers(map) {
    // A day inside one city always shows its stops; city markers only help on travel days.
    var detail = map.getZoom() >= CITY_ZOOM || (map.tripCities || []).length < 2;
    map.tripStops.forEach(function (marker, id) {
      var active = map.tripFocused.includes(id);
      var show = detail || active;
      if (show && !map.tripLayer.hasLayer(marker)) {
        marker.addTo(map.tripLayer);
      } else if (!show && map.tripLayer.hasLayer(marker)) {
        map.tripLayer.removeLayer(marker);
      }
      var key = String(active);
      if (marker.tripKey !== key) {
        marker.tripKey = key;
        marker.setIcon(stopIcon(stopById.get(id), marker.tripLabel, active, false));
        marker.setZIndexOffset(active ? 1000 : 0);
      }
    });
    (map.tripCities || []).forEach(function (entry) {
      var hasActive = map.tripFocused.some(function (id) { return stopById.get(id).hub === entry.hub.id; });
      var show = !detail && !hasActive;
      if (show && !map.tripLayer.hasLayer(entry.marker)) {
        entry.marker.addTo(map.tripLayer);
      } else if (!show && map.tripLayer.hasLayer(entry.marker)) {
        map.tripLayer.removeLayer(entry.marker);
      }
    });
    layoutCities(map);
  }

  function markFocused(dayId, ids) {
    var section = $("#day-" + dayId);
    $all(".is-focused", section).forEach(function (item) { item.classList.remove("is-focused"); });
    $all(".show-on-map", section).forEach(function (button) {
      var own = button.dataset.stops.split(" ");
      if (own.some(function (id) { return ids.includes(id); })) {
        button.closest(".row, .card").classList.add("is-focused");
      }
    });
  }

  function showStopsOnMap(dayId, ids) {
    var box = $(".day-map-box[data-day=\"" + dayId + "\"]");
    if (!box) {
      return;
    }
    box.open = true;
    var map = ensureDayMap(dayId);
    if (!map) {
      return;
    }
    map.tripFocused = ids.slice();
    markFocused(dayId, ids);
    syncDayMarkers(map);

    var rect = box.getBoundingClientRect();
    var topLimit = barHeight();
    if (rect.top < topLimit || rect.bottom > window.innerHeight) {
      window.scrollTo({ top: rect.top + window.scrollY - topLimit - 12, behavior: animate() ? "smooth" : "auto" });
    }

    var stopsToShow = ids.map(function (id) { return stopById.get(id); }).filter(Boolean);
    if (stopsToShow.length === 1) {
      var marker = map.tripStops.get(ids[0]);
      var opened = false;
      var open = function () {
        if (!opened) {
          opened = true;
          syncDayMarkers(map);
          marker.openPopup();
        }
      };
      map.once("moveend", open);
      window.setTimeout(open, 900);
      map.flyTo([stopsToShow[0].lat, stopsToShow[0].lng], Math.max(map.getZoom(), 14), { animate: animate(), duration: 0.6 });
    } else if (stopsToShow.length > 1) {
      map.flyToBounds(window.L.latLngBounds(stopsToShow.map(function (s) { return [s.lat, s.lng]; })), {
        padding: [44, 44], maxZoom: MAX_ZOOM, animate: animate(), duration: 0.6,
      });
    }
    announce(stopsToShow.map(function (s) { return s.name; }).join(", ") + " 위치를 지도에 표시했어요.");
  }

  // Route map: the whole trip, cities when zoomed out, every stop when zoomed in.
  function ensureRouteMap() {
    if (routeMap || !$("#route-map")) {
      return;
    }
    if (!window.L) {
      mapUnavailable($("#route-map"));
      return;
    }
    routeMap = baseMap($("#route-map"));
    days.forEach(function (day) { dayLines(day).addTo(routeMap); });

    routeMap.tripStopLayer = window.L.layerGroup();
    data.stops.forEach(function (stop) {
      window.L.marker([stop.lat, stop.lng], {
        icon: stopIcon(stop, "", false, true),
        title: stop.name,
        alt: stop.name,
      }).bindPopup(popupHtml(stop), { maxWidth: 240 }).addTo(routeMap.tripStopLayer);
    });

    routeMap.tripCityLayer = window.L.layerGroup().addTo(routeMap);
    addCities(routeMap, data.hubs, function (hub) {
      zoomIntoHub(routeMap, hub, data.stops.filter(function (stop) { return stop.hub === hub.id; }));
    });
    routeMap.tripCities.forEach(function (entry) { entry.marker.addTo(routeMap.tripCityLayer); });

    var sync = function () {
      var detail = routeMap.getZoom() >= CITY_ZOOM;
      if (detail) {
        routeMap.removeLayer(routeMap.tripCityLayer);
        routeMap.addLayer(routeMap.tripStopLayer);
      } else {
        routeMap.removeLayer(routeMap.tripStopLayer);
        routeMap.addLayer(routeMap.tripCityLayer);
      }
      layoutCities(routeMap);
    };
    routeMap.on("zoomend", sync);
    routeMap.on("moveend", function () { layoutCities(routeMap); });
    routeMap.fitBounds(data.trip.overviewBounds, { padding: [20, 20] });
    sync();
  }

  // ---------- rating filter ----------

  function applyFilter(f) {
    $all(".filters button").forEach(function (button) {
      button.setAttribute("aria-pressed", String(button.dataset.f === f));
    });
    document.body.classList.toggle("is-filtered", f !== "all");
    $all(".card").forEach(function (card) {
      card.hidden = !(f === "all" || card.dataset.rating === f);
    });
    $all(".cards").forEach(function (group) {
      group.hidden = !group.querySelector(".card:not([hidden])");
    });
    $all(".pill").forEach(function (pill) {
      pill.hidden = !(f === "all" || pill.dataset.rating === f);
    });
    $all(".brow").forEach(function (row) {
      row.hidden = !row.querySelector(".pill:not([hidden])");
    });
    var any = false;
    $all(".day").forEach(function (section) {
      var visible = f === "all" || Boolean(section.querySelector(".card:not([hidden])"));
      section.hidden = !visible;
      var link = $(".daynav a[data-day=\"" + section.dataset.day + "\"]");
      if (link) {
        link.hidden = !visible;
      }
      if (visible) {
        any = true;
      }
    });
    $("#empty").hidden = any;
    trackDay();
  }

  // ---------- day nav follows the scroll ----------

  var trackQueued = false;

  function trackDay() {
    var limit = barHeight() + 80;
    var current = null;
    $all(".day:not([hidden])").forEach(function (section) {
      if (section.getBoundingClientRect().top <= limit) {
        current = section;
      }
    });
    $all(".daynav a").forEach(function (link) {
      if (current && link.dataset.day === current.dataset.day) {
        if (link.getAttribute("aria-current") !== "true") {
          link.setAttribute("aria-current", "true");
          var nav = link.parentElement;
          if (nav.scrollWidth > nav.clientWidth) {
            nav.scrollTo({ left: Math.max(0, link.offsetLeft - (nav.clientWidth - link.offsetWidth) / 2), behavior: animate() ? "smooth" : "auto" });
          }
        }
      } else {
        link.removeAttribute("aria-current");
      }
    });
  }

  function queueTrack() {
    if (trackQueued) {
      return;
    }
    trackQueued = true;
    window.requestAnimationFrame(function () {
      trackQueued = false;
      trackDay();
    });
  }

  // ---------- bookings and checklist ----------

  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      return navigator.clipboard.writeText(text);
    }
    return new Promise(function (resolve, reject) {
      var area = document.createElement("textarea");
      area.value = text;
      area.setAttribute("readonly", "");
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      var ok = document.execCommand("copy");
      area.remove();
      if (ok) { resolve(); } else { reject(new Error("copy failed")); }
    });
  }

  function initCopy() {
    $all(".copy").forEach(function (button) {
      button.addEventListener("click", function () {
        copyText(button.dataset.copy).then(function () {
          button.textContent = "복사됨";
          announce("복사했어요.");
          window.setTimeout(function () { button.textContent = "복사"; }, 1500);
        }).catch(function () {
          announce("복사하지 못했어요. 값을 길게 눌러 복사하세요.");
        });
      });
    });
  }

  function initTodo() {
    var key = "egypt-trip-todo";
    var saved = {};
    try {
      saved = JSON.parse(window.localStorage.getItem(key) || "{}");
    } catch (error) {
      saved = {};
    }
    var boxes = $all("[data-todo]");

    function counts() {
      $all(".todo-group").forEach(function (group) {
        var own = $all("[data-todo]", group);
        var done = own.filter(function (box) { return box.checked; }).length;
        $("[data-todo-count]", group).textContent = done + "/" + own.length;
        group.classList.toggle("is-done", done === own.length);
      });
    }

    function save() {
      try {
        window.localStorage.setItem(key, JSON.stringify(saved));
      } catch (error) {
        // Checks still work for this visit.
      }
    }

    boxes.forEach(function (box) {
      var id = box.dataset.todo;
      var entry = saved[id];
      // Booked items come pre-checked from the data (done: true). A click is remembered with the
      // default it overrode, so when an item later becomes booked the new default wins.
      if (entry && typeof entry === "object" && entry.d === box.defaultChecked) {
        box.checked = Boolean(entry.v);
      } else if (typeof entry === "boolean" && !box.defaultChecked) {
        box.checked = entry; // saved before items could start checked
      } else {
        box.checked = box.defaultChecked;
      }
      box.addEventListener("change", function () {
        saved[id] = { v: box.checked, d: box.defaultChecked };
        save();
        counts();
      });
    });
    $(".todo-reset").addEventListener("click", function () {
      saved = {};
      boxes.forEach(function (box) { box.checked = box.defaultChecked; });
      save();
      counts();
    });
    counts();
  }

  // ---------- wiring ----------

  function init() {
    syncBarHeight();

    $all(".filters button").forEach(function (button) {
      button.addEventListener("click", function () { applyFilter(button.dataset.f); });
    });

    $all(".day-map-box").forEach(function (box) {
      box.addEventListener("toggle", function () {
        if (box.open) {
          ensureDayMap(Number(box.dataset.day));
        }
      });
    });

    document.addEventListener("click", function (event) {
      var button = event.target.closest && event.target.closest(".show-on-map");
      if (button) {
        showStopsOnMap(Number(button.dataset.day), button.dataset.stops.split(" "));
      }
    });

    window.addEventListener("scroll", queueTrack, { passive: true });
    window.addEventListener("resize", function () {
      syncBarHeight();
      queueTrack();
      if (routeMap) { layoutCities(routeMap); }
      dayMaps.forEach(function (map) { layoutCities(map); });
    });

    ensureRouteMap();
    updateNow();
    trackDay();
    window.setInterval(updateNow, 30000);
    document.addEventListener("visibilitychange", function () {
      if (document.visibilityState === "visible") {
        updateNow();
      }
    });
    initCopy();
    initTodo();
  }

  init();
  document.addEventListener("trip:unlocked", function () {
    syncBarHeight();
    if (routeMap) { routeMap.invalidateSize(); layoutCities(routeMap); }
    dayMaps.forEach(function (map) { map.invalidateSize(); fitDay(map); });
  });
}());
