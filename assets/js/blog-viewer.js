/* 블로그 글 본문의 사진·영상을 같은 화면에서 크게 보고 좌우로 넘기는 뷰어.
   대상: 사진 연재의 .diary-media(사진·영상)와, 링크로 감싸지 않은 본문 이미지.
   JavaScript가 없으면 기존처럼 사진 링크와 영상 컨트롤이 그대로 동작한다. */
(function () {
  "use strict";

  var prose = document.querySelector(".blog-shell--post .blog-prose");
  if (!prose) return;

  var entries = [];
  Array.prototype.forEach.call(prose.querySelectorAll(".diary-media, img"), function (node) {
    if (node.tagName === "IMG") {
      if (node.closest(".diary-media") || node.closest("a")) return;
      if (node.complete && node.naturalWidth && node.naturalWidth < 64) return;
      entries.push({ node: node, item: { type: "image", src: node.currentSrc || node.getAttribute("src"), alt: node.getAttribute("alt") || "" } });
      return;
    }
    var video = node.querySelector("video");
    if (video) {
      var source = video.querySelector("source");
      entries.push({ node: node, item: { type: "video", src: source ? source.getAttribute("src") : video.currentSrc, poster: video.getAttribute("poster"), alt: video.getAttribute("aria-label") || "" } });
      return;
    }
    var link = node.querySelector("a");
    var img = node.querySelector("img");
    if (!link && !img) return;
    entries.push({ node: node, item: { type: "image", src: link ? link.getAttribute("href") : img.getAttribute("src"), alt: img ? img.getAttribute("alt") || "" : "" } });
  });
  if (!entries.length) return;
  var items = entries.map(function (entry) { return entry.item; });

  var icon = {
    prev: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M15 5l-7 7 7 7"/></svg>',
    next: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 5l7 7-7 7"/></svg>',
    close: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>'
  };

  var box = document.createElement("div");
  box.className = "blog-viewer";
  box.hidden = true;
  box.setAttribute("role", "dialog");
  box.setAttribute("aria-modal", "true");
  box.setAttribute("aria-label", "사진 크게 보기");
  box.innerHTML =
    '<p class="blog-viewer__count" aria-live="polite"></p>' +
    '<button type="button" class="blog-viewer__btn blog-viewer__close" aria-label="닫기">' + icon.close + "</button>" +
    '<button type="button" class="blog-viewer__btn blog-viewer__prev" aria-label="이전 사진">' + icon.prev + "</button>" +
    '<button type="button" class="blog-viewer__btn blog-viewer__next" aria-label="다음 사진">' + icon.next + "</button>" +
    '<div class="blog-viewer__stage"></div>';
  document.body.appendChild(box);

  var stage = box.querySelector(".blog-viewer__stage");
  var count = box.querySelector(".blog-viewer__count");
  var closeBtn = box.querySelector(".blog-viewer__close");
  var prevBtn = box.querySelector(".blog-viewer__prev");
  var nextBtn = box.querySelector(".blog-viewer__next");
  var single = items.length === 1;
  prevBtn.hidden = single;
  nextBtn.hidden = single;
  count.hidden = single;
  var current = -1;
  var opener = null;
  var rootOverflow = "";

  function preload(index) {
    var item = items[index];
    if (item && item.type === "image") { var img = new Image(); img.src = item.src; }
  }

  function render(index) {
    current = index;
    var item = items[index];
    var media;
    resetZoom();
    stage.textContent = "";
    if (item.type === "video") {
      media = document.createElement("video");
      media.controls = true;
      media.autoplay = true;
      media.playsInline = true;
      if (item.poster) media.poster = item.poster;
      media.setAttribute("aria-label", item.alt);
      media.src = item.src;
    } else {
      media = document.createElement("img");
      media.src = item.src;
      media.alt = item.alt;
      media.decoding = "async";
      media.draggable = false;
    }
    media.className = "blog-viewer__media";
    stage.appendChild(media);
    box.classList.toggle("has-image", item.type !== "video");
    count.textContent = (index + 1) + " / " + items.length;
    prevBtn.disabled = index === 0;
    nextBtn.disabled = index === items.length - 1;
    preload(index - 1);
    preload(index + 1);
  }

  function open(index, trigger) {
    opener = trigger || null;
    if (box.hidden) {
      rootOverflow = document.documentElement.style.overflow;
      document.documentElement.style.overflow = "hidden";
      box.hidden = false;
      document.addEventListener("keydown", onKey);
    }
    render(index);
    closeBtn.focus();
  }

  function close() {
    resetZoom();
    stage.textContent = "";
    box.hidden = true;
    document.documentElement.style.overflow = rootOverflow;
    document.removeEventListener("keydown", onKey);
    if (opener) opener.focus();
  }

  function go(step) {
    var next = current + step;
    if (next >= 0 && next < items.length) render(next);
  }

  function onKey(event) {
    if (event.key === "Escape") { event.preventDefault(); close(); }
    else if (event.key === "ArrowLeft") { event.preventDefault(); go(-1); }
    else if (event.key === "ArrowRight") { event.preventDefault(); go(1); }
    else if (event.key === "Tab") {
      var focusable = Array.prototype.filter.call(box.querySelectorAll("button, video"), function (el) { return !el.disabled && !el.hidden; });
      var first = focusable[0];
      var last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
      else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
    }
  }

  closeBtn.addEventListener("click", close);
  prevBtn.addEventListener("click", function () { go(-1); });
  nextBtn.addEventListener("click", function () { go(1); });
  box.addEventListener("click", function (event) {
    if (suppressClick) return;
    if (event.target === box || event.target === stage) close();
  });

  // 휴대폰에서 옆으로 밀면 이전·다음 사진. 크게 본 상태이거나 두 손가락이면 넘기지 않는다.
  var startX = null;
  var startY = null;
  stage.addEventListener("touchstart", function (event) {
    if (zoom.on || event.touches.length !== 1) { startX = null; return; }
    startX = event.touches[0].clientX;
    startY = event.touches[0].clientY;
  }, { passive: true });
  stage.addEventListener("touchend", function (event) {
    if (startX === null || event.touches.length) return;
    var dx = event.changedTouches[0].clientX - startX;
    var dy = event.changedTouches[0].clientY - startY;
    startX = null;
    if (zoom.on) return;
    if (Math.abs(dx) > 48 && Math.abs(dx) > Math.abs(dy)) go(dx < 0 ? 1 : -1);
  });

  // ── 사진 확대 ────────────────────────────────────────────────
  // 누르면(탭하면) 누른 곳을 중심으로 크게, 크게 본 상태에서 한 번 더 누르면 처음 크기로 돌아온다.
  // 두 손가락으로 벌리거나 오므리면 배율이 바뀌고(확대 전후 모두), 크게 본 상태에서는 끌어서 옮긴다.
  // 처음 크기보다 작게, MAX_SCALE보다 크게 벌리면 덜 움직이다가 손을 떼면 한계치로 되돌아간다.
  // 데스크톱은 트랙패드 핀치(ctrl+휠, 사파리 gesture)로 배율을, 두 손가락 스크롤로 위치를 바꾼다.
  // 영상은 대상이 아니다.
  // 계산은 transform-origin 0 0 기준: 화면 위치 = 처음 왼쪽 위(base) + 이동량(x, y) + 배율 × 사진 안의 위치.
  var MAX_SCALE = 4;
  var zoom = { on: false, scale: 1, x: 0, y: 0, base: null, img: null };
  var pointers = new Map();
  var gesture = null;
  var suppressClick = false;
  var suppressTimer = null;

  function zoomableMedia() {
    var media = stage.firstChild;
    return media && media.tagName === "IMG" ? media : null;
  }

  // 사진을 누르고 뗀 뒤 따라오는 click이 창을 닫지 않게 잠깐 막는다.
  function holdClick() {
    suppressClick = true;
    clearTimeout(suppressTimer);
    suppressTimer = setTimeout(function () { suppressClick = false; }, 400);
  }

  // 화면보다 크면 빈틈이 생기지 않게, 작으면 처음 자리 가운데에 두되 화면 밖으로 나가지 않게 한다.
  function clampAxis(offset, start, size, view, baseSize) {
    if (size <= view) return Math.min(Math.max(start + (baseSize - size) / 2, 0), view - size) - start;
    return Math.min(-start, Math.max(view - start - size, offset));
  }

  function clampOffsets() {
    var b = zoom.base;
    zoom.x = clampAxis(zoom.x, b.left, b.width * zoom.scale, box.clientWidth, b.width);
    zoom.y = clampAxis(zoom.y, b.top, b.height * zoom.scale, box.clientHeight, b.height);
  }

  function applyZoom(animate) {
    var img = zoom.img;
    if (!img) return;
    img.classList.toggle("is-dragging", !animate);
    img.classList.toggle("is-zoomed", zoom.on);
    box.classList.toggle("is-zoomed", zoom.on);
    var plain = zoom.scale === 1 && !zoom.x && !zoom.y;
    img.style.transform = plain ? "" : "translate(" + zoom.x + "px, " + zoom.y + "px) scale(" + zoom.scale + ")";
  }

  // 처음 크기일 때의 자리를 기준(base)으로 잡는다.
  function beginZoom(img) {
    if (zoom.on && zoom.img === img && zoom.base) return true;
    img.style.transform = "";
    var rect = img.getBoundingClientRect();
    if (!rect.width || !rect.height) return false;
    zoom.img = img;
    zoom.base = rect;
    zoom.scale = 1;
    zoom.x = 0;
    zoom.y = 0;
    return true;
  }

  function unzoomed() {
    zoom.scale = 1;
    zoom.x = 0;
    zoom.y = 0;
    zoom.on = false;
  }

  // 화면의 (px, py)가 가리키는 사진 위치를 그대로 둔 채 배율만 바꾼다.
  function scaleAround(scale, px, py) {
    var b = zoom.base;
    var lx = (px - b.left - zoom.x) / zoom.scale;
    var ly = (py - b.top - zoom.y) / zoom.scale;
    zoom.scale = scale;
    zoom.x = px - b.left - lx * scale;
    zoom.y = py - b.top - ly * scale;
  }

  function toggleZoom(img, px, py) {
    if (!beginZoom(img)) return;
    if (zoom.on) {
      unzoomed();
    } else {
      // 원본 해상도만큼 키우되 2~3배 사이로 둔다.
      var natural = img.naturalWidth ? img.naturalWidth / zoom.base.width : 0;
      scaleAround(Math.min(Math.max(natural, 2), 3), px, py);
      zoom.on = true;
      clampOffsets();
    }
    applyZoom(true);
  }

  // 손을 뗐을 때 배율과 위치를 허용 범위 안으로 되돌린다.
  function settle(px, py) {
    if (!zoom.img) return;
    if (zoom.scale <= 1.05) {
      unzoomed();
    } else {
      if (zoom.scale > MAX_SCALE) scaleAround(MAX_SCALE, px, py);
      zoom.on = true;
      clampOffsets();
    }
    applyZoom(true);
  }

  function resetZoom() {
    if (zoom.img) {
      zoom.img.style.transform = "";
      zoom.img.classList.remove("is-zoomed", "is-dragging");
    }
    unzoomed();
    zoom.base = null;
    zoom.img = null;
    pointers.clear();
    gesture = null;
    box.classList.remove("is-zoomed");
  }

  function pinchInfo() {
    var p = [];
    pointers.forEach(function (point) { p.push(point); });
    return { d: Math.hypot(p[0].x - p[1].x, p[0].y - p[1].y) || 1, x: (p[0].x + p[1].x) / 2, y: (p[0].y + p[1].y) / 2 };
  }

  // 한계 밖으로 벌리거나 오므리면 덜 움직이게 한다(손을 떼면 settle이 되돌린다).
  function resist(scale) {
    if (scale > MAX_SCALE) return MAX_SCALE * Math.pow(scale / MAX_SCALE, 0.35);
    if (scale < 1) return Math.pow(scale, 0.35);
    return scale;
  }

  function capture(event) {
    try { event.target.setPointerCapture(event.pointerId); } catch (error) { /* 이미 끝난 포인터 */ }
  }

  stage.addEventListener("pointerdown", function (event) {
    var img = zoomableMedia();
    if (!img || event.button !== 0 || pointers.has(event.pointerId)) return;
    var touch = event.pointerType !== "mouse";
    var point = { x: event.clientX, y: event.clientY };
    if (!pointers.size) {
      // 마우스는 사진 위에서만, 손가락은 사진 밖에서 시작해도 받는다(두 손가락 확대용).
      if (event.target !== img && !touch) return;
      if (!beginZoom(img)) return;
      pointers.set(event.pointerId, point);
      capture(event);
      gesture = { type: "pan", x: point.x, y: point.y, startX: zoom.x, startY: zoom.y, moved: false, onImage: event.target === img };
      if (zoom.on) event.preventDefault();
      return;
    }
    if (pointers.size >= 2) return;
    pointers.set(event.pointerId, point);
    capture(event);
    var p = pinchInfo();
    gesture = { type: "pinch", d: p.d, x: p.x, y: p.y, scale: zoom.scale, startX: zoom.x, startY: zoom.y, lastX: p.x, lastY: p.y };
    event.preventDefault();
  });

  stage.addEventListener("pointermove", function (event) {
    if (!gesture || !pointers.has(event.pointerId)) return;
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (gesture.type === "pinch") {
      if (pointers.size < 2) return;
      var p = pinchInfo();
      var b = zoom.base;
      // 두 손가락 가운데가 처음에 가리키던 사진 위치를 지금 가운데로 옮긴다.
      var lx = (gesture.x - b.left - gesture.startX) / gesture.scale;
      var ly = (gesture.y - b.top - gesture.startY) / gesture.scale;
      zoom.scale = resist(gesture.scale * p.d / gesture.d);
      zoom.x = p.x - b.left - lx * zoom.scale;
      zoom.y = p.y - b.top - ly * zoom.scale;
      zoom.on = true;
      gesture.lastX = p.x;
      gesture.lastY = p.y;
      applyZoom(false);
      return;
    }
    var dx = event.clientX - gesture.x;
    var dy = event.clientY - gesture.y;
    if (!gesture.moved && Math.abs(dx) + Math.abs(dy) > 6) gesture.moved = true;
    if (!zoom.on || !gesture.moved) return;
    zoom.x = gesture.startX + dx;
    zoom.y = gesture.startY + dy;
    clampOffsets();
    applyZoom(false);
  });

  function endPointer(event) {
    if (!pointers.has(event.pointerId)) return;
    pointers.delete(event.pointerId);
    var g = gesture;
    if (!g) return;
    if (g.type === "pinch") {
      holdClick();
      if (pointers.size === 1) {
        // 한 손가락이 남으면 그 손가락으로 이어서 옮긴다.
        var rest = pointers.values().next().value;
        gesture = { type: "pan", x: rest.x, y: rest.y, startX: zoom.x, startY: zoom.y, moved: true, pinched: true, lastX: g.lastX, lastY: g.lastY };
        return;
      }
      gesture = null;
      settle(g.lastX, g.lastY);
      return;
    }
    if (pointers.size) return;
    gesture = null;
    if (zoom.img) zoom.img.classList.remove("is-dragging");
    if (g.pinched) {
      holdClick();
      settle(g.lastX, g.lastY);
      return;
    }
    if (g.moved) {
      holdClick();
      return;
    }
    if (event.type !== "pointerup" || !g.onImage) return;
    var img = zoomableMedia();
    if (!img) return;
    holdClick();
    toggleZoom(img, event.clientX, event.clientY);
  }
  stage.addEventListener("pointerup", endPointer);
  stage.addEventListener("pointercancel", endPointer);

  // 사진을 볼 때는 브라우저의 페이지 확대(두 손가락) 대신 위의 확대를 쓴다.
  // 아이폰 사파리는 touch-action(CSS) 말고 gesture 이벤트도 막아야 페이지가 확대되지 않는다.
  // 맥 사파리의 트랙패드 핀치도 gesture 이벤트로 들어오므로 이때는 직접 배율을 바꾼다.
  var gestureBaseScale = 1;
  box.addEventListener("gesturestart", function (event) {
    if (!zoomableMedia()) return;
    event.preventDefault();
    gestureBaseScale = zoom.scale;
  });
  box.addEventListener("gesturechange", function (event) {
    var img = zoomableMedia();
    if (!img) return;
    event.preventDefault();
    if (pointers.size || !beginZoom(img)) return;
    scaleAround(Math.min(Math.max(gestureBaseScale * event.scale, 1), MAX_SCALE), event.clientX, event.clientY);
    zoom.on = zoom.scale > 1.01;
    if (zoom.on) clampOffsets(); else unzoomed();
    applyZoom(false);
  });
  box.addEventListener("gestureend", function (event) {
    if (!zoomableMedia()) return;
    event.preventDefault();
    if (zoom.img) zoom.img.classList.remove("is-dragging");
  });

  // 트랙패드 핀치(크롬·엣지·파이어폭스는 ctrl+휠)로 배율, 크게 본 상태의 두 손가락 스크롤로 위치를 바꾼다.
  box.addEventListener("wheel", function (event) {
    var img = zoomableMedia();
    if (!img) return;
    if (event.ctrlKey) {
      event.preventDefault();
      if (!beginZoom(img)) return;
      scaleAround(Math.min(Math.max(zoom.scale * Math.exp(-event.deltaY * 0.01), 1), MAX_SCALE), event.clientX, event.clientY);
      zoom.on = zoom.scale > 1.01;
      if (zoom.on) clampOffsets(); else unzoomed();
      applyZoom(false);
    } else if (zoom.on) {
      event.preventDefault();
      zoom.x -= event.deltaX;
      zoom.y -= event.deltaY;
      clampOffsets();
      applyZoom(false);
    }
  }, { passive: false });

  window.addEventListener("resize", function () { if (zoom.on) resetZoom(); });

  function isPlainClick(event) {
    return event.button === 0 && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey;
  }

  entries.forEach(function (entry, index) {
    var node = entry.node;
    if (node.tagName === "IMG") {
      node.classList.add("blog-zoomable");
      node.setAttribute("tabindex", "0");
      node.setAttribute("role", "button");
      node.setAttribute("aria-label", (entry.item.alt ? entry.item.alt + " — " : "") + "크게 보기");
      node.addEventListener("click", function (event) { if (isPlainClick(event)) open(index, node); });
      node.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") { event.preventDefault(); open(index, node); }
      });
      return;
    }
    var video = node.querySelector("video");
    if (video) {
      video.removeAttribute("controls");
      video.setAttribute("tabindex", "-1");
      video.setAttribute("aria-hidden", "true");
      node.classList.add("is-video");
      var button = document.createElement("button");
      button.type = "button";
      button.className = "blog-media-play";
      button.setAttribute("aria-label", "영상 크게 보기: " + entry.item.alt);
      button.innerHTML = '<span aria-hidden="true"></span>';
      button.addEventListener("click", function () { open(index, button); });
      node.appendChild(button);
      return;
    }
    var link = node.querySelector("a");
    if (!link) return;
    // 테마(Minimal Mistakes)는 .jpg·.JPG·.png 링크에 자기 사진 팝업을 따로 붙인다.
    // 그대로 두면 이 뷰어 밑에 테마 팝업이 한 겹 더 열려서, 닫으면 같은 사진이 또 보인다.
    // 캡처 단계에서 먼저 받아 이벤트를 멈추면 테마 팝업은 열리지 않는다.
    link.addEventListener("click", function (event) {
      if (!isPlainClick(event)) return;
      event.preventDefault();
      event.stopImmediatePropagation();
      open(index, link);
    }, true);
  });
})();
