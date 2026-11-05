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

  var startX = null;
  var startY = null;
  stage.addEventListener("touchstart", function (event) {
    startX = null;
    if (zoom.on || event.touches.length !== 1) return;
    startX = event.touches[0].clientX;
    startY = event.touches[0].clientY;
  }, { passive: true });
  stage.addEventListener("touchend", function (event) {
    if (startX === null) return;
    var dx = event.changedTouches[0].clientX - startX;
    var dy = event.changedTouches[0].clientY - startY;
    startX = null;
    if (Math.abs(dx) > 48 && Math.abs(dx) > Math.abs(dy)) go(dx < 0 ? 1 : -1);
  });

  // 확대창 안에서 사진을 누르면 누른 곳을 중심으로 크게, 한 번 더 누르면 원래 크기로 돌아온다.
  // 크게 본 상태에서는 끌어서 다른 부분을 본다. 영상은 대상이 아니다.
  // 계산은 transform-origin 0 0 기준: 화면 위치 = 원래 왼쪽 위 + 이동량 + 배율 × 사진 안의 위치.
  var zoom = { on: false, scale: 1, x: 0, y: 0, base: null, img: null };
  var drag = null;
  var suppressClick = false;

  function zoomableMedia() {
    var media = stage.firstChild;
    return media && media.tagName === "IMG" ? media : null;
  }

  function clampAxis(offset, start, size, view) {
    if (size <= view) return (view - size) / 2 - start;
    return Math.min(-start, Math.max(view - start - size, offset));
  }

  function applyZoom(animate) {
    var img = zoom.img;
    if (!img) return;
    img.classList.toggle("is-dragging", !animate);
    img.style.transform = zoom.on ? "translate(" + zoom.x + "px, " + zoom.y + "px) scale(" + zoom.scale + ")" : "";
  }

  function zoomIn(img, clientX, clientY) {
    img.style.transform = "";
    var rect = img.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    // 원본 해상도만큼 키우되 2~3배 사이로 둔다.
    zoom.scale = Math.min(Math.max(img.naturalWidth ? img.naturalWidth / rect.width : 0, 2), 3);
    zoom.base = rect;
    zoom.x = (clientX - rect.left) * (1 - zoom.scale);
    zoom.y = (clientY - rect.top) * (1 - zoom.scale);
    zoom.x = clampAxis(zoom.x, rect.left, rect.width * zoom.scale, box.clientWidth);
    zoom.y = clampAxis(zoom.y, rect.top, rect.height * zoom.scale, box.clientHeight);
    zoom.on = true;
    zoom.img = img;
    img.classList.add("is-zoomed");
    box.classList.add("is-zoomed");
    applyZoom(true);
  }

  function zoomOut() {
    if (!zoom.img) return;
    zoom.on = false;
    zoom.img.classList.remove("is-zoomed");
    box.classList.remove("is-zoomed");
    applyZoom(true);
  }

  function resetZoom() {
    if (zoom.img) {
      zoom.img.style.transform = "";
      zoom.img.classList.remove("is-zoomed", "is-dragging");
    }
    zoom.on = false;
    zoom.img = null;
    drag = null;
    box.classList.remove("is-zoomed");
  }

  stage.addEventListener("pointerdown", function (event) {
    var img = zoomableMedia();
    if (!img || event.target !== img || event.button !== 0) return;
    drag = { id: event.pointerId, x: event.clientX, y: event.clientY, startX: zoom.x, startY: zoom.y, moved: false };
    if (zoom.on) {
      event.preventDefault();
      img.setPointerCapture(event.pointerId);
    }
  });
  stage.addEventListener("pointermove", function (event) {
    if (!drag || event.pointerId !== drag.id) return;
    var dx = event.clientX - drag.x;
    var dy = event.clientY - drag.y;
    if (!drag.moved && Math.abs(dx) + Math.abs(dy) > 6) drag.moved = true;
    if (!zoom.on || !drag.moved) return;
    zoom.x = clampAxis(drag.startX + dx, zoom.base.left, zoom.base.width * zoom.scale, box.clientWidth);
    zoom.y = clampAxis(drag.startY + dy, zoom.base.top, zoom.base.height * zoom.scale, box.clientHeight);
    applyZoom(false);
  });
  stage.addEventListener("pointerup", function (event) {
    if (!drag || event.pointerId !== drag.id) return;
    var moved = drag.moved;
    drag = null;
    var img = zoomableMedia();
    if (img) img.classList.remove("is-dragging");
    if (moved) {
      // 끌기를 마친 손가락·마우스가 사진 밖에서 떨어져도 창이 닫히지 않게 한다.
      suppressClick = true;
      setTimeout(function () { suppressClick = false; }, 0);
      return;
    }
    if (!img) return;
    if (zoom.on) zoomOut();
    else zoomIn(img, event.clientX, event.clientY);
  });
  stage.addEventListener("pointercancel", function () {
    drag = null;
    var img = zoomableMedia();
    if (img) img.classList.remove("is-dragging");
  });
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
