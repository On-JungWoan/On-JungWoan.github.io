/*
 * Google Analytics(gtag.js) 로더. 블로그 테마(_includes/analytics-providers/google-gtag.html)와
 * Jekyll을 거치지 않는 프로젝트 페이지(projects/<slug>/index.html)가 같이 쓴다.
 *
 *   <script async src="/assets/js/analytics.js" data-ga-id="G-XXXXXXXXXX"></script>
 *
 * 본인 방문 제외: 사이트 아무 주소에 ?notrack=1 을 붙여 한 번 열면, 그 브라우저에서는
 * 이후 방문을 Analytics로 보내지 않는다(localStorage에 기억). ?notrack=0 으로 되돌린다.
 * 브라우저·기기마다 따로 저장되므로 쓰는 브라우저마다 한 번씩 열어야 한다.
 */
(function () {
  var script = document.currentScript;
  var id = script && script.getAttribute('data-ga-id');
  if (!id) return;

  var OPT_OUT_KEY = 'ga-optout';
  try {
    var flag = new URLSearchParams(window.location.search).get('notrack');
    if (flag === '1') window.localStorage.setItem(OPT_OUT_KEY, '1');
    if (flag === '0') window.localStorage.removeItem(OPT_OUT_KEY);
    if (window.localStorage.getItem(OPT_OUT_KEY) === '1') {
      window['ga-disable-' + id] = true;
      if (flag === '1') console.info('[analytics] 이 브라우저의 방문은 이제 집계하지 않습니다. 되돌리려면 ?notrack=0');
      return;
    }
    if (flag === '0') console.info('[analytics] 이 브라우저의 방문을 다시 집계합니다.');
  } catch (error) {
    // localStorage를 쓸 수 없는 환경(일부 사생활 보호 모드 등)에서는 평소처럼 집계한다.
  }

  window.dataLayer = window.dataLayer || [];
  window.gtag = function () { window.dataLayer.push(arguments); };
  window.gtag('js', new Date());
  window.gtag('config', id);

  var tag = document.createElement('script');
  tag.async = true;
  tag.src = 'https://www.googletagmanager.com/gtag/js?id=' + encodeURIComponent(id);
  document.head.appendChild(tag);
})();
