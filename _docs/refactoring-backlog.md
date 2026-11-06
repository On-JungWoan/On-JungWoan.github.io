# 리팩터링 백로그

2026-10-08 첫 진단. 근거는 저장소 정적 검색 결과이며, 삭제·변경 전에는 `refactor-development-blog` skill의 절차(참조 재검색, 빌드, 화면 확인)를 따른다.
상태: `대기` → `진행` → `완료(커밋)` / `보류(사유)`.

## 기준선

- GitHub Pages 빌드: `5652d9f`(2026-09-29) 성공. 배포는 classic 브랜치 빌드이며 `Gemfile`은 운영 빌드에 쓰이지 않는다.
- `make check`: 오류 0, 경고 4 (B5 참고).
- 규모: 추적 파일 797개, `.git` 625MB, `assets/images` 425MB, `projects/multi-thumbs` 171MB.

## A. 버그·깨진 동작 (우선)

| ID | 문제 | 근거 | 제안 | 상태 |
| --- | --- | --- | --- | --- |
| A1 | 사이트맵에 글만 있고 페이지가 빠짐, `lastmod`가 항상 작성일 | 루트 `sitemap.xml`이 있으면 `jekyll-sitemap`이 생성을 건너뛴다. 커스텀 파일은 `site.posts`만 순회하고, 글에 없는 `post.lastmod`를 읽는다(글은 `last_modified_at` 사용) | 루트 `sitemap.xml`을 지우고 플러그인 사용(`last_modified_at` 자동 반영). 숨길 페이지는 `sitemap: false` | 완료(미커밋): 커스텀 파일 삭제, 데모·유틸·옛 카테고리 41개 페이지 frontmatter와 `_config.yml` `defaults` 8개 경로에 `sitemap: false`. 같은 작업에서 쓰이지 않던 `paginate` 설정을 꺼 `/page2/`~`/page16/`(포트폴리오 복제 15쪽) 생성을 멈춤 |
| A2 | 메인 페이지에 `<head>`가 두 번 들어감 | `index.html`(1,617줄)이 `layout: default`(Minimal Mistakes head)를 쓰면서 본문에 Academic 테마 `<head>`를 또 넣는다. jQuery도 `main.min.js`(3.6.0)와 CDN(3.4.1) 두 벌 | 포트폴리오 전용 레이아웃을 만들어 head를 하나로 합치고 섹션을 `_includes/portfolio/`로 분리 | 진행(미커밋, 2026-10-08): 본문 `<head>`의 중복 메타(title·description·og·canonical·ld+json)를 지우고 front matter(`seo_title`·`site_name`·`locale`·`description`·`header.og_image`)로 옮김. `seo.html`·`default.html`·`footer.html`이 이 값을 우선 사용. 포트폴리오 전용 CSS·lazysizes 링크와 jQuery 두 벌은 아직 본문에 남아 있음 |
| A3 | 테마 데모·옛 페이지가 공개 URL로 게시됨 | `_pages/`의 `lorem-ipsum`, `page-a`, `page-b`, `splash-page`, `sample-page`, `recipes-archive`, `portfolio-archive`, `markup`, `edge-case`, `archive-layout-with-content`, `terms` 등. `old/version_1/index.html`도 frontmatter가 있어 `/old/version_1/`로 렌더링됨. `_pages/TIL.md`는 frontmatter가 주석 처리돼 `/_pages/TIL/`로 게시됨(GitHub Pages 기본 플러그인 `jekyll-optional-front-matter`) | 실제 링크 여부 확인 후 삭제(또는 `published: false`). `old/`는 git 기록으로 대체 | 완료(미커밋, 2026-11-06, AdSense 심사 대비): 데모 페이지 21개(`lorem-ipsum`, `page-a/b`, `sample-page`, `splash-page`, `recipes-archive`, `portfolio-archive`, `markup*`, `edge-case*`, `*-grid`, `collection-archive*`, `page-archive*`, `post-archive-feature-rows`, `archive-layout-with-content`, `sitemap`)와 `_pages/TIL.md`에 `published: false`. `old/`는 `_config.yml` `exclude`로 뺌(파일은 남김). `terms.md`(테마 제작자의 방침)는 `/privacy-policy/`로 넘김. 링크는 주석 처리된 내비게이션과 2022년 블로그 글 속 예시 코드에만 있었다 |
| A4 | 저장소 도구 파일이 정적 파일로 공개됨 | `auto_indexing.py`, `requirements.txt`, `banner.js`, `staticman.yml`, `privacy-policy.md`(WordPress 기본 문구, frontmatter 없음)가 `exclude`에 없다 | `_config.yml` `exclude`에 추가하거나 파일 정리 | 진행(2026-11-06): `privacy-policy.md`를 이 사이트 기준 개인정보처리방침(Analytics·AdSense 쿠키, utterances 댓글, 외부 리소스, 거부 방법, 한·영)으로 새로 쓰고 푸터에 링크. 나머지 도구 파일은 대기 |
| A5 | 루트 `feed.xml`이 `jekyll-feed`를 막음 | 플러그인은 같은 이름 파일이 있으면 생성하지 않는다. 커스텀 파일은 RSS 2.0인데 head는 Atom(`application/atom+xml`)으로 안내 | 루트 `feed.xml`을 지우고 플러그인 Atom 피드 사용 | 대기 |
| A6 | 개인 문서가 공개 URL로 게시됨 | `projects/japan_trip/docs/`의 Visit Japan QR 2장(본인·동행인), 수족관 e-ticket, 렌터카 예약 이미지. 여행 페이지 지갑 섹션에서 링크됨. 사이트맵에서는 제외했다(A1) | 여행이 끝났으면 파일과 링크 제거. 이미 git 기록에 남아 있으므로 완전 삭제는 기록 정리가 필요 | 대기 |
| A7 | Multi-THuMBS 3D 뷰어가 다른 Analytics로 방문 정보를 보냄 | `projects/multi-thumbs/viewer/viser-client/index.html`에 viser 배포판의 Google tag `G-662WDGHPZZ`가 그대로 들어 있다. 뷰어 iframe이 열릴 때마다 viser 개발자 쪽 Analytics로 전송된다(블로그 속성은 `G-KFB51P1TDJ`) | 해당 `<script>` 두 개 삭제. 외부 빌드 결과물이라 뷰어를 다시 받을 때마다 확인 | 완료(미커밋, 2026-11-06): 사용자 요청으로 `index.html`의 tag 두 개를 지우고 이유를 주석으로 남김. 해시 번들(`assets/`)에는 gtag 호출이 없음 |

## B. 죽은 코드·중복

| ID | 문제 | 근거 | 제안 | 상태 |
| --- | --- | --- | --- | --- |
| B1 | 원격 테마를 쓰면서 테마 파일 전체를 복사해 둠 | `remote_theme: mmistakes/minimal-mistakes`인데 `_includes` 85개, `_layouts` 16개, `_sass/minimal-mistakes` 88개가 로컬에 있어 테마를 덮어쓴다. 무엇을 고쳤는지 알 수 없고 테마 업데이트가 반영되지 않음 | 테마 4.24.0 태그와 diff해서 동일한 파일은 삭제, 수정한 파일만 남기고 목록화. 원격 테마 버전을 `@4.24.0`처럼 고정 | 대기 |
| B2 | 참조되지 않는 include | `_includes/portpolio/` 9개(education, publications, projects 등; 포트폴리오가 `index.html`로 옮겨진 뒤 미사용), `browser-upgrade.html`, `group-by-array`, `paginator.html`(A1에서 페이지네이션을 끈 뒤 미사용) | 동적 include 여부 재확인 후 삭제 | 대기 |
| B3 | 옛 홈 체인 | `old/` → `_layouts/newhome.html` → `_includes/portpolio/head.html` → `assets/css/portpolio.css`, `terminal.css`. 현재 메인과 무관 | A3과 함께 체인 전체 삭제 | 대기 |
| B4 | 사용처 없는 대형 CSS·설정 | `assets/css/bootstrap.min.css`(134KB) 참조 없음. `staticman.yml`·`_config.yml`의 staticman/disqus/algolia 등 빈 설정(댓글은 utterances). `Rakefile`은 존재하지 않는 `test/`를 쓰는 테마 개발용. `package.json` 이름이 `minimal-mistakes` | 삭제 또는 실제 사용하는 값만 남기기 | 대기 |
| B5 | 글 파일 관례 위반 | `a2j.md`(날짜 없음, 게시 안 됨), `posegpt copy.md`, 파일명·`date` 불일치 3건(`ddetr_to_tflite`, `pressit(1)`, `bison`) | 사용자 확인 후 정리. 공개 URL은 permalink로 고정돼 있어 파일명 변경은 안전 | 대기 |
| B6 | 옛 카테고리 페이지 17개 | `_pages/categories/`에 새 key 8개와 옛 이름(DL_paper, Blog, cctv 등)이 공존. 옛 URL 유지 목적. `dalle.md`는 이전되지 않은 옛 형식이라 빈 목록을 보여줌. 모두 사이트맵에서는 제외(A1) | 옛 URL 유입이 있으면 유지, 없으면 새 카테고리로 redirect(`jekyll-redirect-from`은 GitHub Pages 허용 플러그인) | 완료(`b2736b2`, 2026-11-06): Search Console 색인에 7개가 남아 있고 Analytics에도 방문이 있어 삭제 대신 넘기기로 함. 플러그인 없이 `_layouts/redirect.html`(noindex·canonical·meta refresh)을 만들고 17개 파일과 `life.html`을 `layout: redirect` + `redirect_to`로 바꿈. 옮길 곳은 각 카테고리 글이 지금 속한 카테고리·시리즈. `blog-collection.html`의 `legacy_category` 분기와 `.blog-collection-note` CSS는 쓰는 곳이 없어져 지움. 글의 `legacy_category` 값은 기록으로 남김 |
| B7 | 동작하지 않는 워크플로 | `.github/workflows/main.yml`(Auto Indexing)은 PR에만 실행되고 URL이 하드코딩돼 있으며 비밀값을 env로 넘기지 않는다 | 삭제하거나, 필요하면 push 시 변경된 글 URL을 보내도록 재작성 | 대기 |

## C. 성능·용량

| ID | 문제 | 근거 | 제안 | 상태 |
| --- | --- | --- | --- | --- |
| C1 | 원본 사진·영상이 그대로 커밋됨 | `cam_siem_2`·`cam_hanoi` 등 JPG 장당 3–5MB, MP4 최대 26MB. GitHub Pages 게시 용량 한도 1GB, `.git` 625MB | Oxford 일기처럼 webp(긴 변 1600px)·720p mp4로 변환. 기록 정리(history rewrite)는 별도 결정 | 대기 |
| C2 | 외부 리소스 중복 | `main.scss`에서 Google Fonts 3개와 NanumSquare를 `@import url()`로 불러 렌더링을 막는다. Font Awesome 5.12(메인)와 5.15.4(프로젝트) 혼재 | 실제 쓰는 글꼴만 `<link rel=preconnect>`와 함께 head에서 로드 | 대기 |

## D. 개발 환경

| ID | 문제 | 상태 |
| --- | --- | --- |
| D1 | 로컬 개발 환경 부재 → `.ruby-version`(3.3.4), `scripts/setup.sh`, `Makefile`, `.gitignore` 정비, `Gemfile`의 `wdm` Windows 한정 | 완료(미커밋) |
| D2 | 정적 점검 도구 → `scripts/check_content.rb` (`make check`) | 완료(미커밋) |
| D3 | `Gemfile.lock` 플랫폼이 Windows/x86_64 Linux뿐 → Mac에서 첫 `make setup` 때 `arm64-darwin`이 추가된다. 그 변경은 커밋한다 | 대기 |
| D4 | 로컬에만 `liquid-c`가 있어 운영 빌드와 Liquid 동작이 미세하게 다를 수 있다 | 보류(문제 생기면 제거) |
| D6 | `_config.yml`의 `timezone`이 비어 있어 빌드한 기계의 시간대가 날짜·`lastmod`에 쓰인다(Mac은 런던, GitHub은 UTC). 날짜만 쓴 글은 표시가 바뀌지 않아 영향은 작다 | 보류 |
| D5 | push 전 빌드 검사 없음 → GitHub Actions로 `jekyll build` + `check_content.rb` 검사 추가 검토 | 대기 |
