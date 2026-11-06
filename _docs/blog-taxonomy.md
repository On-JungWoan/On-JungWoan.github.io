# 블로그 글 분류

카테고리는 `_data/blog_categories.yml`의 8개 key 중 하나만 사용한다.
상위 4개 영역은 메뉴용 그룹이며 post의 `categories`에 추가하지 않는다.

| key | 분류 기준 |
| --- | --- |
| papers | 논문의 아이디어·방법·결과를 설명하는 리뷰 |
| ai-study | AI 개념, 강의 정리, 모델 구현과 실험 |
| model-optimization | 모델 변환, 추론 성능 개선, 배포를 위한 최적화 |
| web-development | 웹 서비스와 Jekyll 블로그 개발 |
| programming-tools | Python 문법과 Git·Docker 등 개발 도구 |
| data-sql | 데이터 처리·분석, SQL |
| projects | 특정 프로젝트의 설계·진행·문제 해결·결과 |
| experiences | 인턴 지원, 학회, Oxford 생활, 여행, 음악·동아리 활동 등 다양한 경험 |

일반적인 TensorRT 사용법은 `model-optimization`, 특정 프로젝트에 적용한 과정은
`projects`에 넣고 `TensorRT` 태그를 단다. 작성 시기나 인턴 여부보다 글의 중심 내용을 기준으로 분류한다.

## 시리즈와 태그

- 프로젝트 연재, 경험별 기록, 일상·취미 연재는 `series`에 `_data/blog_series.yml`의 key를 넣는다.
- 시리즈 데이터의 `category`는 `projects`, `experiences` 중 하나로 지정한다. 각 카테고리는 해당 시리즈만 보여준다.
- 시리즈 목록은 각 시리즈에서 표시되는 가장 최근 글의 작성일을 기준으로 최신순 정렬한다. 표시할 글이 없는 시리즈는 마지막에 둔다.
- Oxford 일기는 `categories: [experiences]`, `series: oxford-diary`로 분류하고, ECCV 2026 일기와 같은 `reading_style: travel`을 쓴다.
  (`reading_style: journal`은 이전의 사진 중심 레이아웃으로, 지금은 지정한 글이 없다.)
- 모든 블로그 글은 시리즈·카테고리 페이지와 같은 틀(왼쪽 블로그 사이드바 + 본문 카드)에 들어가고, 넓은 화면에서는 오른쪽에 스크롤을 따라오는 목차가 붙는다.
  본문 사진(링크로 감싸지 않은 이미지)과 사진 연재의 사진·영상은 `assets/js/blog-viewer.js`가 같은 화면에서 크게 열어 좌우로 넘기게 한다.
  열린 창에서 사진을 누르면 누른 곳을 중심으로 2~3배 확대되고(끌어서 이동), 한 번 더 누르면 처음 크기로 돌아온다.
  두 손가락(휴대폰 핀치, 트랙패드 핀치)으로는 1~4배 사이에서 배율을 바꾼다. 사진 밖을 누르면 창이 닫힌다.
- 여행·학회 기록처럼 사진이 중심인 연재는 `reading_style: travel`을 지정한다(예: ECCV 2026 일기, Oxford 일기). `cover`(표지 이미지 경로)와 `cover_position`을 주면
  카드 위쪽에 표지를 만들고, 사진 묶음과 바로 뒤 문단을 카드 하나로 묶으며, 글 끝에 같은 시리즈 카드 목록을 붙인다.
  본문 사진·영상 포스터·표지·시리즈 카드는 `_data/media_thumbs.yml`에 있는 작은 사진(폭 800px 안팎)을 `srcset`으로 쓰고,
  크게 보기만 원본을 쓴다. 사진을 추가하면 `make thumbs`로 다시 만든다.
  하루 일정은 `{% include blog/travel-day.html day="1" date="9월 7일 (월)" route="출발지|경유지|도착지" %}`로 쓴다.
- BISON은 `categories: [experiences]`의 일반 글로 분류하며 시리즈에 포함하지 않는다.
- 시리즈 페이지는 작성 순서로 보여주며 이전·다음 글도 같은 시리즈 안에서 연결한다.
- 논문은 `_data/blog_topics.yml`의 주제 key를 일반 `tags`에 추가한다. 여러 주제를 지정할 수 있다.
- 연구 주제 페이지는 `papers` 카테고리와 해당 태그에 모두 속하는 글을 보여준다.
- 새 시리즈나 연구 주제를 만들면 데이터와 함께 `_pages/series/` 또는 `_pages/topics/`의
  기존 페이지 형식을 따라 목록 페이지를 추가한다.

```yaml
categories:
  - projects
series: cctv
tags:
  - TensorRT
```

## 따로 모은 글 (blog_archive)

- 2022년 학부 시절 개발 기록 68편은 `blog_archive: undergrad`로 지정해 `/blog/undergrad/`에 모은다.
  같은 시기의 `ai-study`·`model-optimization` 글과 `experiences`(ICT Internship 시리즈) 글은 지정하지 않고 본문 흐름에 둔다.
- 모아 보기 페이지의 카테고리 순서는 `_data/blog_archives.yml`의 `sections`, 시리즈 순서는 `_data/blog_series.yml`의 순서를 따른다.
- 묶음 정의(이름·기간·설명·주소)는 `_data/blog_archives.yml`에 있고, 값은 그 파일의 `key` 중 하나여야 한다.
- 지정한 글은 블로그 홈의 최근 글과 사이드바 카테고리 수에서 빠지고, 카테고리 페이지에서는 아래쪽 별도 묶음으로 보인다.
- 사이드바에서는 Categories 맨 아래 `Archive` 그룹에 묶음 이름(예: 학부 개발일지)과 글 수로 보인다.
- 글 주소·카테고리·시리즈·본문은 그대로이며, 전체 글(`/year-archive/`)과 검색에는 계속 나온다.
- 새 글에는 붙이지 않는다. 숨기려면 `blog_archive`가 아니라 `hidden: true`를 쓴다.

## 기존 링크 유지

2026-09-06 재분류한 공개 글 120개는 기존 주소를 `permalink`에 고정했다.
이 값은 이후 카테고리가 바뀌어도 유지한다. `legacy_category`는 글이 원래 속했던 예전 카테고리 이름을
기록으로 남긴 값이며, 새 글에는 추가하지 않는다.

파일 이름·폴더와 본문·작성일은 재분류 과정에서 바꾸지 않았다.
공개되지 않은 초안은 이번 일괄 변경 대상에서 제외했으므로, 발행할 때 위 기준에 맞춰 분류한다.

2026-11-05에 `life`(Life & Hobbies)를 `experiences`로 합쳤다. 캄보디아 여행 9편과 음악 이론·BISON 글 3편을 옮겼고,
예전 주소 `/categories/life/`는 `_pages/categories/life.html`이 Experiences로 넘긴다.

2026-11-06에 예전 카테고리 페이지 17개(`/categories/DL_paper`, `/categories/Blog` 등)를 새 페이지로 넘기는 주소로 바꿨다.
각 파일은 `_pages/categories/<예전 이름>.md`에 `layout: redirect`와 `redirect_to`만 남아 있고,
`_layouts/redirect.html`이 noindex·canonical·meta refresh로 새 카테고리나 시리즈 페이지로 보낸다.
옮길 곳은 그 카테고리 글들이 지금 속한 곳으로 정했다(예: `cctv` → `/series/cctv/`, `DL_paper` → `/categories/papers/`).
앞으로 주소를 옮길 때도 같은 레이아웃을 쓴다.
