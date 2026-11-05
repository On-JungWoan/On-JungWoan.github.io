---
name: new-blog-post
description: 이 저장소의 Jekyll 블로그에 새 글을 쓰거나 초안을 게시 가능한 글로 옮길 때 사용한다. 글 종류(논문 리뷰, Oxford 일기 같은 사진 중심 연재, 프로젝트 기록, 일반 글) 판단, 카테고리·시리즈·태그 분류, frontmatter, 파일 경로, 이미지·영상 처리, 게시 전 점검까지 다룬다. 기존 글의 문구 수정이나 레이아웃 변경은 maintain-development-blog를 사용한다.
---

# 새 블로그 글 작성

## 1. 분류를 정한다

1. `_docs/blog-taxonomy.md`를 읽고 `categories`에 넣을 key를 정확히 하나 고른다. 허용 key는 `_data/blog_categories.yml`에 있다.
2. 연재물이면 `_data/blog_series.yml`의 key를 `series`에 넣는다. 논문 리뷰면 `_data/blog_topics.yml`의 주제 key를 `tags`에 하나 이상 넣는다.
3. 새 시리즈·주제가 필요하면 key와 표시 이름을 사용자에게 먼저 확인한 뒤, 데이터 파일 항목과 `_pages/series/` 또는 `_pages/topics/`의 목록 페이지를 함께 추가한다.
4. 같은 종류의 가장 최근 글을 하나 열어 frontmatter와 본문 형식의 기준으로 삼는다.

| 종류 | 기준 글 | 위치 | permalink |
| --- | --- | --- | --- |
| 논문 리뷰 | `_posts/Computer Vision/` 최신 글 | `_posts/Computer Vision/` | `/dl_paper/<slug>/` + `legacy_category: DL_paper` |
| Oxford 일기 | `_posts/daily/`의 `oxford-diary-NN` 최신 글 | `_posts/daily/` | `/experiences/oxford-diary-NN/` |
| 그 밖의 글 | 같은 시리즈·카테고리 최신 글 | 기준 글과 같은 폴더 | 기준 글의 패턴 |

- `_posts/` 하위 폴더 이름은 URL·분류에 영향을 주지 않는다. 분류는 frontmatter만으로 정해진다.
- 기준 글이 없거나 패턴이 맞지 않으면 `/<category>/<slug>/`를 제안하고 확인받는다. 이미 공개된 글의 permalink는 바꾸지 않는다.

## 2. 파일을 만든다

- 경로: `_posts/<폴더>/YYYY-MM-DD-slug.md`, UTF-8. slug는 영문 소문자·숫자·하이픈.
- 초안은 기존 관례대로 파일명 앞에 `_`를 붙인다(`_YYYY-MM-DD-slug.md`). Jekyll이 무시하므로 게시되지 않는다. 게시할 때 `_`를 뗀다.
- `_config.yml`이 `future: true`이므로 미래 날짜 글도 바로 게시된다.
- `date`는 파일명 날짜와 같게, 새 글의 `last_modified_at`은 `date`와 같게 둔다. 수식이 있을 때만 `use_math: true`.

논문 리뷰 frontmatter:

```yaml
---
title: "[학회 연도] 약칭 논문 리뷰"
excerpt: "논문 전체 제목 (학회, 연도)"

categories:
  - papers
tags:
  - "DL"
  - "computer_vision"
  - "<topic-key>"

published: true

toc: true
toc_sticky: true

date: YYYY-MM-DD
last_modified_at: YYYY-MM-DD
use_math: true
permalink: "/dl_paper/<slug>/"
legacy_category: DL_paper
---
```

본문은 기준 글처럼 `**[Title]**`, `**[Keyword]**`, `**[Journal]**`, `**[Authors]**`, `**[Project Page]**`, `**[arXiv]**`, `**[Summary]**` 머리말로 시작한다. 외부 링크는 `target="_blank" rel="noopener noreferrer"`를 붙인다.

Oxford 일기 frontmatter:

```yaml
---
title: "[Oxford 일기 N] 제목"
excerpt: "한 줄 요약"
categories:
  - experiences
series: oxford-diary
tags:
  - Oxford
published: true
toc: true
date: YYYY-MM-DD
last_modified_at: YYYY-MM-DD
permalink: /experiences/oxford-diary-NN/
media_catalog: oxford_diary_media
reading_style: travel
cover: /assets/images/posts/oxford-diary/img-<번호>.webp
cover_position: "50% 50%"
---
```

## 3. 내용을 다룬다

- 사용자가 준 원문의 표현·문체·맞춤법을 요청 없이 고치지 않는다. 글을 나누거나 사진을 배치하는 작업도 원문을 유지한 채 한다.
- 사용자가 주지 않은 사실(날짜, 장소, 논문 정보, 수치, 링크)을 만들지 않는다. 논문 정보는 사용자가 준 자료나 논문 원문에서만 가져온다.
- `excerpt`는 목록에 그대로 노출되므로 한 줄로 쓴다.

## 4. 이미지와 영상

일반 글:

- `assets/images/posts/<slug>/`에 의미가 드러나는 파일명으로 저장한다(예: `method-overview.png`).
- 본문에서는 `{{ '/assets/images/posts/<slug>/파일명' | relative_url }}`로 참조하고 한국어 대체 텍스트를 쓴다.

사진 중심 연재(`reading_style: travel`, 예: Oxford 일기·ECCV 2026 일기):

- 사진은 `assets/images/posts/<series>/img-<번호>.webp`, 영상은 `img-<번호>.mp4`와 포스터 `img-<번호>-poster.webp`로 둔다. 번호는 원본 사진 번호를 그대로 쓴다.
- 각 항목을 `media_catalog` 데이터 파일(예: `_data/oxford_diary_media.yml`)에 `type`, `src`, `width`, `height`, `alt`(영상은 `poster` 추가)로 등록한다.
- `cover`에는 글을 대표할 사진 경로를, `cover_position`에는 표지에서 보일 위치를 쓴다. 표지는 글 위쪽과 글 끝 시리즈 카드에 쓰인다.
- 사진·영상과 카탈로그를 다 넣었으면 `make thumbs`(= `python3 scripts/make_thumbs.py`, Pillow·PyYAML 필요)로 모바일용 작은 사진(`sm/<이름>.webp`, 폭 800px 안팎)과 `_data/media_thumbs.yml`을 갱신한다. 본문·표지·시리즈 카드는 작은 사진을 쓰고, 크게 보기만 원본을 쓴다. 빠뜨려도 원본으로 보이지만 모바일에서 느려진다.
- 하루 일정 요약이 필요하면 `{% include blog/travel-day.html day="1" date="9월 7일 (월)" route="출발지|경유지|도착지" %}`를 쓴다.
- 본문은 기존 글처럼 `<div class="diary-entry" markdown="1">`(세로 사진 중심이면 `diary-entry diary-entry--portrait`) 안에 `<div class="diary-entry__text" markdown="1">` 문단과 `{% include blog/media-gallery.html items="2723,2726" %}`를 두거나, ECCV 2026 일기처럼 `{% include blog/media-gallery.html ... %}` 바로 다음에 문단을 둔다. 두 방식 모두 사진 위·글 아래의 카드 하나로 보인다.

공통:

- 휴대폰 원본(수 MB)을 그대로 커밋하지 않는다. 긴 변 1600px 안팎으로 줄이고 EXIF(위치 정보 포함)를 제거한다. 예시:

  ```python
  from PIL import Image, ImageOps
  im = ImageOps.exif_transpose(Image.open(src))  # 회전 정보 반영
  im.thumbnail((1600, 1600))
  im.save(dst, "WEBP", quality=82)               # exif 인자를 주지 않으면 메타데이터가 빠진다
  ```

- 영상은 720p 안팎 H.264 mp4로 줄이고(`ffmpeg -i in.mov -vf scale=-2:720 -c:v libx264 -crf 26 -an out.mp4` 등), 포스터 이미지를 함께 만든다.

## 5. 점검한다

1. `make check`: 카테고리·시리즈 key, permalink 중복, 미디어 id, 에셋 경로를 확인한다. 오류가 0건이어야 한다.
2. Jekyll을 쓸 수 있으면 `make build`(또는 `make serve`로 글 URL 확인).
3. `git status --short`로 의도한 파일(글, 에셋, 데이터)만 바뀌었는지 확인한다.

빌드를 실행하지 못했으면 그 사실을 결과에 적는다.
