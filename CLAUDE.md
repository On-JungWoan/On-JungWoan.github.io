# CLAUDE.md

@AGENTS.md

위 `AGENTS.md`가 Codex·Claude 공용 지침의 원본이다. 이 파일에는 Claude 전용 보충 사항만 둔다. 공용 규칙을 바꿀 때는 `AGENTS.md`를 고친다.

## 명령

| 목적 | 명령 |
| --- | --- |
| 최초 환경 설정 (Ruby 3.3 + gem → `vendor/bundle`) | `make setup` |
| 로컬 미리보기 http://127.0.0.1:4000 | `make serve` |
| GitHub Pages와 같은 production 빌드 | `make build` |
| 글 frontmatter·데이터·에셋 경로 정적 점검 + `git diff --check` | `make check` |
| JS 번들 재생성 (`assets/js/_main.js` 등을 바꾼 경우만) | `npm run build:js` |
| 여행 지갑 원본 `_wallet/` 암호화 → `projects/egypt_trip/wallet/vault.bin` | `make wallet` |

- `make check`는 Jekyll 없이 Ruby 표준 라이브러리만으로 돈다. Jekyll을 설치할 수 없는 환경(rubygems.org가 막힌 샌드박스 등)에서는 최소한 이것을 실행하고, 빌드를 못 돌렸다는 사실을 결과에 적는다.
- 현재 기준선: `make check` 오류 0건, 경고 4건(파일명·date 불일치 3건, 날짜 없는 파일명 1건).

## 배포

- `main` 브랜치에 push하면 GitHub Pages가 브랜치 배포(classic, "pages build and deployment")로 바로 빌드·게시한다. 별도 CI 검사는 없다.
- 배포 결과 확인: `curl -s "https://api.github.com/repos/On-JungWoan/On-JungWoan.github.io/actions/runs?per_page=3"`에서 `pages build and deployment`의 `conclusion`을 본다.
- 커밋·푸시는 사용자가 요청할 때만 한다. 커밋 메시지는 기존 기록처럼 한국어 한 줄 요약으로 쓴다.

## Skill

공용 skill 원본은 `.agents/skills/<name>/SKILL.md`이고, `.claude/skills/<name>/SKILL.md`는 원본을 읽게 하는 진입점이다. `AGENTS.md`의 `$name` 표기는 Codex 호출 문법이며 Claude에서는 같은 이름의 skill을 쓴다.

| Skill | 언제 |
| --- | --- |
| `new-blog-post` | 새 글 작성, 초안 게시 |
| `maintain-development-blog` | 글·포트폴리오·프로젝트 페이지의 일상 수정 |
| `refactor-development-blog` | 구조 진단, 중복·미사용 정리, 리팩터링 |

skill을 추가할 때: 원본을 `.agents/skills/<name>/SKILL.md`에 쓰고, 같은 frontmatter로 `.claude/skills/<name>/SKILL.md` 진입점을 만든 뒤, `AGENTS.md` 목록과 위 표를 갱신한다.

## 문서

- `_docs/blog-taxonomy.md`: 카테고리·시리즈·태그 규칙. 글을 분류할 때 먼저 읽는다.
- `_docs/wallet.md`: 이집트 여행 페이지 잠금과 그 아래 지갑(`/projects/egypt_trip/wallet/`, 탑승권·QR) 구조, 항목 추가 방법. `_wallet/` 원본과 비밀번호는 커밋하지 않는다.
- `_docs/refactoring-backlog.md`: 구조 진단 결과와 리팩터링 우선순위. 항목을 처리하면 상태를 갱신한다.
