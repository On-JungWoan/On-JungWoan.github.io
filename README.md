# On-JungWoan.github.io

개인 연구 포트폴리오(`/`)와 개발 블로그(`/blog/`)입니다. Jekyll + Minimal Mistakes(remote theme)로 만들고 GitHub Pages(`main` 브랜치)로 배포합니다.

## 로컬 개발

```bash
make setup   # 최초 1회: Ruby 3.3 + gem 설치 (vendor/bundle)
make serve   # http://127.0.0.1:4000 미리보기
make build   # GitHub Pages와 같은 production 빌드
make check   # 글 frontmatter·데이터·에셋 경로 점검 (Jekyll 없이 동작)
```

## 문서

- `AGENTS.md` / `CLAUDE.md` — 저장소 작업 지침 (AI 에이전트 공용 / Claude 보충)
- `_docs/blog-taxonomy.md` — 글 분류(카테고리·시리즈·태그) 규칙
- `_docs/refactoring-backlog.md` — 구조 진단과 리팩터링 우선순위
