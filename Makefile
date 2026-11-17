# 정완이의 개발 일기장 - 로컬 개발 명령 (make help)
SHELL := /bin/bash
RUN   := . scripts/env.sh &&
HOST  ?= 127.0.0.1
PORT  ?= 4000

.PHONY: help setup serve build check thumbs wallet clean

help:
	@echo "make setup  Ruby 3.3과 gem 설치 (최초 1회)"
	@echo "make serve  로컬 미리보기 http://$(HOST):$(PORT) (livereload)"
	@echo "make build  GitHub Pages와 같은 production 빌드 → _site/"
	@echo "make check  글 frontmatter·데이터·에셋 경로 정적 점검 + git diff --check"
	@echo "make thumbs 사진 연재의 모바일용 작은 사진과 _data/media_thumbs.yml 갱신 (Pillow·PyYAML 필요)"
	@echo "make wallet _wallet/ 원본을 암호화해 여행 지갑 vault.bin 갱신 (_docs/wallet.md)"
	@echo "make clean  _site/, .jekyll-cache/ 정리"

setup:
	@./scripts/setup.sh

serve:
	$(RUN) bundle exec jekyll serve --livereload --host $(HOST) --port $(PORT)

build:
	$(RUN) JEKYLL_ENV=production bundle exec jekyll build

check:
	@$(RUN) ruby scripts/check_content.rb
	@git diff --check

thumbs:
	python3 scripts/make_thumbs.py

wallet:
	node scripts/wallet/build.mjs $(ARGS)

clean:
	$(RUN) bundle exec jekyll clean
