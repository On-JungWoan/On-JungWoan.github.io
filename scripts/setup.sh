#!/usr/bin/env bash
# 로컬 Jekyll 개발 환경 설정 (macOS / Linux). 사용법: make setup
# GitHub Pages와 같은 Ruby 3.3 계열을 준비하고 gem을 vendor/bundle에 설치한다.
# 버전 기준: https://pages.github.com/versions/ (ruby 3.3.4, github-pages 232, jekyll 3.10.0)
set -euo pipefail
cd "$(dirname "$0")/.."

info() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[!]\033[0m %s\n' "$*"; }
fail() { printf '\033[1;31m[x]\033[0m %s\n' "$*" >&2; exit 1; }

# Ruby 3.0~3.3만 허용한다. 3.4 이상은 Jekyll 3.10/github-pages 232와 호환 문제가 있다.
ruby_ok() {
  command -v ruby >/dev/null 2>&1 &&
    ruby -e 'v = RUBY_VERSION.split(".").map(&:to_i); exit((v[0] == 3 && v[1] <= 3) ? 0 : 1)' 2>/dev/null
}

find_brew() {
  local b
  for b in brew "$HOME/.homebrew/bin/brew" /opt/homebrew/bin/brew /usr/local/bin/brew; do
    if command -v "$b" >/dev/null 2>&1; then command -v "$b"; return 0; fi
  done
  return 1
}

if [ "$(uname -s)" = "Darwin" ] && ! xcode-select -p >/dev/null 2>&1; then
  warn "네이티브 gem 빌드에 Xcode Command Line Tools가 필요합니다. 설치 창이 뜨면 설치를 마친 뒤 다시 실행하세요."
  xcode-select --install || true
  exit 1
fi

# shellcheck source=scripts/env.sh
. scripts/env.sh

if ruby_ok; then
  info "Ruby $(ruby -e 'print RUBY_VERSION') 사용"
elif command -v rbenv >/dev/null 2>&1; then
  info "rbenv로 Ruby $(cat .ruby-version) 설치 (처음이면 몇 분 걸립니다)"
  rbenv install --skip-existing "$(cat .ruby-version)"
  ruby_ok || fail "rbenv Ruby를 활성화하지 못했습니다. 'rbenv version'을 확인하세요."
elif BREW="$(find_brew)"; then
  info "Homebrew로 ruby@3.3 설치"
  "$BREW" list ruby@3.3 >/dev/null 2>&1 || "$BREW" install ruby@3.3
  . scripts/env.sh
  ruby_ok || fail "ruby@3.3을 찾지 못했습니다. '$BREW --prefix ruby@3.3'을 확인하세요."
else
  fail "Ruby 3.0~3.3도, rbenv·Homebrew도 찾지 못했습니다. https://brew.sh 에서 Homebrew를 설치한 뒤 다시 실행하세요."
fi

command -v bundle >/dev/null 2>&1 || gem install bundler --no-document

info "gem 설치 (vendor/bundle)"
bundle config set --local path vendor/bundle
if ! bundle install; then
  warn "bundle install 실패. 흔한 원인:"
  warn " - eventmachine/ffi 빌드 오류: Xcode CLT 재설치(xcode-select --install) 후 재시도"
  warn " - 네트워크/프록시 문제: rubygems.org 접근 가능 여부 확인"
  exit 1
fi

info "완료. 'make serve'로 http://127.0.0.1:4000 미리보기를 띄우세요."
case ":$PATH:" in
  *"/ruby@3.3/"*)
    warn "터미널에서 직접 bundle/ruby를 쓰려면 ~/.zshrc에 다음을 추가하세요 (make 명령은 자동으로 잡습니다):"
    echo "  export PATH=\"$(dirname "$(command -v ruby)"):\$PATH\""
    ;;
esac
