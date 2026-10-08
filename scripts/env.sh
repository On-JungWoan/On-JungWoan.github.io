# shellcheck shell=sh
# Ruby 3.3 실행 환경을 현재 셸에 잡는다. setup.sh와 Makefile이 source 한다.
# 우선순위: rbenv(.ruby-version) → Homebrew ruby@3.3 → PATH에 있는 ruby
if command -v rbenv >/dev/null 2>&1; then
  PATH="$(rbenv root)/shims:$PATH"
  export PATH
else
  for _brew in brew "$HOME/.homebrew/bin/brew" /opt/homebrew/bin/brew /usr/local/bin/brew; do
    if command -v "$_brew" >/dev/null 2>&1; then
      _ruby_prefix="$("$_brew" --prefix ruby@3.3 2>/dev/null || true)"
      if [ -n "$_ruby_prefix" ] && [ -x "$_ruby_prefix/bin/ruby" ]; then
        PATH="$_ruby_prefix/bin:$PATH"
        export PATH
      fi
      break
    fi
  done
  unset _brew _ruby_prefix
fi
