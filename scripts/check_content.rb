#!/usr/bin/env ruby
# frozen_string_literal: true

# Jekyll 없이 돌아가는 글·데이터 정적 점검.
#   ruby scripts/check_content.rb
# - 오류(ERROR): 빌드 실패나 깨진 링크로 이어지는 문제 → 종료 코드 1
# - 경고(WARN):  관례 위반이나 정리 대상 → 종료 코드 0
# 표준 라이브러리만 사용한다(Ruby 2.6 이상).

require "yaml"
require "date"
require "set"

ROOT = File.expand_path("..", __dir__)
Dir.chdir(ROOT)

$errors = []
$warnings = []
def error(path, msg); $errors << "#{path}: #{msg}"; end
def warn_(path, msg); $warnings << "#{path}: #{msg}"; end

def load_yaml(path)
  YAML.safe_load(File.read(path, encoding: "UTF-8"), permitted_classes: [Date, Time], aliases: true)
rescue Psych::Exception => e
  error(path, "YAML 파싱 실패 - #{e.message}")
  nil
end

def front_matter(path)
  text = File.read(path, encoding: "UTF-8")
  return [nil, text] unless text.start_with?("---")
  parts = text.split(/^---\s*$/, 3)
  return [nil, text] if parts.size < 3
  data = YAML.safe_load(parts[1], permitted_classes: [Date, Time], aliases: true) || {}
  [data, parts[2]]
rescue Psych::Exception => e
  error(path, "frontmatter YAML 파싱 실패 - #{e.message}")
  [nil, ""]
end

def unescape(path)
  path.gsub(/%([0-9A-Fa-f]{2})/) { Regexp.last_match(1).hex.chr }.force_encoding("UTF-8")
end

# 1. 설정과 데이터 파일 ---------------------------------------------------
load_yaml("_config.yml")
Dir.glob("_data/**/*.{yml,yaml}").sort.each { |f| load_yaml(f) }

categories = (load_yaml("_data/blog_categories.yml") || []).flat_map { |g| (g["items"] || []).map { |i| i["key"] } }.to_set
series     = (load_yaml("_data/blog_series.yml") || []).map { |s| s["key"] }.to_set
topics     = (load_yaml("_data/blog_topics.yml") || []).map { |t| t["key"] }.to_set
archives   = (load_yaml("_data/blog_archives.yml") || []).to_h { |a| [a["key"], (a["sections"] || []).to_set] }

# 2. 글 -------------------------------------------------------------------
permalinks = Hash.new { |h, k| h[k] = [] }
post_files = Dir.glob("_posts/**/*.{md,markdown}").sort
drafts = post_files.select { |f| File.basename(f).start_with?("_") }
published_count = 0

(post_files - drafts).each do |path|
  base = File.basename(path)
  unless base =~ /\A(\d{4}-\d{2}-\d{2})-.+\.(md|markdown)\z/
    warn_(path, "파일명이 YYYY-MM-DD-slug.md 형식이 아니어서 Jekyll이 무시한다 (초안이면 앞에 _를 붙인다)")
    next
  end
  file_date = Regexp.last_match(1)
  fm, body = front_matter(path)
  next if fm.nil?

  published_count += 1 unless fm["published"] == false

  %w[title date permalink categories excerpt].each do |key|
    warn_(path, "frontmatter에 #{key}가 없다") if fm[key].nil? || fm[key].to_s.strip.empty?
  end

  cats = Array(fm["categories"])
  if cats.size != 1
    error(path, "categories는 정확히 1개여야 한다 (현재: #{cats.inspect})")
  elsif !categories.include?(cats.first)
    error(path, "알 수 없는 카테고리 '#{cats.first}' (허용: #{categories.to_a.join(', ')})")
  end

  if fm["series"] && !series.include?(fm["series"])
    error(path, "_data/blog_series.yml에 없는 series '#{fm['series']}'")
  end

  if fm["blog_archive"]
    if !archives.key?(fm["blog_archive"])
      error(path, "_data/blog_archives.yml에 없는 blog_archive '#{fm['blog_archive']}'")
    elsif cats.size == 1 && !archives[fm["blog_archive"]].include?(cats.first)
      error(path, "_data/blog_archives.yml의 #{fm['blog_archive']} sections에 카테고리 '#{cats.first}'가 없어 모아 보기 페이지에 나오지 않는다")
    end
  end

  if fm["date"]
    fm_date = fm["date"].respond_to?(:strftime) ? fm["date"].strftime("%Y-%m-%d") : fm["date"].to_s[0, 10]
    warn_(path, "파일명 날짜(#{file_date})와 date(#{fm_date})가 다르다") if fm_date != file_date
  end

  if fm["reading_style"] && !%w[journal travel].include?(fm["reading_style"])
    warn_(path, "알 수 없는 reading_style '#{fm['reading_style']}'")
  end

  if cats.first == "papers" && (Array(fm["tags"]) & topics.to_a).empty?
    warn_(path, "논문 리뷰에 연구 주제 태그(_data/blog_topics.yml)가 없다")
  end

  permalinks[fm["permalink"].to_s.sub(%r{/?\z}, "/")] << path if fm["permalink"]

  # media_catalog + media-gallery include
  if fm["media_catalog"]
    catalog_path = "_data/#{fm['media_catalog']}.yml"
    catalog = File.exist?(catalog_path) ? (load_yaml(catalog_path) || {}) : nil
    if catalog.nil?
      error(path, "media_catalog 파일이 없다: #{catalog_path}")
    else
      body.scan(/include\s+blog\/media-gallery\.html\s+items="([^"]+)"/).flatten.each do |items|
        items.delete(" ").split(",").each do |id|
          error(path, "#{catalog_path}에 없는 미디어 id '#{id}'") unless catalog.key?(id)
        end
      end
    end
  elsif body.include?("blog/media-gallery.html")
    error(path, "media-gallery를 쓰지만 frontmatter에 media_catalog가 없다")
  end

  # 본문의 로컬 에셋 경로 (코드 블록·인라인 코드 안의 예시는 제외)
  prose = body.gsub(/^(```|~~~).*?^\1/m, "").gsub(/`[^`\n]*`/, "")
  prose.scan(%r{['"(](/assets/[^'")\s?#]+)}).flatten.uniq.each do |ref|
    local = unescape(ref.sub(%r{\A/}, ""))
    error(path, "존재하지 않는 에셋 #{ref}") unless File.exist?(local)
  end
end

# 3. 페이지 permalink (글과의 충돌 확인) -----------------------------------
page_files = Dir.glob("_pages/**/*.{md,html}") + Dir.glob("*.{md,html}") + Dir.glob("projects/*/index.html")
page_files.sort.each do |path|
  fm, = front_matter(path)
  next unless fm && fm["permalink"]
  link = fm["permalink"].to_s
  link = "/#{link}" unless link.start_with?("/")
  permalinks[link.sub(%r{/?\z}, "/")] << path
end

permalinks.each do |link, paths|
  error(paths.join(", "), "permalink #{link} 중복") if paths.size > 1
end

# 4. 미디어 카탈로그의 파일 존재 여부 ------------------------------------
Dir.glob("_data/*_media.yml").sort.each do |catalog_path|
  (load_yaml(catalog_path) || {}).each do |id, media|
    next unless media.is_a?(Hash)
    %w[src poster].each do |key|
      next unless media[key]
      local = unescape(media[key].sub(%r{\A/}, ""))
      error(catalog_path, "#{id}.#{key} 파일이 없다: #{media[key]}") unless File.exist?(local)
    end
    warn_(catalog_path, "#{id}에 alt가 없다") if media["alt"].to_s.strip.empty?
  end
end

# 5. 모바일용 작은 사진 목록 (_data/media_thumbs.yml, scripts/make_thumbs.py) --------
thumbs = File.exist?("_data/media_thumbs.yml") ? (load_yaml("_data/media_thumbs.yml") || {}) : {}
thumbs.each do |src, thumb|
  next unless thumb.is_a?(Hash) && thumb["src"]
  local = unescape(thumb["src"].sub(%r{\A/}, ""))
  error("_data/media_thumbs.yml", "작은 사진 파일이 없다: #{thumb['src']} (make thumbs)") unless File.exist?(local)
end
Dir.glob("_data/*_media.yml").sort.each do |catalog_path|
  (load_yaml(catalog_path) || {}).each do |id, media|
    next unless media.is_a?(Hash) && media["type"] != "video" && media["src"]
    local = unescape(media["src"].sub(%r{\A/}, ""))
    w = media["width"].to_f
    h = media["height"].to_f
    # make_thumbs.py와 같은 기준: 폭 800·높이 1067 안에 넣을 때 0.8배 이하로 줄어드는 사진만 작은 사진을 만든다
    next if thumbs.key?(media["src"]) || !File.exist?(local) || w <= 0 || h <= 0 || [800 / w, 1067 / h].min > 0.8
    warn_(catalog_path, "#{id}의 모바일용 작은 사진이 없다 (make thumbs)")
  end
end

# 결과 ---------------------------------------------------------------------
$warnings.each { |w| puts "[WARN]  #{w}" }
$errors.each   { |e| puts "[ERROR] #{e}" }
puts "요약: 글 #{published_count}편(초안 #{drafts.size}편 제외), 오류 #{$errors.size}건, 경고 #{$warnings.size}건"
exit($errors.empty? ? 0 : 1)
