#!/usr/bin/env python3
"""사진 연재 글의 모바일용 작은 사진(썸네일)을 만든다.

- 대상: _data/*_media.yml 의 사진(src)과 영상 포스터(poster), 사진 연재 글 frontmatter의 cover.
- 결과: 원본 폴더 아래 sm/<이름>.webp (폭 800px, 세로로 긴 사진은 높이 1067px까지). 원본은 그대로 둔다.
- 목록: _data/media_thumbs.yml (원본 경로 → 작은 사진 경로·크기). media-gallery,
  시리즈 카드, 글 상단 표지가 이 목록을 보고 작은 사진을 쓴다. 목록에 없으면 원본을 쓴다.
- 새 사진을 추가했으면 `make thumbs`로 다시 실행한다. 이미 만든 파일은 건너뛴다.
필요: Python 3, Pillow, PyYAML (pip install pillow pyyaml)
"""
import glob
import os
import re
import sys

try:
    import yaml
    from PIL import Image, ImageOps
except ImportError:
    sys.exit("Pillow와 PyYAML이 필요합니다: python3 -m pip install pillow pyyaml")

BOX = (800, 1067)  # 본문 칸 폭 기준. 세로 사진(3:4)도 폭 800px이 되도록 높이는 1067px까지 허용
QUALITY = 74
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "_data", "media_thumbs.yml")


def sources():
    found = []
    for path in sorted(glob.glob(os.path.join(ROOT, "_data", "*_media.yml"))):
        for media in (yaml.safe_load(open(path, encoding="utf-8")) or {}).values():
            if not isinstance(media, dict):
                continue
            if media.get("type") != "video" and media.get("src"):
                found.append(media["src"])
            if media.get("poster"):
                found.append(media["poster"])
    for path in sorted(glob.glob(os.path.join(ROOT, "_posts", "**", "*.md"), recursive=True)):
        head = open(path, encoding="utf-8").read().split("---", 2)
        if len(head) < 3 or not re.search(r"^reading_style:\s*travel", head[1], re.M):
            continue
        m = re.search(r"^cover:\s*['\"]?([^'\"\n]+)", head[1], re.M)
        if m:
            found.append(m.group(1).strip())
    seen, out = set(), []
    for src in found:
        if src.startswith("/assets/") and src not in seen:
            seen.add(src)
            out.append(src)
    return out


def main():
    entries, made, skipped = {}, 0, 0
    for src in sources():
        local = os.path.join(ROOT, src.lstrip("/"))
        if not os.path.exists(local):
            print("원본 없음, 건너뜀:", src)
            continue
        folder, name = os.path.split(src)
        thumb = f"{folder}/sm/{os.path.splitext(name)[0]}.webp"
        thumb_local = os.path.join(ROOT, thumb.lstrip("/"))
        if os.path.exists(thumb_local) and os.path.getmtime(thumb_local) >= os.path.getmtime(local):
            with Image.open(thumb_local) as im:
                size = im.size
        else:
            with Image.open(local) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                if min(BOX[0] / im.width, BOX[1] / im.height) > 0.8:  # 원본이 이미 작으면 만들 필요 없다
                    skipped += 1
                    continue
                im.thumbnail(BOX, Image.LANCZOS)
                os.makedirs(os.path.dirname(thumb_local), exist_ok=True)
                im.save(thumb_local, "WEBP", quality=QUALITY, method=6)
                size = im.size
                made += 1
        entries[src] = {"src": thumb, "width": size[0], "height": size[1]}
    lines = [
        "# scripts/make_thumbs.py가 만든 목록이다. 직접 고치지 말고 `make thumbs`로 다시 만든다.",
        "# 원본 경로 → 모바일·본문용 작은 사진(폭 800px 안팎). 크게 보기(뷰어)는 원본을 쓴다.",
    ]
    for src, t in entries.items():
        lines.append(f'"{src}": {{ src: "{t["src"]}", width: {t["width"]}, height: {t["height"]} }}')
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"썸네일 {len(entries)}개 (새로 만듦 {made}, 원본이 작아 생략 {skipped}) → _data/media_thumbs.yml")


if __name__ == "__main__":
    main()
