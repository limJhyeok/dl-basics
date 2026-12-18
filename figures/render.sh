#!/usr/bin/env bash
# figures/svg/*.svg -> images/<name>.png (2배 해상도). 인자로 파일을 주면 그것만 변환.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="$here/../images"
chrome="${CHROME:-google-chrome}"
files=("$@")
[ ${#files[@]} -eq 0 ] && files=("$here"/svg/*.svg)
for svg in "${files[@]}"; do
  svg="$(realpath "$svg")"
  name="$(basename "$svg" .svg)"
  read -r w h < <(sed -nE 's/^<svg[^>]* width="([0-9]+)" height="([0-9]+)".*/\1 \2/p' "$svg" | head -1)
  "$chrome" --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=2 \
    --window-size="$w,$h" --screenshot="$out/$name.png" "file://$svg" >/dev/null 2>&1
  echo "$name.png (${w}x${h} @2x)"
done
