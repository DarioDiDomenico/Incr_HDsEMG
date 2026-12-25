#!/usr/bin/env bash
# Download the DELTA dataset (1.5 GB, 10.5281/zenodo.10801000) from Zenodo, check it and unpack it.
# An interrupted download continues where it stopped. Needs curl and unzip.
# Usage: get_data.sh <target folder>      creates <target folder>/DELTA
set -euo pipefail
target=${1:?usage: get_data.sh <target folder>}
url=https://zenodo.org/api/records/10801000/files/DELTA.zip/content
size=1504891340
md5=a4722f6067a131d7f91981d02fd428b5
zip=$target/DELTA.zip
mkdir -p "$target"
for _ in $(seq 20); do
  have=$(stat -c %s "$zip" 2>/dev/null || echo 0)
  [ "$have" -lt "$size" ] || break
  echo "$have of $size bytes"
  curl -L --fail --no-progress-meter --connect-timeout 30 --speed-limit 1000 --speed-time 60 \
      -C - -o "$zip" "$url" || sleep 5
done
echo "$md5  $zip" | md5sum -c -
unzip -n -q "$zip" -d "$target"
echo "ready: $target/DELTA ($zip can be deleted)"
