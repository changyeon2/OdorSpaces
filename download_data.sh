#!/usr/bin/env bash
set -euo pipefail

BASE_URL=${ODORSPACES_DATA_URL:-https://obj.umiacs.umd.edu/odorspaces}
DEST=${ODORSPACES_DATA:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/data}
DATASETS=replica,mp3d
TASKS=propane_gas_leak,methanol_pool_fire
PARTS=fds,scene_info,depth_images
SCENES=
JOBS=4
KEEP=0
DRY=0

usage() {
  cat <<EOF
Usage: $0 [options]
  --dataset LIST   replica,mp3d (default: both)
  --task LIST      propane_gas_leak,methanol_pool_fire (default: both)
  --parts LIST     fds,scene_info,depth_images (default: all)
  --scenes LIST    only these FDS scenes, e.g. apartment_0,room_0 (default: all)
  --dest DIR       output folder (default: \$ODORSPACES_DATA or ./data)
  -j, --jobs N     archives downloaded in parallel (default: 4)
  --keep-archives  keep the downloaded archives after extraction
  --dry-run        list the selected archives and their total size, download nothing
EOF
}

while [ $# -gt 0 ]; do
  case $1 in
    --dataset) DATASETS=$2; shift 2 ;;
    --task) TASKS=$2; shift 2 ;;
    --parts) PARTS=$2; shift 2 ;;
    --scenes) SCENES=$2; shift 2 ;;
    --dest) DEST=$2; shift 2 ;;
    -j|--jobs) JOBS=$2; shift 2 ;;
    --keep-archives) KEEP=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

for cmd in curl tar sha256sum python3; do
  command -v $cmd >/dev/null || { echo "missing command: $cmd" >&2; exit 1; }
done

mkdir -p "$DEST/.download"
DEST=$(cd "$DEST" && pwd)
STATE=$DEST/.download
curl -fsSL --retry 5 -o "$STATE/MANIFEST.json" "$BASE_URL/MANIFEST.json"
curl -fsSL --retry 5 -o "$DEST/DATA_LICENSE.md" "$BASE_URL/DATA_LICENSE.md"

LIST=$STATE/selected.txt
python3 - "$STATE/MANIFEST.json" "$DATASETS" "$TASKS" "$PARTS" "$SCENES" > "$LIST" <<'EOF'
import json, sys
manifest, datasets, tasks, parts, scenes = sys.argv[1:]
datasets, tasks, parts = (set(x.split(",")) for x in (datasets, tasks, parts))
scenes = set(scenes.split(",")) if scenes else None
rows = []
for key, v in json.load(open(manifest))["files"].items():
    p = key.split("/")
    if len(p) < 2 or p[0] not in datasets:
        continue
    if p[1] == "fds":
        if "fds" not in parts or p[2] not in tasks:
            continue
        if scenes is not None and p[3][: -len(".tar")] not in scenes:
            continue
    elif p[1].split(".")[0] == "scenes" or p[1].split(".")[0] not in parts:
        continue
    rows.append((v["size"], key, v["sha256"]))
for size, key, sha in sorted(rows, reverse=True):
    print(key, size, sha)
EOF

read -r N TOTAL MAXSZ < <(awk '{n++; t+=$2; if ($2>m) m=$2} END {print n+0, t+0, m+0}' "$LIST")
[ "$N" -gt 0 ] || { echo "no archives match the selection" >&2; exit 1; }
human() { awk -v b="$1" 'BEGIN {split("B KB MB GB TB", u); i=1; while (b>=1000 && i<5) {b/=1000; i++} printf "%.1f %s", b, u[i]}'; }
echo "Selected $N archives, $(human "$TOTAL") -> $DEST"
if [ $DRY = 1 ]; then
  awk '{printf "  %-50s %8.2f GB\n", $1, $2/1e9}' "$LIST"
  exit 0
fi
echo "By downloading you agree to the terms in $DEST/DATA_LICENSE.md."

AVAIL=$(df -PB1 "$DEST" | awk 'NR==2 {print $4}')
NEED=$(( TOTAL + MAXSZ * (JOBS < N ? JOBS : N) ))
if [ "$AVAIL" -lt "$NEED" ]; then
  echo "warning: $(human "$AVAIL") free in $DEST; extracted data plus archives in flight need up to $(human "$NEED")" >&2
fi

fetch() {
  local key=$1 size=$2 sha=$3
  local done_mark=$STATE/$key.done file=$STATE/$key
  [ -e "$done_mark" ] && { echo "skip  $key (done)"; return 0; }
  mkdir -p "$(dirname "$file")"
  local try
  for try in 1 2 3; do
    if [ -e "$file" ] && [ "$(stat -c %s "$file")" -gt "$size" ]; then rm -f "$file"; fi
    if [ ! -e "$file" ] || [ "$(stat -c %s "$file")" -lt "$size" ]; then
      curl -fsSL --retry 10 --retry-delay 5 --retry-connrefused -C - -o "$file" "$BASE_URL/$key" || continue
    fi
    if [ "$(stat -c %s "$file")" = "$size" ] && [ "$(sha256sum "$file" | cut -d' ' -f1)" = "$sha" ]; then
      tar -xf "$file" -C "$DEST" || { echo "FAIL  $key (extract)" >&2; return 1; }
      [ $KEEP = 1 ] || rm -f "$file"
      touch "$done_mark"
      echo "done  $key"
      return 0
    fi
    echo "retry $key (size/sha256 mismatch)" >&2
    rm -f "$file"
  done
  echo "FAIL  $key" >&2
  return 1
}
export -f fetch
export BASE_URL DEST STATE KEEP

if xargs -P "$JOBS" -L 1 bash -c 'fetch "$@"' _ < "$LIST"; then
  echo "All $N archives are in $DEST. Set: export ODORSPACES_DATA=$DEST"
else
  echo "Some archives failed; run the same command again to resume." >&2
  exit 1
fi
