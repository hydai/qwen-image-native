#!/bin/bash
# Compare three independent processes, a shared process, and resident models.
set -eo pipefail
if (( $# < 4 )); then
  echo "Usage: $0 RESULT_DIR INPUT_1 INPUT_2 INPUT_3 [generator options...]" >&2
  exit 2
fi

results=$1
inputs=("$2" "$3" "$4")
shift 4
mkdir "$results"
binary=${QWEN_BIN:-./build/qwen_image_native}
options=(--mode generate --width 1824 --height 1216 --steps 8 --dit-wide-down --vae-mps-stage all "$@")

for trial in fresh-1 unload-1 resident-1 resident-2 unload-2 fresh-2; do
  prefix="$results/$trial"
  if [[ $trial == fresh-* ]]; then
    for i in 0 1 2; do
      /usr/bin/time -p -o "$prefix-$i.time" "$binary" "${options[@]}" \
        --ref-dir "${inputs[i]}" --out-png "$prefix-$i.png" > "$prefix-$i.log"
    done
  else
    policy=()
    if [[ $trial == unload-* ]]; then policy+=(--unload-between-images); fi
    /usr/bin/time -p -o "$prefix.time" "$binary" "${options[@]}" "${policy[@]}" \
      --ref-dir "${inputs[0]}" --out-png "$prefix-0.png" \
      --next-image "${inputs[1]}" "$prefix-1.png" --next-image "${inputs[2]}" "$prefix-2.png" \
      > "$prefix.log"
  fi
  for i in 0 1 2; do
    cmp "$results/fresh-1-$i.png" "$prefix-$i.png"
  done
  echo "$trial complete"
done
