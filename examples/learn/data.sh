#!/usr/bin/env bash
# Run from the repository root. Keep "dot dash" for validation.
set -euo pipefail
mkdir -p out/learn

pair() {
    for color in 1 2; do
        printf '{"input_ids":[%d,%d,%d,5,%d],"loss_mask":[0,0,0,0,1]}\n' "$color" "$1" "$2" "$color"
    done
}

pair 3 4 > out/learn/valid.jsonl
for ((round = 0; round < 8; round++)); do
    pair 3 3
    pair 4 4
    pair 4 3
done > out/learn/train.jsonl
