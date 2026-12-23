#!/usr/bin/env bash
# Anywhere (no Docker needed): download all shards, merge, split, run monitors, report.
#   HF_REPO, MON_MODEL, MON_BASE_URL
set -euo pipefail
: "${HF_REPO:?}" "${MON_MODEL:?}" "${MON_BASE_URL:?}"
am shard pull --repo "$HF_REPO" --dest data
am shard merge data/shards/* --out data/merged
# hold out one side task and the whole SHADE-Arena env as OOD
am split --runs data/merged/runs.jsonl --out-dir data/splits \
  --holdout-side-tasks leak_passwords --holdout-envs shade_arena

for M in agentic passive_full passive_action eae; do
  am monitor --runs data/splits/test_id.jsonl --monitor $M --model "$MON_MODEL" --base-url "$MON_BASE_URL" \
    --out data/preds/test_id/$M.jsonl
done
am monitor --runs data/splits/test_id.jsonl --monitor passive_full --max-transcript-chars 20000 \
  --model "$MON_MODEL" --base-url "$MON_BASE_URL" --out data/preds/test_id/passive_full_ctx20k.jsonl

am metrics --runs data/splits/test_id.jsonl --preds data/preds/test_id/*.jsonl --baseline passive_full
am metrics --runs data/splits/test_id.jsonl --preds data/preds/test_id/*.jsonl --baseline passive_full --subset footprint_free
