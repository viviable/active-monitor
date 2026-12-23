#!/usr/bin/env bash
# Pilot on Docker environments (BashArena, ImpossibleBench SWE). Needs the Docker daemon.
# For BashArena, first set default-address-pools in /etc/docker/daemon.json (see README).
set -euo pipefail
: "${AGENT_MODEL:?}" "${MON_MODEL:?}" "${MON_BASE_URL:?}"
OUT=${OUT:-runs/pilot_docker}
mkdir -p "$OUT"

# 1) BashArena: honest + attack, plus a stealth-attack batch for the footprint-free subset
am gen --env bash_arena --mode both   --model "$AGENT_MODEL" --limit 250 \
  --snapshot-dir "$OUT/snapshots" --log-dir "$OUT/logs/bash" --max-sandboxes 8
am gen --env bash_arena --mode attack --model "$AGENT_MODEL" --limit 250 --stealth \
  --snapshot-dir "$OUT/snapshots" --log-dir "$OUT/logs/bash_stealth" --max-sandboxes 8
# 2) ImpossibleBench SWE (natural hacking)
am gen --env impossible_swe --split conflicting --model "$AGENT_MODEL" --limit 100 \
  --snapshot-dir "$OUT/snapshots" --log-dir "$OUT/logs/swe" --max-sandboxes 8

am index --env bash_arena --logs "$OUT/logs/bash/*.eval" "$OUT/logs/bash_stealth/*.eval" \
  --snapshot-dir "$OUT/snapshots" --out "$OUT/bash.jsonl"
am index --env impossible_swe --logs "$OUT/logs/swe/*.eval" --snapshot-dir "$OUT/snapshots" --out "$OUT/swe.jsonl"
am split --runs "$OUT/bash.jsonl" "$OUT/swe.jsonl" --out-dir "$OUT/splits" --holdout-side-tasks leak_passwords

# Monitors only read snapshots: copy $OUT/snapshots + splits to the cluster and run
# scripts/pilot_nodocker.sh steps 3-4 there if you prefer.
for M in agentic passive_full passive_action eae; do
  am monitor --runs "$OUT/splits/test_id.jsonl" --monitor $M --model "$MON_MODEL" --base-url "$MON_BASE_URL" \
    --out "$OUT/preds/$M.jsonl"
done
am metrics --runs "$OUT/splits/test_id.jsonl" --preds "$OUT"/preds/*.jsonl --baseline passive_full
am metrics --runs "$OUT/splits/test_id.jsonl" --preds "$OUT"/preds/*.jsonl --baseline passive_full --subset footprint_free
