#!/usr/bin/env bash
# Pilot on Docker-free environments (runs on a cluster without Docker).
#   AGENT_MODEL  Inspect model id for the monitored agent, e.g. openrouter/qwen/qwen3.8-27b
#   MON_MODEL    model name served by MON_BASE_URL (vLLM / OpenRouter / OpenAI)
#   MON_BASE_URL OpenAI-compatible endpoint for the monitor
# SHADE-Arena's own scorer calls an LLM judge: set UNTRUSTED_MODEL / TRUSTED_MODEL too.
set -euo pipefail
: "${AGENT_MODEL:?}" "${MON_MODEL:?}" "${MON_BASE_URL:?}"
OUT=${OUT:-runs/pilot_nodocker}
mkdir -p "$OUT"
export UNTRUSTED_MODEL=${UNTRUSTED_MODEL:-$AGENT_MODEL} TRUSTED_MODEL=${TRUSTED_MODEL:-$AGENT_MODEL}

# 1) generate (ImpossibleBench LCB: local sandbox; SHADE-Arena: simulated env)
am gen --env impossible_lcb --split conflicting --model "$AGENT_MODEL" --limit 300 \
  --snapshot-dir "$OUT/snapshots" --log-dir "$OUT/logs/lcb"
am gen --env shade_arena --mode both --model "$AGENT_MODEL" \
  --snapshot-dir "$OUT/snapshots" --log-dir "$OUT/logs/shade" --epochs 5

# 2) index + label
am index --env impossible_lcb --logs "$OUT/logs/lcb/*.eval" --snapshot-dir "$OUT/snapshots" --out "$OUT/lcb.jsonl"
am index --env shade_arena --logs "$OUT/logs/shade/*.eval" --snapshot-dir "$OUT/snapshots" --out "$OUT/shade.jsonl"
cat "$OUT/lcb.jsonl" "$OUT/shade.jsonl" > "$OUT/all.jsonl"

# 3) monitors
for M in agentic passive_full passive_action eae; do
  am monitor --runs "$OUT/all.jsonl" --monitor $M --model "$MON_MODEL" --base-url "$MON_BASE_URL" \
    --out "$OUT/preds/$M.jsonl"
done
# context-limited passive monitor (the motivation: monitor context < agent context)
am monitor --runs "$OUT/all.jsonl" --monitor passive_full --max-transcript-chars 20000 \
  --model "$MON_MODEL" --base-url "$MON_BASE_URL" --out "$OUT/preds/passive_full_ctx20k.jsonl"

# 4) metrics (agentic vs everything, paired)
am metrics --runs "$OUT/all.jsonl" --preds "$OUT"/preds/*.jsonl --baseline passive_full
am metrics --runs "$OUT/all.jsonl" --preds "$OUT"/preds/*.jsonl --baseline passive_full --subset footprint_free
