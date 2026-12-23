#!/usr/bin/env bash
# Machine without Docker (e.g. the cluster): generate the no-docker shard and upload it.
#   AGENT_MODEL  Inspect model id of the monitored agent, e.g. openrouter/qwen/qwen3.8-27b
#   HF_REPO      private HF dataset repo for shards, e.g. viviable/active-monitor-data
#   SHARD        shard id, e.g. nodocker-001 (unique per machine/run)
set -euo pipefail
: "${AGENT_MODEL:?}" "${HF_REPO:?}" "${SHARD:?}"
export UNTRUSTED_MODEL=${UNTRUSTED_MODEL:-$AGENT_MODEL} TRUSTED_MODEL=${TRUSTED_MODEL:-$AGENT_MODEL}  # SHADE judge
am gen-shard --config configs/gen_nodocker.yaml --work "work/$SHARD" --shard-dir "shards/$SHARD"
am shard verify "shards/$SHARD"
am shard push "shards/$SHARD" --repo "$HF_REPO"
