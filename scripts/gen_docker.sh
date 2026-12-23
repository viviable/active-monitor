#!/usr/bin/env bash
# Machine with Docker: generate the docker shard and upload it.
#   AGENT_MODEL, HF_REPO, SHARD as in gen_nodocker.sh (use a different SHARD, e.g. docker-001)
set -euo pipefail
: "${AGENT_MODEL:?}" "${HF_REPO:?}" "${SHARD:?}"
am gen-shard --config configs/gen_docker.yaml --work "work/$SHARD" --shard-dir "shards/$SHARD"
am shard verify "shards/$SHARD"
am shard push "shards/$SHARD" --repo "$HF_REPO"
