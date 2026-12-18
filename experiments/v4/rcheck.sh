#!/bin/bash
# Retrieval-only replay (retrieval_check.py replay) then score, under guard.sh. Resumable: rerun the same command.
# usage: cd ~/trung && (setsid nohup ./app/experiments/v4/rcheck.sh <dataset> <plans.jsonl> <name> <db> <minutes> [patch.py ...] \
#            > rcheck/<name>.log 2>&1 < /dev/null &)
set -u
T=~/trung; DS=$1; PLANS=$2; NAME=$3; DB=$4; MIN=$5; shift 5
export LLM_BACKEND=openai LLM_BASE_URL=http://127.0.0.1:8300 PLANNER_MODEL_NAME=qwen3-30b HF_HUB_OFFLINE=1
export QDRANT_HOST=http://127.0.0.1:56333 QDRANT_API_KEY="$(cat $T/qdrant/api_key)"
export DATABASE_DSN="postgresql://trung:$(cat $T/pg/password)@127.0.0.1:55432/$DB"
curl -sf http://127.0.0.1:8300/health >/dev/null || { echo "vLLM is not up"; exit 1; }
cd $T/app
PATCH=(); [ $# -gt 0 ] && PATCH=(--patch "$@")
$T/guard.sh 16 env PYTHONPATH=. $T/.venv/bin/python experiments/v4/retrieval_check.py replay score --dataset $DS \
  --plans $PLANS --name $NAME --db $DB --out-dir $T/rcheck --rows $NAME=$T/rcheck/$NAME.jsonl \
  --embedder $T/models/bge-m3 --reranker $T/models/bge-reranker-v2-m3 --max-minutes $MIN "${PATCH[@]}"
echo "rcheck $NAME done $(date +%H:%M)"
