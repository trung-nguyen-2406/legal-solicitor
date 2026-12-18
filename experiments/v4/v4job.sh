#!/bin/bash
# Builds legal_v4 (Postgres) and legal_v4 / legal_v4_docs (Qdrant) from legal_v3 plus the vbpl.vn dataset.
# legal_v3 and its collections are only read. Every step leaves a marker in ~/trung/v4/done; rerun to resume.
# usage: ~/trung/guard.sh 20 ~/trung/app/experiments/v4/v4job.sh
set -u
T=~/trung; V=$T/v4; DONE=$V/done; mkdir -p $DONE
log() { echo "[$(date '+%F %T')] $*"; }
step() { [ -f $DONE/$1 ]; }
mark() { touch $DONE/$1; log "STEP DONE $1"; }
PY=$T/.venv/bin/python
export HF_HUB_OFFLINE=1 QDRANT_HOST=http://127.0.0.1:56333 QDRANT_API_KEY="$(cat $T/qdrant/api_key)"
export DATABASE_DSN="postgresql://trung:$(cat $T/pg/password)@127.0.0.1:55432/legal_v4"
cd $T/app

if ! step match; then
  PYTHONPATH=. $PY experiments/v4/match.py --out $V || { log "FAILED match"; exit 1; }
  mark match
fi
if ! step fetch; then
  $PY experiments/v4/fetch_text.py --v4 $V --max-minutes 30 || { log "FAILED fetch"; exit 1; }
  mark fetch
fi
if ! step database; then
  docker exec trung-pg pg_dump -U trung -Fc -N clean -N backup_20261206 legal_v3 > $V/legal_v3.dump || { log "FAILED dump"; exit 1; }
  docker exec trung-pg dropdb -U trung --if-exists legal_v4
  docker exec trung-pg createdb -U trung legal_v4 || { log "FAILED createdb"; exit 1; }
  docker exec -i trung-pg pg_restore -U trung -d legal_v4 --no-owner < $V/legal_v3.dump || { log "FAILED restore"; exit 1; }
  rm -f $V/legal_v3.dump
  mark database
fi
for s in docs rel meta; do
  if ! step $s; then
    PYTHONPATH=. $PY experiments/v4/build_v4.py --stage $s --v4 $V || { log "FAILED $s"; exit 1; }
    mark $s
  fi
done
if ! step qdrant; then
  (cd $V && PYTHONPATH=$T/app $PY $T/app/scripts/build_full_qdrant.py --source legal_v3 --target legal_v4 --model-dir $T/models/bge-m3) \
    || { log "FAILED qdrant"; exit 1; }
  mark qdrant
fi
if ! step docindex; then
  PYTHONPATH=. $PY scripts/build_doc_index.py --model-dir $T/models/bge-m3 --collection legal_v4_docs || { log "FAILED docindex"; exit 1; }
  mark docindex
fi
log ALL_DONE
