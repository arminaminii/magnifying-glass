#!/usr/bin/env bash
# Phase 6.2 — Operational Backup & Restore Script (PostgreSQL + Calibrated Fusion Weights)
set -euo pipefail

ACTION="${1:-backup}"
BACKUP_DIR="${BACKUP_DIR:-./backups}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
PG_USER="${POSTGRES_USER:-docforensics}"
PG_DB="${POSTGRES_DB:-docforensics}"

mkdir -p "${BACKUP_DIR}"

if [ "${ACTION}" = "backup" ]; then
  echo "[1/2] Dumping PostgreSQL database (${PG_DB})..."
  docker compose exec -T postgres pg_dump -U "${PG_USER}" -d "${PG_DB}" | gzip > "${BACKUP_DIR}/pg_${PG_DB}_${STAMP}.sql.gz"
  echo "[2/2] Archiving calibrated fusion weights (if present)..."
  if [ -d "./weights" ]; then
    tar -czf "${BACKUP_DIR}/weights_${STAMP}.tar.gz" ./weights
  fi
  echo "Backup complete in ${BACKUP_DIR}/"
elif [ "${ACTION}" = "restore" ]; then
  DUMP_FILE="${2:?Provide path to .sql.gz dump}"
  echo "Restoring ${DUMP_FILE} into ${PG_DB}..."
  gunzip -c "${DUMP_FILE}" | docker compose exec -T postgres psql -U "${PG_USER}" -d "${PG_DB}"
  echo "Restore complete."
else
  echo "Usage: $0 backup | restore <dump.sql.gz>"
  exit 1
fi
