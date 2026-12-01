#!/bin/bash
# Create (or update) the limited MySQL user the backend connects as.
#
# A fresh database volume gets this user from docker-compose (MYSQL_USER /
# MYSQL_PASSWORD). An existing volume does not, so run this once after
# pulling the change, with the stack up:
#
#   bash scripts/create_db_app_user.sh
#
# Reads MYSQL_ROOT_PASSWORD, MYSQL_APP_USER (default brent_app) and
# MYSQL_APP_PASSWORD from .env. Never prints them.

set -euo pipefail
cd "$(dirname "$0")/.."

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi

CONTAINER="${MYSQL_CONTAINER:-brent-mysql}"
APP_USER="${MYSQL_APP_USER:-brent_app}"

if [ -z "${MYSQL_ROOT_PASSWORD:-}" ] || [ -z "${MYSQL_APP_PASSWORD:-}" ]; then
  echo "Set MYSQL_ROOT_PASSWORD and MYSQL_APP_PASSWORD in .env first." >&2
  exit 1
fi
case "$APP_USER$MYSQL_APP_PASSWORD" in
  *"'"* | *\\* )
    echo "MYSQL_APP_USER and MYSQL_APP_PASSWORD must not contain quotes or backslashes." >&2
    exit 1
    ;;
esac

# Only brent_db1, and no DROP, GRANT, FILE or server-wide rights.
docker exec -i -e MYSQL_PWD="$MYSQL_ROOT_PASSWORD" "$CONTAINER" mysql -uroot <<SQL
CREATE USER IF NOT EXISTS '${APP_USER}'@'%' IDENTIFIED BY '${MYSQL_APP_PASSWORD}';
ALTER USER '${APP_USER}'@'%' IDENTIFIED BY '${MYSQL_APP_PASSWORD}';
REVOKE ALL PRIVILEGES, GRANT OPTION FROM '${APP_USER}'@'%';
GRANT SELECT, INSERT, UPDATE, DELETE, CREATE, INDEX ON brent_db1.* TO '${APP_USER}'@'%';
FLUSH PRIVILEGES;
SQL

echo "MySQL user '${APP_USER}' can now use brent_db1 only."
echo "Restart the backend: docker compose up -d backend"
