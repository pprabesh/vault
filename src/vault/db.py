"""Connections and the per-user database session that row-level security reads.

Two database roles:
- the owner (DATABASE_URL) creates tables, loads data and builds the search index;
- `vault_app` (APP_DATABASE_URL) answers questions. Row-level security applies to it, so it
  only ever sees the rows the current user may see.

`set_user` records who is asking in two session settings, `vault.user_id` and `vault.role`,
which the policies in db/rls.sql read. Search and every tool call it before querying, so the
database always filters for the user the code thinks it is serving. If it is never called,
the policies match nothing: the failure mode is "no rows", never "all rows".
"""

from __future__ import annotations

import psycopg
from psycopg import sql

from vault.config import APP_ROLE, RLS_SQL
from vault.users import User


def set_user(conn: psycopg.Connection, user: User) -> None:
    """Make this connection act for `user` until the next call."""
    conn.execute("SELECT set_config('vault.user_id', %s, false), "
                 "set_config('vault.role', %s, false)", (user.id, user.role))


def clear_user(conn: psycopg.Connection) -> None:
    conn.execute("SELECT set_config('vault.user_id', '', false), "
                 "set_config('vault.role', '', false)")


def apply_rls(conn: psycopg.Connection) -> None:
    """Create the app role and the row-level security policies (idempotent). Run as owner."""
    conn.execute(RLS_SQL.read_text())
    db = conn.execute("SELECT current_database()").fetchone()[0]
    conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(
        sql.Identifier(db), sql.Identifier(APP_ROLE)))
