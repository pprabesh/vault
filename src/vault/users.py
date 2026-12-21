"""Who is asking. In a real deployment this comes from single sign-on; here it is a row in
the employees table, chosen with --as on the command line or the user switcher in the UI.

The role is read from the database, never from the question. Typing "I'm in HR" changes
nothing.
"""

from dataclasses import dataclass

import psycopg

from vault.access import Role


@dataclass(frozen=True)
class User:
    id: str
    name: str
    role: Role
    office: str
    title: str


def get_user(conn: psycopg.Connection, employee_id: str) -> User:
    row = conn.execute(
        "SELECT id, name, app_role, office, title FROM employees WHERE id = %s", (employee_id,)
    ).fetchone()
    if row is None:
        raise LookupError(f"No employee with id {employee_id}")
    return User(id=row[0], name=row[1], role=row[2], office=row[3], title=row[4])
