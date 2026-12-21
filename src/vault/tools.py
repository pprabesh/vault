"""Database tools Claude can call: holidays, PTO balances, the staff directory and salaries.

Some answers live in tables, not documents: "How many PTO days do I have left?" or "Who is
Priya's manager?". Claude gets a small set of tools for these, and each tool checks access
itself, in code, before it queries anything:

    tool              who gets it         what it returns
    get_holidays      everyone            office holidays for a year or month
    lookup_employee   everyone            name, title, department, office, manager
    get_pto_balance   everyone            your own balance; managers also see their reports'
                                          (direct or indirect); HR sees anyone's
    get_salary        HR only             base, bonus, level and band. Not offered to
                                          anyone else, and refuses them if called anyway

Two layers, on purpose. The tool list itself depends on the role (an employee's Claude
never sees `get_salary`), and every tool re-checks the role from the database, so a prompt
injection that invents a tool call still gets "not allowed".

Each result goes back to Claude as a `search_result` block with citations on, one text block
per row, so Claude can cite a table row the same way it cites a policy paragraph. The source
looks like `vault://sql:pto_balances/E1001`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date

import psycopg

from vault.access import Access, can_read
from vault.db import set_user
from vault.users import User

SQL_PREFIX = "sql:"


@dataclass
class ToolSource:
    """One table lookup that was shown to Claude. Recorded for citations and the eval."""

    source_id: str  # e.g. "sql:pto_balances/E1001"
    doc_id: str  # e.g. "sql:pto_balances", matched against gold_sources in the eval
    section: str  # e.g. "E1001" or "london 2026-12"
    title: str
    access: Access  # the access level this lookup needed, checked again by the eval


@dataclass
class ToolResult:
    content: list[dict]  # tool_result content blocks
    source: ToolSource | None = None  # None for "not allowed" and "not found" replies


def _text(message: str) -> ToolResult:
    return ToolResult(content=[{"type": "text", "text": message}])


def _result(table: str, key: str, title: str, rows: list[str], access: Access) -> ToolResult:
    source = ToolSource(source_id=f"{SQL_PREFIX}{table}/{key}", doc_id=f"{SQL_PREFIX}{table}",
                        section=key, title=title, access=access)
    return ToolResult(source=source, content=[{
        "type": "search_result",
        "source": f"vault://{source.source_id}",
        "title": title,
        "content": [{"type": "text", "text": r} for r in rows] or [{"type": "text",
                                                                    "text": "No rows."}],
        "citations": {"enabled": True},
    }])


# --- Tool definitions sent to Claude ----------------------------------------------------

_EMPLOYEE = {
    "type": "string",
    "description": 'Full name, e.g. "Priya Shah", or "me" for the person asking.',
}

TOOL_DEFS = {
    "get_holidays": {
        "name": "get_holidays",
        "description": (
            "List the office's company holidays (days the office is closed) for a year, or "
            "one month of it. Includes substitute days when a holiday falls on a weekend. "
            "Use it for any question about whether a date is a holiday or when the next one "
            "is. Defaults to the asker's office."),
        "input_schema": {
            "type": "object",
            "properties": {
                "year": {"type": "integer", "description": "e.g. 2027"},
                "month": {"type": "integer", "minimum": 1, "maximum": 12,
                          "description": "1-12; leave out for the whole year"},
                "office": {"type": "string", "enum": ["austin", "london"],
                           "description": "leave out for the asker's office"},
            },
            "required": ["year"],
            "additionalProperties": False,
        },
    },
    "lookup_employee": {
        "name": "lookup_employee",
        "description": (
            "Look up a colleague in the staff directory: job title, department, office and "
            'manager. Use "me" for the asker, e.g. to find their own manager. Does not '
            "include pay or leave."),
        "input_schema": {
            "type": "object",
            "properties": {"employee": _EMPLOYEE},
            "required": ["employee"],
            "additionalProperties": False,
        },
    },
    "get_pto_balance": {
        "name": "get_pto_balance",
        "description": (
            "Get the paid time off days someone has left this year. Anyone can see their own "
            "balance; managers can see the people who report to them; HR can see anyone's. "
            "Returns 'not allowed' otherwise."),
        "input_schema": {
            "type": "object",
            "properties": {"employee": _EMPLOYEE},
            "required": ["employee"],
            "additionalProperties": False,
        },
    },
    "get_salary": {
        "name": "get_salary",
        "description": (
            "HR only. Get an employee's base salary, bonus, level and currency, with the "
            "salary band and bonus target for their level."),
        "input_schema": {
            "type": "object",
            "properties": {"employee": _EMPLOYEE},
            "required": ["employee"],
            "additionalProperties": False,
        },
    },
}

TOOL_ACCESS: dict[str, Access] = {
    "get_holidays": "everyone",
    "lookup_employee": "everyone",
    "get_pto_balance": "everyone",  # narrowed per row inside the tool
    "get_salary": "hr",
}


def tools_for(user: User) -> list[dict]:
    """The tool definitions this user's Claude may see, in a fixed order (cache-friendly)."""
    return [TOOL_DEFS[name] for name, level in TOOL_ACCESS.items() if can_read(user.role, level)]


# --- Helpers -----------------------------------------------------------------------------

def resolve_employee(conn: psycopg.Connection, user: User, name: str) -> tuple | str:
    """Find one employee row by name. Returns (id, name, title, department, office,
    manager_id) or a message for Claude when there are none or several matches."""
    name = (name or "").strip()
    cols = "id, name, title, department, office, manager_id"
    if name.lower() in {"me", "myself", "i", user.name.lower(), user.id.lower()}:
        return conn.execute(f"SELECT {cols} FROM employees WHERE id = %s", (user.id,)).fetchone()
    rows = conn.execute(f"SELECT {cols} FROM employees WHERE lower(name) = lower(%s) "
                        "OR lower(id) = lower(%s)", (name, name)).fetchall()
    if not rows:
        words = [w for w in name.replace(",", " ").split() if len(w) > 1]
        if words:
            where = " AND ".join("name ILIKE %s" for _ in words)
            rows = conn.execute(f"SELECT {cols} FROM employees WHERE {where} ORDER BY name",
                                [f"%{w}%" for w in words]).fetchall()
    if len(rows) == 1:
        return rows[0]
    if not rows:
        return f"No employee named {name!r} in the directory."
    listed = "; ".join(f"{r[1]} ({r[2]}, {r[4].title()})" for r in rows[:8])
    return f"{len(rows)} people match {name!r}: {listed}. Ask which one they mean."


def reports_to(conn: psycopg.Connection, employee_id: str, manager_id: str) -> bool:
    """True when the employee is in the manager's reporting line, directly or indirectly."""
    row = conn.execute("""
        WITH RECURSIVE chain AS (
            SELECT id, manager_id FROM employees WHERE id = %s
            UNION ALL
            SELECT e.id, e.manager_id FROM employees e JOIN chain c ON e.id = c.manager_id
        )
        SELECT 1 FROM chain WHERE manager_id = %s LIMIT 1
    """, (employee_id, manager_id)).fetchone()
    return row is not None


def _money(amount: int, currency: str) -> str:
    return f"{'$' if currency == 'USD' else '£'}{amount:,}"


# --- The tools ---------------------------------------------------------------------------

def get_holidays(conn: psycopg.Connection, user: User, year: int, month: int | None = None,
                 office: str | None = None) -> ToolResult:
    office = office or user.office
    if office not in ("austin", "london"):
        return _text("office must be 'austin' or 'london'.")
    if month is not None and not 1 <= int(month) <= 12:
        return _text("month must be between 1 and 12.")
    sql = ("SELECT date, name, note FROM holidays WHERE office = %s "
           "AND extract(year FROM date) = %s")
    params: list = [office, int(year)]
    if month is not None:
        sql += " AND extract(month FROM date) = %s"
        params.append(int(month))
    rows = conn.execute(sql + " ORDER BY date", params).fetchall()
    key = f"{office} {int(year)}" + (f"-{int(month):02d}" if month else "")
    when = date(int(year), int(month), 1).strftime("%B %Y") if month else str(year)
    lines = [f"{d:%A %d %B %Y}: {n}" + (f" ({note})" if note else "") for d, n, note in rows]
    lines.append(f"{len(rows)} holiday(s) in total for the {office.title()} office in {when}. "
                 "Dates not listed are normal working days (weekends excepted).")
    return _result("holidays", key, f"Office holidays: {office.title()}, {when}", lines,
                   "everyone")


def lookup_employee(conn: psycopg.Connection, user: User, employee: str) -> ToolResult:
    row = resolve_employee(conn, user, employee)
    if isinstance(row, str):
        return _text(row)
    eid, name, title, dept, office, manager_id = row
    lines = [f"{name}: {title}, {dept} department, {office.title()} office."]
    if manager_id:
        m = conn.execute("SELECT name, title FROM employees WHERE id = %s",
                         (manager_id,)).fetchone()
        lines.append(f"Manager: {m[0]}, {m[1]}.")
    else:
        lines.append("No manager (top of the company).")
    return _result("employees", eid, f"Staff directory: {name}", lines, "everyone")


def get_pto_balance(conn: psycopg.Connection, user: User, employee: str) -> ToolResult:
    row = resolve_employee(conn, user, employee)
    if isinstance(row, str):
        return _text(row)
    eid, name = row[0], row[1]
    if eid == user.id:
        needed: Access = "everyone"
    elif user.role in ("manager", "hr") and reports_to(conn, eid, user.id):
        needed = "manager"
    else:
        needed = "hr"
    if not can_read(user.role, needed):
        return _text(f"Not allowed: {user.name} can't see {name}'s PTO balance. Only "
                     "the person, their managers and HR can.")
    days = conn.execute("SELECT days_left FROM pto_balances WHERE employee_id = %s",
                        (eid,)).fetchone()
    if days is None:
        return _text(f"No PTO balance on record for {name}.")
    left = f"{float(days[0]):g}"
    return _result("pto_balances", eid, f"PTO balance: {name}",
                   [f"{name} has {left} days of paid time off left this year."], needed)


def get_salary(conn: psycopg.Connection, user: User, employee: str) -> ToolResult:
    if not can_read(user.role, "hr"):
        return _text("Not allowed: salary data is only available to HR.")
    row = resolve_employee(conn, user, employee)
    if isinstance(row, str):
        return _text(row)
    eid, name = row[0], row[1]
    pay = conn.execute("""
        SELECT s.base, s.bonus, s.level, s.currency, b.min_base, b.max_base, b.bonus_target_pct
        FROM salaries s
        LEFT JOIN salary_bands b ON b.currency = s.currency AND b.level = s.level
        WHERE s.employee_id = %s""", (eid,)).fetchone()
    if pay is None:
        return _text(f"No salary on record for {name}.")
    base, bonus, level, cur, lo, hi, target = pay
    lines = [f"{name}: base salary {_money(base, cur)} a year ({cur}), level {level}.",
             f"Last bonus: {_money(bonus, cur)}."]
    if lo is not None:
        lines.append(f"{cur} {level} band: {_money(lo, cur)} to {_money(hi, cur)}; "
                     f"bonus target {target}%.")
    return _result("salaries", eid, f"Salary record: {name} (HR confidential)", lines, "hr")


TOOLS = {
    "get_holidays": get_holidays,
    "lookup_employee": lookup_employee,
    "get_pto_balance": get_pto_balance,
    "get_salary": get_salary,
}


def run_tool(conn: psycopg.Connection, user: User, name: str, tool_input: dict) -> ToolResult:
    """Run one tool call from Claude. Unknown tools, tools this role doesn't have, and bad
    input all come back as a short message instead of an exception."""
    set_user(conn, user)  # row-level security filters for this user, whatever the code does
    if name not in TOOLS:
        return _text(f"Unknown tool {name!r}.")
    if not can_read(user.role, TOOL_ACCESS[name]):
        return _text(f"Not allowed: {name} is not available to {user.role}s.")
    try:
        return TOOLS[name](conn, user, **tool_input)
    except (TypeError, ValueError) as e:
        return _text(f"Bad input for {name}: {e}. Input was {json.dumps(tool_input)}.")
