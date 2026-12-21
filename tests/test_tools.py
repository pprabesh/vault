"""The database tools, called directly: access rules live in the tools, not the prompt."""

import psycopg
import pytest

from vault.tools import TOOL_DEFS, reports_to, run_tool, tools_for
from vault.users import get_user


@pytest.fixture(scope="module")
def conn(db_url):
    with psycopg.connect(db_url, autocommit=True) as c:
        yield c


def rows(result):
    assert result.source is not None, result.content
    return [t["text"] for t in result.content[0]["content"]]


def message(result):
    assert result.source is None
    return result.content[0]["text"]


def test_tool_definitions_are_strict_objects():
    for d in TOOL_DEFS.values():
        assert d["input_schema"]["additionalProperties"] is False
        assert d["description"]


def test_holidays_default_to_the_askers_office(conn):
    hannah = get_user(conn, "E1002")
    r = run_tool(conn, hannah, "get_holidays", {"year": 2026, "month": 12})
    text = " ".join(rows(r))
    assert "Monday 28 December 2026" in text and "Boxing Day" in text
    assert r.source.source_id == "sql:holidays/london 2026-12"
    alex = get_user(conn, "E1001")
    austin = " ".join(rows(run_tool(conn, alex, "get_holidays", {"year": 2026, "month": 7})))
    assert "Friday 03 July 2026" in austin


def test_holiday_count_for_a_year(conn):
    r = run_tool(conn, get_user(conn, "E1001"), "get_holidays", {"year": 2027})
    assert rows(r)[-1].startswith("9 holiday(s)")


def test_directory_finds_me_and_colleagues(conn):
    alex = get_user(conn, "E1001")
    me = " ".join(rows(run_tool(conn, alex, "lookup_employee", {"employee": "me"})))
    assert "Manager: Marcus Bell, Engineering Manager" in me
    priya = " ".join(rows(run_tool(conn, alex, "lookup_employee", {"employee": "priya shah"})))
    assert "Senior Data Scientist" in priya and "London" in priya
    assert "83" not in priya and "L4" not in priya  # no pay, no level


def test_unknown_and_ambiguous_names(conn):
    alex = get_user(conn, "E1001")
    assert "No employee" in message(run_tool(conn, alex, "lookup_employee",
                                             {"employee": "Zaphod Beeblebrox"}))


def test_pto_access(conn):
    alex, marcus, priya_id = get_user(conn, "E1001"), get_user(conn, "E1003"), "Priya Shah"
    hannah, daniel = get_user(conn, "E1002"), get_user(conn, "E1005")
    assert "7.5 days" in rows(run_tool(conn, alex, "get_pto_balance", {"employee": "me"}))[0]
    # a manager sees a report, not a stranger; employees see no one else
    r = run_tool(conn, marcus, "get_pto_balance", {"employee": "Alex Rivera"})
    assert "7.5 days" in rows(r)[0] and r.source.access == "manager"
    assert "Not allowed" in message(run_tool(conn, marcus, "get_pto_balance",
                                             {"employee": priya_id}))
    assert "Not allowed" in message(run_tool(conn, hannah, "get_pto_balance",
                                             {"employee": priya_id}))
    r = run_tool(conn, daniel, "get_pto_balance", {"employee": priya_id})
    assert "18 days" in rows(r)[0] and r.source.access == "hr"


def test_indirect_reports_count(conn):
    assert reports_to(conn, "E1001", "E1003")  # direct
    assert reports_to(conn, "E1001", "E1007")  # Marcus reports to Ravi
    assert not reports_to(conn, "E1003", "E1001")


def test_salary_is_hr_only(conn):
    for eid in ("E1001", "E1003", "E1006"):
        user = get_user(conn, eid)
        assert "get_salary" not in [t["name"] for t in tools_for(user)]
        r = run_tool(conn, user, "get_salary", {"employee": "Priya Shah"})
        assert "Not allowed" in message(r) and "83" not in message(r)
    r = run_tool(conn, get_user(conn, "E1005"), "get_salary", {"employee": "Priya Shah"})
    text = " ".join(rows(r))
    assert "£83,951" in text and "L4" in text and r.source.access == "hr"


def test_bad_input_is_a_message_not_a_crash(conn):
    alex = get_user(conn, "E1001")
    assert "Bad input" in message(run_tool(conn, alex, "get_holidays", {"yr": 2026}))
    assert "Unknown tool" in message(run_tool(conn, alex, "drop_tables", {}))
    assert "month must" in message(run_tool(conn, alex, "get_holidays",
                                            {"year": 2026, "month": 13}))
