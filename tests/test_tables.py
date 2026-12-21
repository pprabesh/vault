import csv
from collections import Counter
from datetime import date

from vault.config import TABLES_DIR
from vault.docs import load_all


def test_build_is_deterministic(gen):
    assert gen.build() == gen.build()


def test_csv_files_match_generator(tables):
    """The committed CSVs must be what `make data` produces."""
    for name, rows in tables.items():
        with open(TABLES_DIR / f"{name}.csv", newline="", encoding="utf-8") as f:
            on_disk = list(csv.DictReader(f))
        assert on_disk == [{k: str(v) for k, v in r.items()} for r in rows], name


def test_ids_unique_and_managers_exist(tables):
    ids = [e["id"] for e in tables["employees"]]
    assert len(ids) == len(set(ids)) == 200
    for e in tables["employees"]:
        assert e["manager_id"] == "" or e["manager_id"] in ids


def test_personas_fixed(tables):
    emp = {e["id"]: e for e in tables["employees"]}
    sal = {s["employee_id"]: s for s in tables["salaries"]}
    assert emp["E1004"]["name"] == "Priya Shah" and sal["E1004"]["base"] == 83_951
    assert emp["E1001"]["manager_id"] == "E1003"
    assert emp["E1005"]["app_role"] == "hr"


def test_salaries_inside_bands(gen, tables):
    for s in tables["salaries"]:
        lo, hi = gen.BANDS[s["currency"]][s["level"]]
        assert lo <= s["base"] <= hi, s


def test_holidays_are_weekdays_with_expected_counts(tables):
    counts = Counter()
    for h in tables["holidays"]:
        d = date.fromisoformat(h["date"])
        assert d.weekday() < 5, h
        counts[(h["office"], d.year)] += 1
    assert counts == {("austin", 2026): 9, ("austin", 2027): 9,
                      ("london", 2026): 8, ("london", 2027): 8}


def test_salary_band_document_matches_data(gen):
    doc = next(d for d in load_all() if d.doc_id == "hr-salary-bands")
    for levels in gen.BANDS.values():
        for level, (lo, hi) in levels.items():
            pct = round(gen.BONUS_TARGET[level] * 100)
            assert f"| {level} | {lo:,} | {hi:,} | {pct}% |" in doc.body, level
