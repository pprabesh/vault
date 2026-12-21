"""Generate Halcyon Robotics' HR tables as CSV files in data/tables/.

Everything is made up. A fixed random seed means the same files come out every time, so the
eval questions can have exact answers. A few people (the personas) are written by hand: they
are the demo users and the subjects of eval questions, so their numbers never change.

Run with: make data
"""

import csv
import random
from datetime import date, timedelta
from pathlib import Path

from faker import Faker

OUT = Path(__file__).resolve().parent / "tables"
SEED = 42
N_EMPLOYEES = 200

# Salary bands by level: (min, max) base salary. The HR-only document hr-salary-bands.md
# states the same numbers, and a test checks that they agree.
BANDS = {
    "USD": {
        "L1": (70_000, 90_000),
        "L2": (85_000, 110_000),
        "L3": (105_000, 135_000),
        "L4": (130_000, 165_000),
        "L5": (160_000, 205_000),
        "L6": (195_000, 250_000),
        "L7": (240_000, 310_000),
    },
    "GBP": {
        "L1": (38_000, 48_000),
        "L2": (46_000, 60_000),
        "L3": (57_000, 74_000),
        "L4": (70_000, 90_000),
        "L5": (86_000, 112_000),
        "L6": (105_000, 138_000),
        "L7": (130_000, 170_000),
    },
}
# Target bonus as a share of base salary, by level.
BONUS_TARGET = {"L1": 0.0, "L2": 0.05, "L3": 0.08, "L4": 0.10, "L5": 0.12, "L6": 0.15, "L7": 0.20}
CURRENCY = {"austin": "USD", "london": "GBP"}

# Hand-written people. app_role is what they can see in Vault: employee, manager or hr.
PERSONAS = [
    dict(id="E1000", name="Ellen Park", title="Chief Executive Officer", department="Executive",
         office="austin", level="L7", manager_id="", start_date="2019-02-04",
         app_role="manager", base=298_640, pto=12.0),
    dict(id="E1001", name="Alex Rivera", title="Software Engineer", department="Engineering",
         office="austin", level="L3", manager_id="E1003", start_date="2023-03-13",
         app_role="employee", base=131_377, pto=7.5),
    dict(id="E1002", name="Hannah Clarke", title="Product Designer", department="Product",
         office="london", level="L3", manager_id="E1006", start_date="2022-09-05",
         app_role="employee", base=68_413, pto=11.0),
    dict(id="E1003", name="Marcus Bell", title="Engineering Manager", department="Engineering",
         office="austin", level="L5", manager_id="E1007", start_date="2021-06-21",
         app_role="manager", base=187_219, pto=14.0),
    dict(id="E1004", name="Priya Shah", title="Senior Data Scientist", department="Data",
         office="london", level="L4", manager_id="E1006", start_date="2021-11-01",
         app_role="employee", base=83_951, pto=18.0),
    dict(id="E1005", name="Daniel Okafor", title="HR Business Partner", department="People",
         office="london", level="L4", manager_id="E1008", start_date="2020-04-14",
         app_role="hr", base=76_288, pto=9.0),
    dict(id="E1006", name="Sofia Lindqvist", title="Head of Product and Data",
         department="Product", office="london", level="L6", manager_id="E1000",
         start_date="2020-01-13", app_role="manager", base=121_604, pto=16.5),
    dict(id="E1007", name="Ravi Menon", title="VP of Engineering", department="Engineering",
         office="austin", level="L7", manager_id="E1000", start_date="2019-08-19",
         app_role="manager", base=263_115, pto=10.0),
    dict(id="E1008", name="Joanna Ruiz", title="Head of People", department="People",
         office="austin", level="L6", manager_id="E1000", start_date="2019-05-06",
         app_role="hr", base=214_870, pto=13.0),
]

DEPARTMENTS = {
    "Engineering": ["Software Engineer", "Site Reliability Engineer", "QA Engineer",
                    "Robotics Engineer", "Firmware Engineer"],
    "Product": ["Product Manager", "Product Designer", "UX Researcher"],
    "Data": ["Data Scientist", "Data Engineer", "Analytics Engineer"],
    "Sales": ["Account Executive", "Sales Engineer", "Sales Development Rep"],
    "Marketing": ["Product Marketing Manager", "Content Marketer", "Growth Marketer"],
    "Operations": ["Operations Specialist", "Supply Chain Analyst", "Facilities Coordinator"],
    "Finance": ["Financial Analyst", "Accountant", "Payroll Specialist"],
    "People": ["Recruiter", "People Operations Specialist", "HR Generalist"],
}
# Relative team sizes, in the order of DEPARTMENTS.
DEPT_WEIGHTS = [5, 2, 2, 3, 2, 2, 1, 1]
# Department head for each department and office. Personas fill some of these.
DEPT_MANAGERS = {
    ("Engineering", "austin"): "E1003",
    ("Product", "london"): "E1006",
    ("Data", "london"): "E1006",
    ("People", "london"): "E1005",
    ("People", "austin"): "E1008",
}

# Office holidays. Dates are real UK bank holidays and common US company holidays.
# When a holiday falls on a weekend, the office closes on a substitute weekday instead.
HOLIDAYS = [
    # London 2026
    ("london", "2026-01-01", "New Year's Day", ""),
    ("london", "2026-04-03", "Good Friday", ""),
    ("london", "2026-04-06", "Easter Monday", ""),
    ("london", "2026-05-04", "Early May bank holiday", ""),
    ("london", "2026-05-25", "Spring bank holiday", ""),
    ("london", "2026-08-31", "Summer bank holiday", ""),
    ("london", "2026-12-25", "Christmas Day", ""),
    ("london", "2026-12-28", "Boxing Day (substitute day)",
     "Boxing Day, 26 December 2026, is a Saturday, "
     "so the bank holiday moves to Monday 28 December."),
    # London 2027
    ("london", "2027-01-01", "New Year's Day", ""),
    ("london", "2027-03-26", "Good Friday", ""),
    ("london", "2027-03-29", "Easter Monday", ""),
    ("london", "2027-05-03", "Early May bank holiday", ""),
    ("london", "2027-05-31", "Spring bank holiday", ""),
    ("london", "2027-08-30", "Summer bank holiday", ""),
    ("london", "2027-12-27", "Christmas Day (substitute day)",
     "Christmas Day, 25 December 2027, is a Saturday."),
    ("london", "2027-12-28", "Boxing Day (substitute day)",
     "Boxing Day, 26 December 2027, is a Sunday."),
    # Austin 2026
    ("austin", "2026-01-01", "New Year's Day", ""),
    ("austin", "2026-01-19", "Martin Luther King Jr. Day", ""),
    ("austin", "2026-05-25", "Memorial Day", ""),
    ("austin", "2026-07-03", "Independence Day (observed)",
     "Independence Day, 4 July 2026, is a Saturday."),
    ("austin", "2026-09-07", "Labor Day", ""),
    ("austin", "2026-11-26", "Thanksgiving Day", ""),
    ("austin", "2026-11-27", "Day after Thanksgiving", ""),
    ("austin", "2026-12-24", "Christmas Eve", ""),
    ("austin", "2026-12-25", "Christmas Day", ""),
    # Austin 2027
    ("austin", "2027-01-01", "New Year's Day", ""),
    ("austin", "2027-01-18", "Martin Luther King Jr. Day", ""),
    ("austin", "2027-05-31", "Memorial Day", ""),
    ("austin", "2027-07-05", "Independence Day (observed)",
     "Independence Day, 4 July 2027, is a Sunday."),
    ("austin", "2027-09-06", "Labor Day", ""),
    ("austin", "2027-11-25", "Thanksgiving Day", ""),
    ("austin", "2027-11-26", "Day after Thanksgiving", ""),
    ("austin", "2027-12-23", "Christmas Eve (observed)",
     "Christmas Day, 25 December 2027, is a Saturday, so both days move one day earlier."),
    ("austin", "2027-12-24", "Christmas Day (observed)",
     "Christmas Day, 25 December 2027, is a Saturday."),
]


def _bonus(level: str, base: int) -> int:
    return round(base * BONUS_TARGET[level])


def build() -> dict[str, list[dict]]:
    rng = random.Random(SEED)
    fakers = {"austin": Faker("en_US"), "london": Faker("en_GB")}
    for i, f in enumerate(fakers.values()):
        f.seed_instance(SEED + i)

    employees, salaries, pto = [], [], []
    used_names = {p["name"] for p in PERSONAS}

    for p in PERSONAS:
        employees.append({k: p[k] for k in ("id", "name", "title", "department", "office",
                                            "level", "manager_id", "start_date", "app_role")})
        currency = CURRENCY[p["office"]]
        salaries.append(dict(employee_id=p["id"], base=p["base"],
                             bonus=_bonus(p["level"], p["base"]),
                             level=p["level"], currency=currency))
        pto.append(dict(employee_id=p["id"], days_left=p["pto"]))

    managers = dict(DEPT_MANAGERS)
    next_id = 1100
    while len(employees) < N_EMPLOYEES:
        office = rng.choice(["austin", "austin", "london"])
        dept = rng.choices(list(DEPARTMENTS), weights=DEPT_WEIGHTS)[0]
        fake = fakers[office]
        name = fake.name()
        if name in used_names or "." in name.split()[0]:  # skip duplicates and "Dr."-style names
            continue
        used_names.add(name)
        emp_id = f"E{next_id}"
        next_id += 1

        if (dept, office) not in managers:
            # The first person in a team becomes its manager.
            level = rng.choice(["L5", "L6"])
            title = f"{dept} Manager"
            manager_id = "E1000"
            app_role = "hr" if dept == "People" else "manager"
            managers[(dept, office)] = emp_id
        else:
            level = rng.choices(["L1", "L2", "L3", "L4", "L5"], weights=[2, 4, 5, 4, 2])[0]
            title = rng.choice(DEPARTMENTS[dept])
            if level in ("L4", "L5"):
                title = f"Senior {title}"
            manager_id = managers[(dept, office)]
            app_role = "hr" if dept == "People" else "employee"

        start = date(2019, 1, 7) + timedelta(days=rng.randrange(0, 365 * 7))
        currency = CURRENCY[office]
        lo, hi = BANDS[currency][level]
        base = rng.randrange(lo, hi + 1)
        employees.append(dict(id=emp_id, name=name, title=title, department=dept, office=office,
                              level=level, manager_id=manager_id,
                              start_date=start.isoformat(), app_role=app_role))
        salaries.append(dict(employee_id=emp_id, base=base, bonus=_bonus(level, base),
                             level=level, currency=currency))
        pto.append(dict(employee_id=emp_id, days_left=rng.randrange(0, 51) / 2))

    holidays = [dict(office=o, date=d, name=n, note=note) for o, d, n, note in HOLIDAYS]
    bands = [dict(currency=c, level=lv, min_base=lo, max_base=hi,
                  bonus_target_pct=round(BONUS_TARGET[lv] * 100))
             for c, levels in BANDS.items() for lv, (lo, hi) in levels.items()]

    return {"employees": employees, "salaries": salaries, "pto_balances": pto,
            "holidays": holidays, "salary_bands": bands}


def write(tables: dict[str, list[dict]], out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    tables = build()
    write(tables)
    for name, rows in tables.items():
        print(f"{name}: {len(rows)} rows")
