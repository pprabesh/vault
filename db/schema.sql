-- Halcyon Robotics HR tables. Loaded by `make db-load` from data/tables/*.csv.
-- Document chunks and vectors are added in step 2; row-level security in step 7.

CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS pto_balances, salaries, salary_bands, holidays, employees CASCADE;

CREATE TABLE employees (
    id          text PRIMARY KEY,
    name        text NOT NULL,
    title       text NOT NULL,
    department  text NOT NULL,
    office      text NOT NULL CHECK (office IN ('austin', 'london')),
    level       text NOT NULL,
    manager_id  text REFERENCES employees (id) DEFERRABLE INITIALLY DEFERRED,
    start_date  date NOT NULL,
    app_role    text NOT NULL CHECK (app_role IN ('employee', 'manager', 'hr'))
);

CREATE TABLE salaries (
    employee_id text PRIMARY KEY REFERENCES employees (id),
    base        integer NOT NULL,
    bonus       integer NOT NULL,
    level       text NOT NULL,
    currency    text NOT NULL CHECK (currency IN ('USD', 'GBP'))
);

CREATE TABLE pto_balances (
    employee_id text PRIMARY KEY REFERENCES employees (id),
    days_left   numeric(4, 1) NOT NULL
);

CREATE TABLE holidays (
    office text NOT NULL CHECK (office IN ('austin', 'london')),
    date   date NOT NULL,
    name   text NOT NULL,
    note   text NOT NULL DEFAULT '',
    PRIMARY KEY (office, date)
);

CREATE TABLE salary_bands (
    currency         text NOT NULL,
    level            text NOT NULL,
    min_base         integer NOT NULL,
    max_base         integer NOT NULL,
    bonus_target_pct integer NOT NULL,
    PRIMARY KEY (currency, level)
);
