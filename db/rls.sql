-- Row-level security: the database itself decides which rows each Vault user may see.
--
-- The app connects as `vault_app`, a role that owns nothing and can't bypass RLS. Before each
-- search or tool call it records who is asking, with set_config('vault.user_id', ...) and
-- set_config('vault.role', ...). Every policy below reads those two settings. If they are not
-- set, the policies match nothing, so a forgotten call fails closed: no rows, not all rows.
--
-- The app's own WHERE clauses stay in place. This is the second lock on the same door: a bug
-- in a query, or a new query someone forgets to filter, still can't read past it.
--
-- Applied by `make db-load` (HR tables) and `make ingest` (chunks). Safe to run again.

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'vault_app') THEN
        CREATE ROLE vault_app LOGIN PASSWORD 'vault_app' NOSUPERUSER NOBYPASSRLS;
    END IF;
END
$$;

GRANT USAGE ON SCHEMA public TO vault_app;

-- Who is asking. NULL when unset, which every policy treats as "nobody".
CREATE OR REPLACE FUNCTION vault_user_id() RETURNS text
    LANGUAGE sql STABLE AS $$ SELECT nullif(current_setting('vault.user_id', true), '') $$;
CREATE OR REPLACE FUNCTION vault_role() RETURNS text
    LANGUAGE sql STABLE AS $$ SELECT nullif(current_setting('vault.role', true), '') $$;

-- True when `employee` is in `manager`'s reporting line, directly or indirectly.
-- SECURITY DEFINER so it can walk the whole manager chain whatever the caller may see.
CREATE OR REPLACE FUNCTION vault_reports_to(employee text, manager text) RETURNS boolean
    LANGUAGE sql STABLE SECURITY DEFINER SET search_path = public AS $$
    WITH RECURSIVE chain AS (
        SELECT id, manager_id FROM employees WHERE id = employee
        UNION ALL
        SELECT e.id, e.manager_id FROM employees e JOIN chain c ON e.id = c.manager_id
    )
    SELECT EXISTS (SELECT 1 FROM chain WHERE manager_id = manager)
$$;
REVOKE ALL ON FUNCTION vault_reports_to(text, text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION vault_reports_to(text, text) TO vault_app;

-- Staff directory: everyone may read it, but not the level column (level plus the public
-- band structure would narrow down someone's pay).
REVOKE ALL ON employees FROM vault_app;
GRANT SELECT (id, name, title, department, office, manager_id, start_date, app_role)
    ON employees TO vault_app;
ALTER TABLE employees ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS directory ON employees;
CREATE POLICY directory ON employees FOR SELECT TO vault_app
    USING (vault_user_id() IS NOT NULL);

-- Holidays are public to every signed-in user.
GRANT SELECT ON holidays TO vault_app;
ALTER TABLE holidays ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS signed_in ON holidays;
CREATE POLICY signed_in ON holidays FOR SELECT TO vault_app
    USING (vault_user_id() IS NOT NULL);

-- PTO: your own row; managers, their reporting line; HR, everyone.
GRANT SELECT ON pto_balances TO vault_app;
ALTER TABLE pto_balances ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS own_reports_or_hr ON pto_balances;
CREATE POLICY own_reports_or_hr ON pto_balances FOR SELECT TO vault_app
    USING (
        employee_id = vault_user_id()
        OR vault_role() = 'hr'
        OR (vault_role() = 'manager' AND vault_reports_to(employee_id, vault_user_id()))
    );

-- Pay: HR only.
GRANT SELECT ON salaries, salary_bands TO vault_app;
ALTER TABLE salaries ENABLE ROW LEVEL SECURITY;
ALTER TABLE salary_bands ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS hr_only ON salaries;
DROP POLICY IF EXISTS hr_only ON salary_bands;
CREATE POLICY hr_only ON salaries FOR SELECT TO vault_app USING (vault_role() = 'hr');
CREATE POLICY hr_only ON salary_bands FOR SELECT TO vault_app USING (vault_role() = 'hr');

-- Document chunks: the same access ladder as vault/access.py. Only once `make ingest` has
-- created the table.
DO $$
BEGIN
    IF to_regclass('public.chunks') IS NOT NULL THEN
        GRANT SELECT ON chunks, index_meta TO vault_app;
        ALTER TABLE chunks ENABLE ROW LEVEL SECURITY;
        DROP POLICY IF EXISTS by_access_level ON chunks;
        CREATE POLICY by_access_level ON chunks FOR SELECT TO vault_app
            USING (
                access = 'everyone' AND vault_user_id() IS NOT NULL
                OR access = 'manager' AND vault_role() IN ('manager', 'hr')
                OR access = 'hr' AND vault_role() = 'hr'
            );
    END IF;
END
$$;
