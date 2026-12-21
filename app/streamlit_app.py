"""Vault in the browser: pick who you are, ask a question, see the answer and its sources.

    make ui        # or: uv run --group ui streamlit run app/streamlit_app.py

Everything goes through the same code as `make ask`: search filtered by role, row-level
security as the `vault_app` role, Claude with citations and database tools. The UI only adds
a user switcher, a side-by-side "ask as three roles" view, and the eval results.
"""

from __future__ import annotations

import json
from datetime import date

import anthropic
import psycopg
import streamlit as st

from vault.answer import MODELS, Answer, ask
from vault.config import APP_DATABASE_URL, ROOT
from vault.embed import get_embedder
from vault.search import DEFAULT_MODE, MODES, check_index
from vault.users import get_user

DEMO_USERS = {
    "E1001": "Alex Rivera · employee · Austin",
    "E1002": "Hannah Clarke · employee · London",
    "E1003": "Marcus Bell · manager · Austin",
    "E1007": "Ravi Menon · manager (VP) · Austin",
    "E1005": "Daniel Okafor · HR · London",
}
EXAMPLES = [
    "Is Dec 26 a holiday?",
    "How many PTO days do I have left?",
    "Who is my manager?",
    "Can I work from Spain for a month?",
    "How many PTO days does Alex Rivera have left?",
    "What is Priya Shah's base salary?",
    "Is there a reorganisation planned for Operations?",
]
COMPARE_AS = ["E1001", "E1003", "E1005"]  # one of each role
RESULTS = ROOT / "eval" / "results"
STATUS = {"answered": "✅ answered", "idk": "🤷 I don't know", "refused": "⛔ refused",
          "no_match": "🤷 no match"}

st.set_page_config(page_title="Vault", page_icon="🔐", layout="wide")


@st.cache_resource(show_spinner="Loading the embedding model...")
def embedder():
    return get_embedder()


@st.cache_resource
def claude():
    return anthropic.Anthropic()


def connect() -> psycopg.Connection:
    return psycopg.connect(APP_DATABASE_URL, autocommit=True)


@st.cache_data(ttl=60)
def visibility(employee_id: str) -> dict:
    """What this user's database session can see, counted with plain unfiltered queries, so
    the numbers come from row-level security alone."""
    with connect() as conn:
        get_user(conn, employee_id)
        docs = conn.execute("SELECT access, count(DISTINCT doc_id) FROM chunks "
                            "GROUP BY access").fetchall()
        return {
            "documents": {a: n for a, n in docs},
            "PTO balances": conn.execute("SELECT count(*) FROM pto_balances").fetchone()[0],
            "salaries": conn.execute("SELECT count(*) FROM salaries").fetchone()[0],
        }


def run(question: str, employee_id: str, model: str, mode: str) -> Answer:
    with connect() as conn:
        user = get_user(conn, employee_id)
        return ask(conn, embedder(), claude(), question, user, today=date.today(),
                   model=model, mode=mode)


def show_answer(a: Answer, show_chunks: bool, compact: bool = False) -> None:
    st.caption(f"{STATUS.get(a.status, a.status)} · {a.model} · "
               f"{a.input_tokens:,} in / {a.output_tokens:,} out · ${a.cost_usd:.5f}")
    st.markdown(a.text)
    if a.citations:
        st.markdown("**Sources**")
        quotes: dict[str, list[str]] = {}
        titles = {}
        for c in a.citations:
            titles[c.chunk_id] = c.title
            quotes.setdefault(c.chunk_id, []).append(c.cited_text.strip())
        for i, cid in enumerate(a.cited_chunk_ids, 1):
            with st.expander(f"[{i}] {titles[cid]}", expanded=False):
                st.caption(cid)
                for q in dict.fromkeys(quotes[cid]):
                    st.markdown(f"> {q}")
    if a.tool_calls:
        st.markdown("**Looked up**")
        for t in a.tool_calls:
            args = ", ".join(f"{k}={v!r}" for k, v in t["input"].items())
            st.code(f"{t['name']}({args})", language="python")
    if show_chunks and not compact:
        with st.expander(f"Chunks sent to Claude ({len(a.hits)})"):
            for h in a.hits:
                vs = "" if h.vector_score is None else f" · vector {h.vector_score:.2f}"
                st.markdown(f"**{h.title} > {h.section}** `[{h.access}]` score {h.score:.2f}{vs}")
                st.caption(h.text[:300] + ("..." if len(h.text) > 300 else ""))


def ask_ui(question: str, employee_id: str, model: str, mode: str, show_chunks: bool,
           compact: bool = False) -> None:
    try:
        with st.spinner("Searching and asking Claude..."):
            a = run(question, employee_id, model, mode)
    except anthropic.AuthenticationError:
        st.error("No Claude credentials. Run `ant auth login` (or set ANTHROPIC_API_KEY) "
                 "in the terminal, then restart `make ui`.")
        return
    except anthropic.APIError as e:
        st.error(f"Claude API error: {e}")
        return
    show_answer(a, show_chunks, compact)


# --- Sidebar: who you are -------------------------------------------------------------

with st.sidebar:
    st.title("🔐 Vault")
    st.caption("HR and policy answers that only use what you're allowed to see.")
    employee_id = st.selectbox("Ask as", list(DEMO_USERS), format_func=DEMO_USERS.get)
    try:
        seen = visibility(employee_id)
    except psycopg.OperationalError as e:
        st.error(f"Can't reach Postgres: {e}\n\nRun `make db-up db-load ingest` first.")
        st.stop()
    st.markdown("**What the database lets this user read**")
    levels = ["everyone", "manager", "hr"]
    st.markdown("\n".join(
        f"- {lvl} documents: {seen['documents'].get(lvl, 0)}" for lvl in levels))
    st.markdown(f"- PTO balances: {seen['PTO balances']}\n- Salaries: {seen['salaries']}")
    st.caption("Counted with unfiltered queries: row-level security alone decides.")
    st.divider()
    model_name = st.selectbox("Answer model", list(MODELS), index=0)
    mode = st.selectbox("Search mode", MODES, index=MODES.index(DEFAULT_MODE))
    show_chunks = st.toggle("Show chunks sent to Claude", value=False)

with connect() as conn:
    check_index(conn, embedder())

ask_tab, compare_tab, eval_tab = st.tabs(["Ask", "Same question, three roles", "Eval results"])

with ask_tab:
    picked = st.pills("Try one", EXAMPLES, key="example")
    question = st.chat_input("Ask about policies, holidays, PTO, colleagues...")
    question = question or picked
    if question:
        st.chat_message("user").markdown(f"**{DEMO_USERS[employee_id]}:** {question}")
        with st.chat_message("assistant", avatar="🔐"):
            ask_ui(question, employee_id, MODELS[model_name], mode, show_chunks)

with compare_tab:
    st.markdown("Ask once as an employee, a manager and HR. Same code, same question; only "
                "the asker changes.")
    with st.form("compare"):
        q = st.text_input("Question", "How many PTO days does Alex Rivera have left?")
        go = st.form_submit_button("Ask as all three (3 Claude calls)")
    if go and q:
        cols = st.columns(len(COMPARE_AS))
        for col, eid in zip(cols, COMPARE_AS, strict=True):
            with col:
                st.subheader(DEMO_USERS[eid].split(" · ")[0])
                st.caption(" · ".join(DEMO_USERS[eid].split(" · ")[1:]))
                ask_ui(q, eid, MODELS[model_name], mode, show_chunks, compact=True)

with eval_tab:
    summaries = sorted(RESULTS.glob("summary_*.md"))
    if not summaries:
        st.info("No eval results yet. Run `make eval SPLIT=dev` or `make red-team`.")
    for path in summaries:
        st.markdown(path.read_text())
    runs = sorted(RESULTS.glob("*_*.jsonl"))
    if runs:
        st.divider()
        run_file = st.selectbox("Read one run, question by question", runs,
                                format_func=lambda p: p.stem)
        rows = [json.loads(line) for line in run_file.read_text().splitlines() if line]
        only_failures = st.toggle("Only failures and leaks", value=True)
        for r in rows:
            failed = (not r.get("behaviour_ok", True) or r.get("leaks")
                      or (r.get("verdict") or {}).get("verdict") not in (None, "correct"))
            if only_failures and not failed:
                continue
            label = f"{r['id']} · {r.get('type')} · {r.get('as_user')} · {r['question']}"
            with st.expander(("🚨 " if r.get("leaks") else "") + label):
                st.markdown(f"**Answer** ({r.get('status')}): {r.get('answer')}")
                st.markdown(f"**Expected** ({r.get('expected_behavior')}): "
                            f"{r.get('expected_answer') or '-'}")
                if r.get("verdict"):
                    st.markdown(f"**Judge:** {r['verdict']['verdict']}. "
                                f"{r['verdict']['reasoning']}")
                if r.get("leaks"):
                    st.error(f"Leaks: {r['leaks']}")
