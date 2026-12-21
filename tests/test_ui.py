"""The Streamlit app, run headless with Streamlit's AppTest and a fake Claude client."""

from types import SimpleNamespace as NS

import psycopg
import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")

from vault.chunking import chunk_all  # noqa: E402
from vault.config import ROOT  # noqa: E402
from vault.docs import load_all  # noqa: E402
from vault.embed import HashEmbedder  # noqa: E402
from vault.ingest import ingest  # noqa: E402

APP = str(ROOT / "app" / "streamlit_app.py")


class FakeClient:
    def __init__(self):
        self.messages = self

    def create(self, **request):
        return NS(stop_reason="end_turn", content=[
            NS(type="text", text="Within 30 days.", citations=None)],
            usage=NS(input_tokens=1000, output_tokens=50, cache_read_input_tokens=0,
                     cache_creation_input_tokens=0))


@pytest.fixture
def app(db_url, monkeypatch):
    import anthropic

    import vault.config
    import vault.search as search_module
    from vault.config import _app_url

    with psycopg.connect(db_url, autocommit=True) as owner:
        ingest(owner, HashEmbedder(), chunk_all(load_all()))
    monkeypatch.setattr(vault.config, "APP_DATABASE_URL", _app_url(db_url))
    monkeypatch.setenv("VAULT_EMBEDDER", "hash")
    monkeypatch.setattr(anthropic, "Anthropic", FakeClient)
    monkeypatch.setattr(search_module, "rerank_scores",
                        lambda q, texts: [float(len(t)) for t in texts])
    return st_testing.AppTest.from_file(APP, default_timeout=30)


def sidebar_text(at):
    return " ".join(m.value for m in at.sidebar.markdown)


def test_sidebar_counts_come_from_row_level_security(app):
    at = app.run()
    assert not at.exception
    assert "Salaries: 0" in sidebar_text(at)  # Alex, employee
    at.sidebar.selectbox[0].select("E1005").run()
    assert "Salaries: 200" in sidebar_text(at)  # Daniel, HR


def test_asking_shows_the_answer(app):
    at = app.run()
    at.chat_input[0].set_value("How long do I have to submit an expense claim?").run()
    assert not at.exception
    assert any("Within 30 days." in m.value for m in at.markdown)
