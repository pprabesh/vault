from collections import Counter

from vault.access import can_read, office_matches
from vault.docs import load_all


def test_all_documents_parse_with_sections():
    docs = load_all()
    assert len(docs) >= 20
    for d in docs:
        assert d.body.startswith("# "), d.doc_id
        assert d.sections(), d.doc_id


def test_every_access_level_is_used():
    counts = Counter(d.access for d in load_all())
    assert set(counts) == {"everyone", "manager", "hr"}


def test_one_superseded_policy_points_to_its_replacement():
    old = [d for d in load_all() if d.status == "superseded"]
    assert [d.doc_id for d in old] == ["policy-remote-work-2024"]


def test_can_read():
    assert can_read("employee", "everyone")
    assert not can_read("employee", "manager")
    assert not can_read("employee", "hr")
    assert can_read("manager", "manager") and not can_read("manager", "hr")
    assert all(can_read("hr", a) for a in ("everyone", "manager", "hr"))


def test_office_matches():
    assert office_matches("austin", "all")
    assert office_matches("london", "london")
    assert not office_matches("austin", "london")
