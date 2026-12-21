from vault.chunking import _pack, chunk_all, chunk_document
from vault.docs import load_all


def test_every_section_becomes_at_least_one_chunk():
    for doc in load_all():
        sections = {c.section for c in chunk_document(doc)}
        assert set(doc.sections()) <= sections, doc.doc_id


def test_chunk_ids_unique_and_metadata_copied():
    docs = {d.doc_id: d for d in load_all()}
    chunks = chunk_all(list(docs.values()))
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for c in chunks:
        d = docs[c.doc_id]
        assert (c.access, c.office, c.status, c.title) == (d.access, d.office, d.status, d.title)
        assert not c.text.startswith("# ")


def test_embed_text_carries_title_and_section():
    c = chunk_all(load_all())[0]
    assert c.embed_text.startswith(f"{c.title} > {c.section}")


def test_long_sections_split_with_overlap():
    paras = [f"para{i} " + "word " * 120 for i in range(5)]
    pieces = _pack(paras, max_words=300)
    assert len(pieces) > 1
    for a, b in zip(pieces, pieces[1:], strict=False):
        assert a.split("\n\n")[-1] == b.split("\n\n")[0]  # one paragraph of overlap
    assert all(f"para{i}" in "".join(pieces) for i in range(5))


def test_small_chunks_keep_whole_sections():
    doc = next(d for d in load_all() if d.doc_id == "policy-expenses")
    meals = [c for c in chunk_document(doc) if c.section == "Meals"]
    assert len(meals) == 1 and "75 pounds" in meals[0].text
