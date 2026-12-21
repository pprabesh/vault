"""Split documents into chunks for search.

We cut at `##` headings first, because a section is usually about one thing ("Carrying over
unused days"). A section longer than MAX_WORDS is split again between paragraphs, and the last
paragraph of one piece is repeated at the start of the next (the overlap), so an idea that
spans the cut is still found.

Every chunk keeps its document's access level, office and status. Search filters on those,
so the rules travel with the text.
"""

import re
from dataclasses import dataclass

from vault.docs import Document

MAX_WORDS = 300


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # e.g. "policy-pto#carrying-over-unused-days"
    doc_id: str
    title: str
    section: str
    access: str
    office: str
    status: str
    text: str  # the section text, as shown to Claude and in citations

    @property
    def embed_text(self) -> str:
        """What gets embedded: the text plus where it comes from.

        "Austin" or "London" in a title is often the only clue to which office a paragraph is
        about, so the title and heading are included.
        """
        return f"{self.title} > {self.section}\n\n{self.text}"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _split_sections(body: str) -> list[tuple[str, str]]:
    """(heading, text) pairs. Text before the first `##` goes under "Introduction"."""
    sections: list[tuple[str, list[str]]] = [("Introduction", [])]
    for line in body.splitlines():
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif line.startswith("# "):
            continue  # the document title; it is already in the chunk's metadata
        else:
            sections[-1][1].append(line)
    return [(h, "\n".join(lines).strip()) for h, lines in sections if "\n".join(lines).strip()]


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _pack(paragraphs: list[str], max_words: int) -> list[str]:
    """Group paragraphs into pieces of at most max_words, overlapping by one paragraph."""
    pieces: list[list[str]] = [[]]
    words = 0
    for para in paragraphs:
        n = len(para.split())
        if pieces[-1] and words + n > max_words:
            overlap = pieces[-1][-1]
            pieces.append([overlap])
            words = len(overlap.split())
        pieces[-1].append(para)
        words += n
    return ["\n\n".join(p) for p in pieces]


def chunk_document(doc: Document, max_words: int = MAX_WORDS) -> list[Chunk]:
    chunks = []
    for heading, text in _split_sections(doc.body):
        pieces = _pack(_paragraphs(text), max_words)
        for i, piece in enumerate(pieces):
            suffix = f"-{i + 1}" if len(pieces) > 1 else ""
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}#{_slug(heading)}{suffix}",
                doc_id=doc.doc_id, title=doc.title, section=heading,
                access=doc.access, office=doc.office, status=doc.status, text=piece,
            ))
    return chunks


def chunk_all(docs: list[Document], max_words: int = MAX_WORDS) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, max_words)]
