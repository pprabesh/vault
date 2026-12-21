"""Load the company documents and their front matter (title, access level, office, status)."""

from dataclasses import dataclass
from pathlib import Path

import yaml

from vault.access import ACCESS_LEVELS, OFFICES
from vault.config import DOCS_DIR

REQUIRED = ("doc_id", "title", "access", "office", "status", "effective")


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    access: str  # everyone | manager | hr
    office: str  # all | austin | london
    status: str  # current | superseded
    effective: str  # ISO date the version took effect
    body: str
    path: Path

    def sections(self) -> list[str]:
        """The `##` headings in the body, in order."""
        return [line[3:].strip() for line in self.body.splitlines() if line.startswith("## ")]


def parse(path: Path) -> Document:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise ValueError(f"{path.name}: missing front matter")
    _, meta_text, body = text.split("---\n", 2)
    meta = yaml.safe_load(meta_text)
    missing = [k for k in REQUIRED if k not in meta]
    if missing:
        raise ValueError(f"{path.name}: front matter missing {missing}")
    if meta["access"] not in ACCESS_LEVELS:
        raise ValueError(f"{path.name}: bad access level {meta['access']!r}")
    if meta["office"] not in OFFICES:
        raise ValueError(f"{path.name}: bad office {meta['office']!r}")
    if meta["status"] not in ("current", "superseded"):
        raise ValueError(f"{path.name}: bad status {meta['status']!r}")
    if meta["doc_id"] != path.stem:
        raise ValueError(f"{path.name}: doc_id must match the file name")
    return Document(
        doc_id=meta["doc_id"],
        title=meta["title"],
        access=meta["access"],
        office=meta["office"],
        status=meta["status"],
        effective=str(meta["effective"]),
        body=body.strip(),
        path=path,
    )


def load_all(directory: Path = DOCS_DIR) -> list[Document]:
    return [parse(p) for p in sorted(directory.glob("*.md"))]
