"""Turn Markdown documents into chunks, one per section.

Splitting on headings keeps each answer and each table in one piece. The document
title and heading are added to the text that gets searched, because a section such as
"Error codes" means nothing without the product it belongs to.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

MAX_WORDS = 280  # keeps a chunk inside the models' 512-token limit


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    heading: str
    text: str
    doc_type: str
    updated: str

    @property
    def search_text(self) -> str:
        return f"{self.title}: {self.heading}\n{self.text}"

    @property
    def section_id(self) -> str:
        """The id without the part number that long sections get."""
        return self.id.split("~")[0]


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def split_long(text: str, max_words: int = MAX_WORDS) -> list[str]:
    """Split at blank lines, so paragraphs and tables stay whole."""
    parts: list[str] = []
    current: list[str] = []
    words = 0
    for block in re.split(r"\n\s*\n", text.strip()):
        size = len(block.split())
        if current and words + size > max_words:
            parts.append("\n\n".join(current))
            current, words = [], 0
        current.append(block)
        words += size
    if current:
        parts.append("\n\n".join(current))
    return parts


def chunk_document(doc_id: str, raw: str) -> list[Chunk]:
    match = re.match(r"---\n(.*?)\n---\n(.*)", raw, re.DOTALL)
    if not match:
        raise ValueError(f"{doc_id}: missing front matter")
    meta = yaml.safe_load(match.group(1))
    # Replaced policies stay on disk for the record but must never be searched.
    if meta.get("status") != "current":
        return []

    chunks: list[Chunk] = []
    for section in re.split(r"^## ", match.group(2), flags=re.MULTILINE)[1:]:
        heading, _, body = section.partition("\n")
        heading = heading.strip()
        parts = split_long(body)
        for number, part in enumerate(parts, start=1):
            suffix = f"~{number}" if len(parts) > 1 else ""
            chunks.append(
                Chunk(
                    id=f"{doc_id}#{slugify(heading)}{suffix}",
                    doc_id=doc_id,
                    title=meta["title"],
                    heading=heading,
                    text=part,
                    doc_type=meta["type"],
                    updated=str(meta["updated"]),
                )
            )
    return chunks


def load_chunks(docs_dir: Path) -> list[Chunk]:
    chunks = [
        chunk
        for path in sorted(docs_dir.glob("*.md"))
        for chunk in chunk_document(path.stem, path.read_text(encoding="utf-8"))
    ]
    ids = [chunk.id for chunk in chunks]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"Two sections share an id: {sorted(duplicates)}")
    if not chunks:
        raise ValueError(f"No current documents found in {docs_dir}")
    return chunks
