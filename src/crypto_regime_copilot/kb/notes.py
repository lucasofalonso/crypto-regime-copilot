import re
from pathlib import Path
from typing import Any

import yaml

from crypto_regime_copilot.paths import KB_DIR

# Every indicator note has these level-2 sections, in this order. Each section
# becomes one chunk, so fixed sections give self-contained, comparable chunks.
NOTE_SECTIONS = [
    "What it measures",
    "How it is computed in this project",
    "How to read it in crypto",
    "Pitfalls",
]

FRONT_MATTER_PATTERN = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.DOTALL)
SECTION_PATTERN = re.compile(r"^## ", re.MULTILINE)


def parse_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """
    Split a note into its YAML front matter and its markdown body.

    Args:
        text: Content of a note, starting with a front matter block
            delimited by "---" lines.

    Returns:
        The front matter as a dictionary, where empty values are None,
        and the markdown body after the closing "---".

    Raises:
        ValueError: If the note does not start with a front matter block.
    """
    match = FRONT_MATTER_PATTERN.match(text)

    if match is None:
        raise ValueError("Note does not start with a front matter block")

    front_matter = yaml.safe_load(match.group(1)) or {}

    return front_matter, match.group(2)


def split_sections(body: str) -> list[tuple[str, str]]:
    """
    Split a markdown body into its level-2 sections.

    The body is cut at every line that starts with "## ". Text before the
    first section, such as the "# title" line, is dropped. Deeper headers
    ("### ") stay inside their section.

    Args:
        body: Markdown body of a note, without front matter.

    Returns:
        One (title, text) pair per section, in order, with the text stripped
        and without the header line.

    Raises:
        ValueError: If a section has no text.
    """
    sections = []

    for part in SECTION_PATTERN.split(body)[1:]:
        title, _, text = part.partition("\n")
        title, text = title.strip(), text.strip()

        if not text:
            raise ValueError(f"Section {title!r} has no text")

        sections.append((title, text))

    return sections


def slugify(title: str) -> str:
    """
    Turn a section title into a lowercase, hyphen-separated identifier.

    Args:
        title: Section title, such as "How to read it in crypto".

    Returns:
        The identifier, such as "how-to-read-it-in-crypto".
    """
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def build_chunks(note_path: Path, kb_dir: Path = KB_DIR) -> list[dict[str, Any]]:
    """
    Turn one note into one chunk per level-2 section.

    The chunk_id combines the note name and the section title, such as
    "drawdown_30d:pitfalls". It is derived from the content rather than from
    a position or a counter, so adding a section does not change the ids of
    the others, and a reload can update each chunk in place.

    Args:
        note_path: Path of the markdown note.
        kb_dir: Root folder of the knowledge base, used to build the
            relative source path and the category.

    Returns:
        One dictionary per section with chunk_id, source, category,
        indicator, section, status, indicator_version and text. Notes
        without an indicator, such as concept notes, have None in the
        indicator, status and indicator_version fields.

    Raises:
        ValueError: If the note has no front matter or an empty section.
    """
    try:
        front_matter, body = parse_front_matter(note_path.read_text(encoding="utf-8"))
        sections = split_sections(body)
    except ValueError as error:
        raise ValueError(f"{note_path}: {error}") from error

    return [
        {
            "chunk_id": f"{note_path.stem}:{slugify(title)}",
            "source": note_path.relative_to(kb_dir.parent).as_posix(),
            "category": note_path.parent.name,
            "indicator": front_matter.get("indicator"),
            "section": title,
            "status": front_matter.get("status"),
            "indicator_version": front_matter.get("indicator_version"),
            "text": text,
        }
        for title, text in sections
    ]


def load_chunks(kb_dir: Path = KB_DIR) -> list[dict[str, Any]]:
    """
    Load every note of the knowledge base as section-level chunks.

    Args:
        kb_dir: Root folder of the knowledge base. Notes are the .md files
            in its subfolders, such as indicators/ and concepts/.

    Returns:
        The chunks of all notes, in path order.

    Raises:
        ValueError: If a note is malformed or two chunks share a chunk_id.
    """
    chunks = []

    for note_path in sorted(kb_dir.glob("*/*.md")):
        chunks += build_chunks(note_path, kb_dir)

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    duplicates = sorted({chunk_id for chunk_id in chunk_ids if chunk_ids.count(chunk_id) > 1})

    if duplicates:
        raise ValueError(f"Duplicated chunk ids: {duplicates}")

    return chunks
