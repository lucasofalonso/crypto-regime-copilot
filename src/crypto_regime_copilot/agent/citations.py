"""
Turn the [chunk_id] citations of the LLM into numbers, with the list of sources.

A chunk_id such as drawdown_30d:pitfalls is precise but hard to read. The code
numbers the citations in the order they appear and adds, inside the message,
the note, the section and the start of each cited chunk. The sources come from
the search_kb results of the same answer, so each message keeps its own.
"""

import re
from typing import Any

# Text in square brackets that is not a markdown link
CITATION = re.compile(r"\s?\[([^\[\]]+)\](?!\()")
SOURCES_HEADER = "<details><summary>Sources</summary>"
EXCERPT_LENGTH = 160


def list_chunks(call_log: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Every chunk that search_kb returned in this answer, by chunk_id."""
    return {
        chunk["chunk_id"]: chunk
        for entry in call_log
        if entry["tool"] == "search_kb"
        for chunk in entry["result"].get("chunks", [])
    }


def number_citations(text: str, chunks: dict[str, Any]) -> tuple[str, list[str], list[str]]:
    """
    Replace each [chunk_id] with its number, in the order of first appearance.

    A bracket may hold several ids, separated by commas or semicolons. An id
    that search_kb did not return is removed from the text: it points to
    nothing the reader can check.

    Args:
        text: Answer of the LLM.
        chunks: Chunks of the answer, from list_chunks.

    Returns:
        The text with numbers, the cited chunk_ids in the order of their
        numbers, and the removed citations.
    """
    cited, removed = [], []

    def replace(match: re.Match) -> str:
        numbers = []
        for chunk_id in (part.strip() for part in re.split(r"[;,]", match.group(1))):
            if chunk_id not in chunks:
                removed.append(chunk_id)
                continue
            if chunk_id not in cited:
                cited.append(chunk_id)
            numbers.append(str(cited.index(chunk_id) + 1))
        if not numbers:
            return ""
        # Keeps the space before the bracket, if there was one
        return f"{match.group(0)[: match.start(1) - match.start(0) - 1]}[{', '.join(numbers)}]"

    return CITATION.sub(replace, text), cited, removed


def shorten(text: str, length: int = EXCERPT_LENGTH) -> str:
    """The start of a text on one line, cut at a space."""
    line = " ".join(text.split())
    if len(line) <= length:
        return line

    return line[:length].rsplit(" ", 1)[0] + "…"


def format_sources(cited: list[str], chunks: dict[str, Any]) -> str:
    """The folded list of sources: number, note, section and the start of the chunk."""
    if not cited:
        return ""
    lines = [
        f"[{number}] {chunks[chunk_id]['source']} — {chunks[chunk_id]['section']} — \"{shorten(chunks[chunk_id]['text'])}\""
        for number, chunk_id in enumerate(cited, start=1)
    ]
    # Blank lines around the list, so that the markdown inside the HTML block is read
    return "\n\n".join([SOURCES_HEADER, *lines, "</details>"])


def cite_sources(text: str, call_log: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """
    Number the citations of an answer and add its sources at the end.

    Returns:
        The answer to show, and the removed citations.
    """
    chunks = list_chunks(call_log)
    numbered, cited, removed = number_citations(text, chunks)
    sources = format_sources(cited, chunks)

    return (f"{numbered.rstrip()}\n\n{sources}" if sources else numbered), removed


def split_sources(answer: str) -> tuple[str, str]:
    """Separate the text of an answer from its list of sources."""
    body, _, sources = answer.partition(SOURCES_HEADER)

    return body.rstrip(), sources
