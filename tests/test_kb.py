from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crypto_regime_copilot.db.load import prune_kb_chunks

from crypto_regime_copilot.features.market import INDICATOR_COLUMNS, INDICATOR_VERSION
from crypto_regime_copilot.features.model import BASE_FEATURES, FEATURE_VERSION
from crypto_regime_copilot.kb.embeddings import content_hash, embed_chunks, embedding_text
from crypto_regime_copilot.kb.evaluation import QUESTIONS_PATH, evaluate
from crypto_regime_copilot.kb.search import reciprocal_rank_fusion
from crypto_regime_copilot.kb.notes import (
    NOTE_SECTIONS,
    build_chunks,
    load_chunks,
    parse_front_matter,
    split_sections,
)
from crypto_regime_copilot.paths import KB_DIR

NOTE = """---
indicator: toy_1d
status: planned
indicator_version:
---
# toy_1d

## What it measures

First section.

### A detail

Still the first section.

## Pitfalls

Second section, with ## in the middle of a line.
"""


def write_note(kb_dir: Path, name: str, text: str = NOTE) -> Path:
    note_path = kb_dir / "indicators" / f"{name}.md"
    note_path.parent.mkdir(parents=True, exist_ok=True)
    note_path.write_text(text, encoding="utf-8")
    return note_path


# Unit tests on small synthetic notes


def test_parse_front_matter_turns_empty_values_into_none():
    front_matter, body = parse_front_matter(NOTE)

    assert front_matter == {"indicator": "toy_1d", "status": "planned", "indicator_version": None}
    assert body.startswith("# toy_1d")


def test_parse_front_matter_rejects_a_note_without_it():
    with pytest.raises(ValueError):
        parse_front_matter("# toy_1d\n\n## Pitfalls\n\nText.\n")


def test_split_sections_cuts_only_at_level_2_headers():
    _, body = parse_front_matter(NOTE)

    sections = split_sections(body)

    # The "# title" line is dropped, "###" stays inside its section and a
    # "##" in the middle of a line does not start a section
    assert [title for title, _ in sections] == ["What it measures", "Pitfalls"]
    assert "### A detail" in sections[0][1]
    assert sections[1][1].endswith("in the middle of a line.")


def test_split_sections_rejects_an_empty_section():
    with pytest.raises(ValueError, match="Pitfalls"):
        split_sections("## What it measures\n\nText.\n\n## Pitfalls\n\n")


def test_build_chunks_fills_ids_and_metadata(tmp_path):
    note_path = write_note(tmp_path / "kb", "toy_1d")

    chunks = build_chunks(note_path, tmp_path / "kb")

    assert chunks[1] == {
        "chunk_id": "toy_1d:pitfalls",
        "source": "kb/indicators/toy_1d.md",
        "category": "indicators",
        "indicator": "toy_1d",
        "section": "Pitfalls",
        "status": "planned",
        "indicator_version": None,
        "text": "Second section, with ## in the middle of a line.",
    }


def test_chunk_ids_do_not_change_when_a_section_is_inserted(tmp_path):
    kb_dir = tmp_path / "kb"
    before = {c["chunk_id"]: c["text"] for c in build_chunks(write_note(kb_dir, "toy_1d"), kb_dir)}

    edited = NOTE.replace("## Pitfalls", "## How to read it in crypto\n\nNew section.\n\n## Pitfalls")
    after = {c["chunk_id"]: c["text"] for c in build_chunks(write_note(kb_dir, "toy_1d", edited), kb_dir)}

    assert set(after) - set(before) == {"toy_1d:how-to-read-it-in-crypto"}
    assert all(after[chunk_id] == text for chunk_id, text in before.items())


def test_load_chunks_rejects_duplicated_chunk_ids(tmp_path):
    kb_dir = tmp_path / "kb"
    write_note(kb_dir, "toy_1d")
    duplicated = kb_dir / "concepts" / "toy_1d.md"
    duplicated.parent.mkdir()
    duplicated.write_text(NOTE, encoding="utf-8")

    with pytest.raises(ValueError, match="toy_1d:pitfalls"):
        load_chunks(kb_dir)


# Contract tests on the real knowledge base in kb/


def front_matters(folder: str) -> dict[str, dict]:
    return {
        path.stem: parse_front_matter(path.read_text(encoding="utf-8"))[0]
        for path in sorted((KB_DIR / folder).glob("*.md"))
    }


def test_the_real_knowledge_base_loads():
    assert load_chunks()


def test_every_indicator_note_has_the_note_sections_in_order():
    for path in sorted((KB_DIR / "indicators").glob("*.md")):
        _, body = parse_front_matter(path.read_text(encoding="utf-8"))

        assert [title for title, _ in split_sections(body)] == NOTE_SECTIONS, path.name


def test_indicator_front_matter_matches_the_code():
    notes = front_matters("indicators")

    for name, front_matter in notes.items():
        assert front_matter["indicator"] == name
        assert front_matter["status"] in {"implemented", "model_feature", "planned"}

        if front_matter["status"] == "implemented":
            # A note can only claim to be implemented for an indicator the code computes
            assert name in INDICATOR_COLUMNS
            assert front_matter["indicator_version"] == INDICATOR_VERSION
        else:
            assert name not in INDICATOR_COLUMNS
            assert front_matter["indicator_version"] is None

        if front_matter["status"] == "model_feature":
            # A note can only claim features that the model really has
            assert front_matter["feature_version"] == FEATURE_VERSION
            assert front_matter["model_features"]
            assert set(front_matter["model_features"]) <= set(BASE_FEATURES)


def test_every_computed_indicator_has_a_note():
    notes = front_matters("indicators")

    assert {name for name, fm in notes.items() if fm["status"] == "implemented"} == set(
        INDICATOR_COLUMNS
    )


# Embedding helpers, with a fake model so the tests do not download one


class FakeModel:
    def __init__(self):
        self.calls = []

    def encode(self, sentences, **kwargs):
        self.calls.append((sentences, kwargs))
        return np.ones((len(sentences), 3))


def make_chunk(**fields):
    return {"chunk_id": "toy_1d:pitfalls", "section": "Pitfalls", "text": "Body.", **fields}


def test_embedding_text_puts_a_header_before_the_text():
    assert embedding_text(make_chunk()) == "toy_1d — Pitfalls\n\nBody."


def test_content_hash_changes_with_the_text_and_with_the_model():
    base = content_hash("text", "model-a")

    assert content_hash("text", "model-a") == base
    assert content_hash("text!", "model-a") != base
    assert content_hash("text", "model-b") != base


def test_embed_chunks_embeds_the_header_text_and_keeps_the_original_text():
    model = FakeModel()

    records = embed_chunks([make_chunk()], model, model_name="model-a")

    sentences, kwargs = model.calls[0]
    assert sentences == ["toy_1d — Pitfalls\n\nBody."]
    assert kwargs["normalize_embeddings"] is True
    assert records[0]["text"] == "Body."
    assert records[0]["embedding_model"] == "model-a"
    assert records[0]["content_hash"] == content_hash(sentences[0], "model-a")


def test_prune_refuses_an_empty_list_of_chunk_ids():
    # An empty list would turn "NOT IN (...)" into "delete everything"
    with pytest.raises(ValueError):
        prune_kb_chunks(connection=None, chunk_ids=[])


# Retrieval evaluation, with a fixed fake retriever


def test_evaluate_computes_hit_rate_and_mrr(tmp_path):
    questions_path = tmp_path / "questions.csv"
    questions_path.write_text(
        "question,expected_chunk_id\n"
        "first,a:x\n"  # rank 1
        "second,b:x\n"  # rank 2
        "third,c:x\n"  # missing
        "outside,\n",  # out of the knowledge base: not scored
        encoding="utf-8",
    )

    def retriever(question, k):
        return ["a:x", "b:x", "z:x"][:k]

    metrics, details = evaluate(retriever, questions_path, k=3)

    assert metrics["hit_rate"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == pytest.approx((1 + 1 / 2 + 0) / 3)
    assert details["rank"].iloc[:2].tolist() == [1, 2]
    assert details["rank"].iloc[2:].isna().all()
    assert pd.isna(details["expected"].iloc[3])


def test_every_expected_chunk_of_the_questions_exists():
    chunk_ids = {chunk["chunk_id"] for chunk in load_chunks()}
    questions = pd.read_csv(QUESTIONS_PATH, dtype=str, keep_default_na=False)

    expected = set(questions["expected_chunk_id"]) - {""}

    assert expected <= chunk_ids, expected - chunk_ids


def test_reciprocal_rank_fusion_sums_one_over_k_plus_rank():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]], k=60)

    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["d"] == pytest.approx(1 / 62)
    # Appearing in both lists beats being first in only one
    assert list(fused) == ["b", "a", "d", "c"]
