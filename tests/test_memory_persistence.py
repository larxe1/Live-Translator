"""Unit tests for SQLite WAL persistence of ChapterMemoryStore."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3

from server.translator.memory import ChapterMemoryStore


def test_memory_store_defaults_to_in_memory_without_db_file(tmp_path: Path) -> None:
    mem = ChapterMemoryStore()
    assert mem.db_path is None
    mem.set_glossary("ch1", {"藍星": "Ranshin"}, series_id="ser1")
    mem.record_page("ch1", [("行くぞ", "Let's move.")], series_id="ser1")
    assert list(tmp_path.iterdir()) == []


def test_memory_store_sqlite_wal_persists_glossaries_and_bounded_context(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"
    mem1 = ChapterMemoryStore(max_recent=3, db_path=db_path)

    with closing(sqlite3.connect(db_path)) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert str(mode).lower() == "wal"

    mem1.set_glossary("ch1", {"藍星": "Ranshin"}, series_id="ser-a")
    mem1.set_glossary("ch2", {"夢幻団": "Phantom Troupe"})
    mem1.record_page("ch1", [("台詞1", "Line 1"), ("台詞2", "Line 2")], series_id="ser-a")
    mem1.record_page("ch1", [("台詞3", "Line 3")], series_id="ser-a")
    mem1.record_page("ch2", [("台詞4", "Line 4")], series_id="ser-a")

    # Reload from disk into a fresh ChapterMemoryStore instance
    mem2 = ChapterMemoryStore(max_recent=3, db_path=db_path)
    assert mem2.get_glossary("ch1", series_id="ser-a") == {"藍星": "Ranshin"}
    assert mem2.get_glossary("ch2", series_id="ser-a") == {
        "藍星": "Ranshin",
        "夢幻団": "Phantom Troupe",
    }

    # Bounded to max_recent=3 across series pages
    assert mem2.get_context("ch2", series_id="ser-a") == [
        ("台詞2", "Line 2"),
        ("台詞3", "Line 3"),
        ("台詞4", "Line 4"),
    ]
    formatted = mem2.get_formatted_context("ch2", series_id="ser-a", max_pairs=3)
    assert "- 台詞2 -> Line 2" in formatted
    assert "- 台詞3 -> Line 3" in formatted
    assert "- 台詞4 -> Line 4" in formatted
    assert "Line 1" not in formatted


def test_memory_store_sqlite_syncs_clear_and_enforces_clean_pair_on_load_and_write(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "memory_clean.db"
    mem1 = ChapterMemoryStore(max_recent=10, db_path=db_path)

    mem1.set_glossary("ch1", {"藍星": "Ranshin"}, series_id="ser-clean")
    # Write mix of valid English and CJK/Romaji/Spanish pairs
    mem1.record_page(
        "ch1",
        [
            ("夢幻団", "夢幻団"),
            ("ちょっと待って", "Chotto matte!"),
            ("待ってくれ", "Por favor, espera aquí."),
            ("進め！", "Move out!"),
        ],
        series_id="ser-clean",
    )
    assert mem1.get_context("ch1", series_id="ser-clean") == [("進め！", "Move out!")]

    # Directly inject contaminated pairs into SQLite DB to verify load-time sanitization
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "INSERT INTO context_pages (scope, scope_id, chapter_id, pairs_json) VALUES (?, ?, ?, ?)",
            (
                "series",
                "ser-clean",
                "ch0",
                json.dumps([["敵だ", "是敌人"], ["行くぞ", "Let's go!"]]),
            ),
        )
        conn.execute(
            "INSERT INTO context_pages (scope, scope_id, chapter_id, pairs_json) VALUES (?, ?, ?, ?)",
            (
                "chapter",
                "ch0",
                "ch0",
                json.dumps([["待って", "¿Qué estás haciendo?"]]),
            ),
        )
        conn.commit()

    mem2 = ChapterMemoryStore(max_recent=10, db_path=db_path)
    assert mem2.get_context("ch1", series_id="ser-clean") == [
        ("行くぞ", "Let's go!"),
        ("進め！", "Move out!"),
    ]
    assert mem2.get_context("ch0") == []

    # clear() syncs deletion to SQLite while preserving glossaries across restarts
    mem2.clear("ch1", series_id="ser-clean")
    mem3 = ChapterMemoryStore(max_recent=10, db_path=db_path)
    assert mem3.get_context("ch1", series_id="ser-clean") == []
    assert mem3.get_glossary("ch1", series_id="ser-clean") == {"藍星": "Ranshin"}
