"""The daily run must process only China Show and Surveillance.

Skipped means: no transcription (no ``bili_summary`` call, so no ASR), no PDF,
no SMTP — and, just as important, not "pending", because ``run.ps1`` retries
whatever ``verify_videos.py`` reports as pending.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bb_rules = _load("bb_rules", "skill/scripts/bb_rules.py")
run_batch = _load("run_batch_under_test", "skill/scripts/run_batch.py")
verify_videos = _load("verify_videos_under_test", "skill/scripts/verify_videos.py")


def test_allowed_shows_are_kept() -> None:
    for title in (
        "261203 Bloomberg｜The China Show",
        "261203 Bloomberg China Show P2",
        "261203 Bloomberg Surveillance",
        "261203 Bloomberg Surveilliance P1",
    ):
        assert bb_rules.skip_reason(title) == "", title


def test_every_other_program_is_skipped() -> None:
    for title in (
        "261203 Bloomberg｜The Asia Trade P1",
        "261109 Bloomberg Weekend",
        "261203 Bloomberg Balance of Power",
        "261125 Bloomberg Tech",
        "261127 Bloomberg Wall street week",
        "261203 Bloomberg Breif",
        "",
    ):
        assert bb_rules.skip_reason(title) == "Other program", title


def test_skipped_item_never_reaches_transcription_or_smtp() -> None:
    # toolset=None would raise on the first bili_summary call, so reaching the
    # skip branch is itself the assertion that no ASR work was started.
    for title in (
        "261203 Bloomberg｜The Asia Trade P1",
        "261130 Bloomberg This Weekend p2",
        "261203 Bloomberg Balance of Power",
    ):
        entry = run_batch.process(None, {"bvid": "BVTEST00001", "title": title}, dry_run=False)
        assert entry["status"] == "skipped"
        assert entry["skipped_reason"] == "Other program"
        assert entry["sent"] is False
        assert "pdf" not in entry


def test_dry_run_reports_skips_before_planning() -> None:
    entry = run_batch.process(
        None, {"bvid": "BVTEST00002", "title": "261203 Bloomberg Balance of Power"}, dry_run=True
    )
    assert entry["status"] == "skipped"


def test_a_kept_show_is_still_planned_in_a_dry_run(monkeypatch) -> None:
    # Point the runner at paths that do not exist so a real archive from a
    # previous day cannot turn this into "already_sent".
    monkeypatch.setattr(run_batch, "VIDEO_ROOT", Path("__no_such_video_root__"))
    monkeypatch.setattr(run_batch, "KINDLE_DIR", Path("__no_such_kindle_dir__"))
    entry = run_batch.process(
        None, {"bvid": "BVTEST00003", "title": "261203 Bloomberg｜The China Show"}, dry_run=True
    )
    assert entry["status"] == "would_process"


def test_verify_marks_skips_and_drops_them_from_pending(monkeypatch) -> None:
    # No temp dirs: inspect() only reads, so empty roots plus a fake title cache
    # are enough and keep the test independent of the filesystem.
    monkeypatch.setattr(verify_videos, "VIDEO_ROOT", Path("__no_such_video_root__"))
    monkeypatch.setattr(verify_videos, "KINDLE_DIR", Path("__no_such_kindle_dir__"))
    monkeypatch.setattr(
        verify_videos,
        "_cached_titles",
        lambda: {
            "BVSKIP00001": "261203 Bloomberg Balance of Power",
            "BVKEEP00002": "261203 Bloomberg｜The China Show",
        },
    )
    rows = verify_videos.inspect(["BVSKIP00001", "BVKEEP00002"])

    assert rows[0]["skipped"] == "Other program"
    assert rows[1]["skipped"] == ""
    # The skipped show has no summary and no archive: without the rule it would
    # be pending forever and every scheduled run would exit 4.
    assert [row["bvid"] for row in verify_videos.pending_rows(rows)] == ["BVKEEP00002"]

    table = verify_videos.to_markdown(rows)
    assert "| 跳过 | 跳过 |" in table
