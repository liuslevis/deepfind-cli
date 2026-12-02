from unittest.mock import MagicMock, patch

from deepfind.rag.indexer import EMBEDDING_BATCH_SIZE, Indexer, _parsed_dir


def test_parsed_dir_strips_suffix():
    assert _parsed_dir("pdf/a/report.pdf") == "pdf/a/report"
    assert _parsed_dir("media/x/lesson.mp4") == "media/x/lesson"


def test_parsed_dir_multidot():
    assert _parsed_dir("pdf/company.report.v2.pdf") == "pdf/company.report.v2"


def test_replace_source_embeds_and_upserts_in_bounded_batches():
    indexer = Indexer.__new__(Indexer)
    indexer.client = MagicMock()
    indexer.collection = "test"
    indexer.ensure_collection = MagicMock()
    chunks = [MagicMock() for _ in range(EMBEDDING_BATCH_SIZE * 2 + 3)]

    with patch.object(
        indexer,
        "_embed_points",
        side_effect=lambda batch: [object() for _ in batch],
    ) as embed_points:
        count = indexer.replace_source("media/test.m4a", chunks)

    assert count == len(chunks)
    assert [len(call.args[0]) for call in embed_points.call_args_list] == [
        EMBEDDING_BATCH_SIZE,
        EMBEDDING_BATCH_SIZE,
        3,
    ]
    assert indexer.client.upsert.call_count == 3
