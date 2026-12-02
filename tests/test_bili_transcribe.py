from __future__ import annotations

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from subprocess import CompletedProcess
from unittest.mock import MagicMock, patch

import deepfind.asr as asr
import deepfind.bili_transcribe as bili_transcribe
from deepfind.bili_transcribe import (
    InvalidBiliIdError,
    ensure_segments,
    gpu_asr_slot,
    parse_bili_id,
    parse_bili_ref,
    parse_bili_resource_id,
    resolve_audio_root,
    transcribe_bili_audio,
)


class BiliTranscribeTests(unittest.TestCase):
    def test_concurrent_requests_transcribe_same_video_once(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            segment = root / "BV1cgPSzeEj5" / "seg_000.wav"
            segment.parent.mkdir(parents=True)
            segment.write_bytes(b"audio")
            transcription_started = Event()
            release_transcription = Event()

            def transcribe(*args: object, **kwargs: object) -> str:
                transcription_started.set()
                release_transcription.wait(timeout=2)
                return "shared transcript"

            with patch(
                "deepfind.bili_transcribe.ensure_segments",
                return_value=[segment],
            ) as ensure_mock:
                with patch(
                    "deepfind.bili_transcribe.transcribe_segments",
                    side_effect=transcribe,
                ) as transcribe_mock:
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        first = pool.submit(
                            transcribe_bili_audio,
                            "BV1cgPSzeEj5",
                            audio_dir=temp_dir,
                        )
                        self.assertTrue(transcription_started.wait(timeout=2))
                        second = pool.submit(
                            transcribe_bili_audio,
                            "BV1cgPSzeEj5",
                            audio_dir=temp_dir,
                        )
                        release_transcription.set()
                        futures = [first, second]
                        results = [future.result(timeout=5) for future in futures]

            self.assertEqual([result["transcript"] for result in results], ["shared transcript"] * 2)
            ensure_mock.assert_called_once()
            transcribe_mock.assert_called_once()

    def test_parse_bili_id_accepts_bvid(self) -> None:
        self.assertEqual(parse_bili_id("BV1cgPSzeEj5"), "BV1cgPSzeEj5")

    def test_parse_bili_id_extracts_from_url(self) -> None:
        url = "https://www.bilibili.com/video/BV1cgPSzeEj5?spm_id_from=333.1007.tianma.1-1-1.click"
        self.assertEqual(parse_bili_id(url), "BV1cgPSzeEj5")

    def test_parse_bili_ref_extracts_page_from_url(self) -> None:
        url = "https://www.bilibili.com/video/BV1cgPSzeEj5/?spm_id_from=x&p=31"
        ref = parse_bili_ref(url)
        self.assertEqual(ref.bvid, "BV1cgPSzeEj5")
        self.assertEqual(ref.page, 31)
        self.assertEqual(ref.resource_id, "BV1cgPSzeEj5_p31")
        self.assertEqual(parse_bili_resource_id(url), "BV1cgPSzeEj5_p31")

    def test_parse_bili_ref_rejects_invalid_page(self) -> None:
        with self.assertRaises(InvalidBiliIdError):
            parse_bili_ref("https://www.bilibili.com/video/BV1cgPSzeEj5?p=zero")

    def test_parse_bili_id_resolves_b23_short_url(self) -> None:
        response = MagicMock()
        response.headers = {
            "location": "https://www.bilibili.com/video/BV1Mpxu6zEzF",
        }
        client = MagicMock()
        client.get.return_value = response
        client.__enter__.return_value = client

        with patch("deepfind.bili_transcribe.httpx.Client", return_value=client) as client_class:
            result = parse_bili_id("https://b23.tv/6A4Atd9")

        self.assertEqual(result, "BV1Mpxu6zEzF")
        client_class.assert_called_once_with(follow_redirects=False, timeout=10.0)
        client.get.assert_called_once_with("https://b23.tv/6A4Atd9")

    def test_parse_bili_id_rejects_b23_redirect_without_bvid(self) -> None:
        response = MagicMock()
        response.headers = {"location": "https://www.bilibili.com/"}
        client = MagicMock()
        client.get.return_value = response
        client.__enter__.return_value = client

        with patch("deepfind.bili_transcribe.httpx.Client", return_value=client):
            with self.assertRaises(InvalidBiliIdError):
                parse_bili_id("https://b23.tv/invalid")

    def test_parse_bili_id_rejects_invalid_value(self) -> None:
        with self.assertRaises(InvalidBiliIdError):
            parse_bili_id("https://example.com/not-bilibili")

    def test_resolve_audio_root_uses_repo_relative_default(self) -> None:
        path = resolve_audio_root(None)
        self.assertEqual(path.name, "video")
        self.assertTrue(path.is_absolute())

    def test_ensure_segments_reuses_existing_segments(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            first = output_dir / "seg_001.mp3"
            second = output_dir / "seg_002.wav"
            first.write_bytes(b"audio")
            second.write_bytes(b"audio")

            with patch("deepfind.bili_transcribe.resolve_bili_bin") as resolve_mock:
                segments = ensure_segments(
                    "BV1cgPSzeEj5",
                    output_dir=output_dir,
                    bili_bin="bili",
                    timeout=5,
                )

        self.assertEqual(segments, [first, second])
        resolve_mock.assert_not_called()

    def test_ensure_segments_downloads_without_split_then_uses_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)

            def run_command(command: list[str], **_: object) -> CompletedProcess[str]:
                if command[0] == "bili":
                    (output_dir / "source.m4a").write_bytes(b"audio")
                else:
                    (output_dir / "seg_000.wav").write_bytes(b"segment")
                return CompletedProcess(command, 0, "", "")

            with patch("deepfind.bili_transcribe.resolve_bili_bin", return_value="bili"):
                with patch("deepfind.bili_transcribe.resolve_ffmpeg_bin", return_value="ffmpeg"):
                    with patch("deepfind.bili_transcribe.subprocess.run", side_effect=run_command) as run_mock:
                        segments = ensure_segments(
                            "BV1cgPSzeEj5",
                            output_dir=output_dir,
                            bili_bin="bili",
                            ffmpeg_bin="ffmpeg",
                            timeout=5,
                        )

        self.assertEqual([path.name for path in segments], ["seg_000.wav"])
        download_command = run_mock.call_args_list[0].args[0]
        self.assertIn("--no-split", download_command)
        self.assertNotIn("--segment", download_command)
        ffmpeg_command = run_mock.call_args_list[1].args[0]
        self.assertEqual(ffmpeg_command[0], "ffmpeg")
        self.assertIn("segment", ffmpeg_command)
        self.assertIn("300", ffmpeg_command)

    def test_ensure_segments_uses_ytdlp_for_requested_page(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)

            def run_command(command: list[str], **_: object) -> CompletedProcess[str]:
                if command[0] == "yt-dlp":
                    (output_dir / "source.m4a").write_bytes(b"audio")
                else:
                    (output_dir / "seg_000.wav").write_bytes(b"segment")
                return CompletedProcess(command, 0, "", "")

            with patch("deepfind.bili_transcribe.resolve_ytdlp_bin", return_value="yt-dlp"):
                with patch("deepfind.bili_transcribe.resolve_ffmpeg_bin", return_value="ffmpeg"):
                    with patch("deepfind.bili_transcribe.subprocess.run", side_effect=run_command) as run_mock:
                        ensure_segments(
                            "BV1cgPSzeEj5",
                            output_dir=output_dir,
                            bili_bin="bili",
                            ytdlp_bin="yt-dlp",
                            ffmpeg_bin="ffmpeg",
                            timeout=5,
                            page=31,
                        )

        download_command = run_mock.call_args_list[0].args[0]
        self.assertEqual(download_command[0], "yt-dlp")
        self.assertIn("--no-playlist", download_command)
        self.assertEqual(
            download_command[-1],
            "https://www.bilibili.com/video/BV1cgPSzeEj5?p=31",
        )

    def test_transcribe_bili_audio_writes_transcript_and_no_summary_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            seg1 = tmp_path / "seg_001.mp3"
            seg2 = tmp_path / "seg_002.mp3"
            seg1.write_bytes(b"a")
            seg2.write_bytes(b"b")

            with patch("deepfind.bili_transcribe.ensure_segments", return_value=[seg1, seg2]):
                with patch(
                    "deepfind.bili_transcribe.transcribe_segments",
                    return_value="first line\nsecond line",
                ):
                    result = transcribe_bili_audio(
                        "https://www.bilibili.com/video/BV1cgPSzeEj5",
                        audio_dir=tmpdir,
                        asr_model="Qwen/Qwen3-ASR-1.7B",
                        bili_bin="bili",
                        timeout=30,
                    )

            transcript_path = Path(result["transcript_path"])
            self.assertTrue(transcript_path.exists())
            self.assertEqual(result["bili_id"], "BV1cgPSzeEj5")
            self.assertIsNone(result["bili_page"])
            self.assertEqual(result["transcript"], "first line\nsecond line")
            self.assertEqual(
                transcript_path.read_text(encoding="utf-8"),
                "first line\nsecond line\n",
            )
            self.assertEqual(
                transcript_path,
                tmp_path / "bili" / "BV1cgPSzeEj5" / "text" / "transcript.txt",
            )
            self.assertTrue((tmp_path / "bili" / "BV1cgPSzeEj5" / "audio").is_dir())
            self.assertTrue((tmp_path / "bili" / "BV1cgPSzeEj5" / "video").is_dir())
            self.assertFalse((tmp_path / "transcripts" / "summary.txt").exists())

    def test_transcribe_bili_audio_uses_page_specific_resource_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            segment = Path(tmpdir) / "seg_001.wav"
            segment.write_bytes(b"audio")
            with patch("deepfind.bili_transcribe.ensure_segments", return_value=[segment]) as ensure_mock:
                with patch("deepfind.bili_transcribe.transcribe_segments", return_value="page transcript"):
                    result = transcribe_bili_audio(
                        "https://www.bilibili.com/video/BV1cgPSzeEj5?p=31",
                        audio_dir=tmpdir,
                    )

        self.assertEqual(result["bili_id"], "BV1cgPSzeEj5")
        self.assertEqual(result["bili_page"], 31)
        self.assertEqual(result["resource_id"], "BV1cgPSzeEj5_p31")
        self.assertIn("BV1cgPSzeEj5_p31", result["transcript_path"])
        self.assertEqual(ensure_mock.call_args.kwargs["page"], 31)

    def test_transcribe_bili_audio_uses_cached_transcript_and_skips_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            transcript_dir = tmp_path / "bili" / "BV1cgPSzeEj5" / "text"
            transcript_dir.mkdir(parents=True, exist_ok=True)
            cached_path = transcript_dir / "transcript.txt"
            cached_path.write_text("cached line\n", encoding="utf-8")

            with patch("deepfind.bili_transcribe.ensure_segments") as ensure_mock:
                with patch("deepfind.bili_transcribe.transcribe_segments") as transcribe_mock:
                    result = transcribe_bili_audio(
                        "BV1cgPSzeEj5",
                        audio_dir=tmpdir,
                    )

        self.assertEqual(result["bili_id"], "BV1cgPSzeEj5")
        self.assertEqual(result["transcript"], "cached line")
        self.assertEqual(result["transcript_path"], str(cached_path))
        ensure_mock.assert_not_called()
        transcribe_mock.assert_not_called()

    def test_transcribe_bili_audio_uses_gpu_queue_slot(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            seg1 = tmp_path / "seg_001.mp3"
            seg1.write_bytes(b"a")

            slot = MagicMock()
            slot.__enter__.return_value = None
            slot.__exit__.return_value = False

            with patch("deepfind.bili_transcribe.ensure_segments", return_value=[seg1]):
                with patch("deepfind.asr.gpu_asr_slot", return_value=slot) as slot_mock:
                    with patch("deepfind.asr.load_model", return_value=("qwen3_asr", object(), None, "cpu")):
                        with patch("deepfind.asr.transcribe_audio", return_value="line one"):
                            transcribe_bili_audio(
                                "BV1cgPSzeEj5",
                                audio_dir=tmpdir,
                                asr_model="Qwen/Qwen3-ASR-1.7B",
                                bili_bin="bili",
                                timeout=30,
                            )

        slot_mock.assert_called_once()
        slot.__enter__.assert_called_once()
        slot.__exit__.assert_called_once()

    def test_gpu_asr_slot_acquires_and_releases(self) -> None:
        semaphore = MagicMock()
        with patch.object(asr, "_GPU_ASR_SEMAPHORE", semaphore):
            with gpu_asr_slot():
                pass
        semaphore.acquire.assert_called_once()
        semaphore.release.assert_called_once()
