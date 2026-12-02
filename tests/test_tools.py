from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx

from deepfind.bili_transcribe import (
    BiliDownloadError,
    InvalidBiliIdError,
    MissingDependencyError,
    TranscriptionError,
)
from deepfind.config import Settings
from deepfind.gen_slides import SlideGenerationError
from deepfind.send_kindle import KindleSendError, MissingKindleConfigError
from deepfind.gen_img import ImageGenerationError, MissingImageApiKeyError
from deepfind.json_utils import dump_json
from deepfind.tools import Toolset
from deepfind.youtube_audio_transcribe import YouTubeDownloadError
from deepfind.web_fetch import WEB_FETCH_MAX_MARKDOWN_CHARS
from deepfind.xhs_transcribe import XhsDownloadError


def message_response(text: str):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=text,
                    tool_calls=[],
                )
            )
        ]
    )


class FakeChatCompletionsAPI:
    def __init__(self, items):
        self.items = list(items)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.items.pop(0)


class FakeOpenAIClient:
    def __init__(self, items):
        self.chat = SimpleNamespace(completions=FakeChatCompletionsAPI(items))


class FakeHttpClient:
    def __init__(self, response=None, exc: Exception | None = None):
        self.response = response
        self.exc = exc
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def get(self, url: str):
        self.calls.append(url)
        if self.exc is not None:
            raise self.exc
        return self.response


class FakePdfPage:
    def __init__(self, text: str):
        self._text = text

    def extract_text(self) -> str:
        return self._text


def build_minimal_pdf(text: str) -> bytes:
    escaped_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT\n/F1 24 Tf\n72 100 Td\n({escaped_text}) Tj\nET\n"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(stream.encode('latin-1'))} >>\nstream\n{stream}endstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{index} 0 obj\n".encode("latin-1"))
        pdf.extend(body.encode("latin-1"))
        pdf.extend(b"\nendobj\n")

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(f"trailer\n<< /Root 1 0 R /Size {len(objects) + 1} >>\n".encode("latin-1"))
    pdf.extend(f"startxref\n{xref_offset}\n%%EOF\n".encode("latin-1"))
    return bytes(pdf)


class ToolsetTests(unittest.TestCase):
    def test_specs_use_chat_completion_function_shape(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        spec = toolset.specs()[0]
        self.assertEqual(spec["type"], "function")
        self.assertEqual(spec["function"]["name"], "rag_search")

    def test_specs_include_bilibili_and_media_tools(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        names = [item["function"]["name"] for item in toolset.specs()]
        self.assertIn("web_search", names)
        self.assertIn("web_fetch", names)
        self.assertIn("arxiv_search", names)
        self.assertIn("x_search", names)
        self.assertIn("zhihu_search", names)
        self.assertIn("boss_search", names)
        self.assertIn("boss_detail", names)
        self.assertIn("boss_chatlist", names)
        self.assertIn("boss_send", names)
        self.assertIn("bili_search", names)
        self.assertIn("bili_get_user_videos", names)
        self.assertIn("bili_transcribe", names)
        self.assertIn("bili_transcribe_full", names)
        self.assertIn("bili_summary", names)
        self.assertNotIn("youtube_transcribe", names)
        self.assertNotIn("youtube_transcribe_full", names)
        self.assertIn("xhs_read_cmt", names)
        self.assertIn("xhs_transcribe_full", names)
        self.assertEqual(names.count("xhs_read_cmt"), 1)
        self.assertEqual(names.count("xhs_transcribe_full"), 1)
        self.assertIn("gen_img", names)
        self.assertIn("gen_slides", names)
        self.assertIn("send_kindle", names)
        self.assertIn("rag_search", names)

    def test_enabled_tools_filters_specs_and_calls(self) -> None:
        toolset = Toolset(
            Settings(api_key="x"),
            enabled_tools=["rag_search", "web_search"],
        )
        names = [item["function"]["name"] for item in toolset.specs()]

        self.assertEqual(names, ["rag_search", "web_search"])
        self.assertIn("unknown tool", toolset.call("web_fetch", {}))

    def test_rag_search_calls_mcp_search(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        response = {
            "query": "rates",
            "mode": "hybrid",
            "results": [{"source": "pdf/report.pdf", "page_start": 3}],
        }
        with patch("deepfind.tools.search_rag", return_value=response) as search:
            result = toolset.rag_search(" rates ")

        search.assert_awaited_once_with(toolset.settings, "rates")
        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "rag_search")
        self.assertEqual(result["data"], response)
        self.assertEqual(
            result["citations"],
            ["rag://knowledge-base/pdf/report.pdf?page_start=3"],
        )

    def test_rag_search_citation_includes_title_and_media_time_range(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        response = {
            "query": "earnings call",
            "mode": "hybrid",
            "results": [
                {
                    "source": "doc/audio/tencent.mp3",
                    "title": "Tencent earnings call",
                    "start_seconds": 125,
                    "end_seconds": 180,
                }
            ],
        }
        with patch("deepfind.tools.search_rag", return_value=response):
            result = toolset.rag_search("earnings call")

        self.assertEqual(
            result["citations"],
            [
                "rag://knowledge-base/doc/audio/tencent.mp3"
                "?title=Tencent+earnings+call&time_start=125&time_end=180"
            ],
        )

    def test_bili_transcribe_spec_requires_query(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        spec = next(item for item in toolset.specs() if item["function"]["name"] == "bili_transcribe")
        self.assertEqual(spec["function"]["parameters"]["required"], ["bili_id", "query"])
        self.assertIn("query", spec["function"]["parameters"]["properties"])

    def test_youtube_transcribe_is_not_callable(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        result = toolset.call(
            "youtube_transcribe",
            {"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "query": "summarize"},
        )
        self.assertIn("unknown tool", result)

    def test_web_search_missing_binary_returns_error(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch("deepfind.tools.shutil.which", return_value=None):
            result = toolset.web_search("google", "topic")
        self.assertFalse(result["ok"])
        self.assertEqual(result["tool"], "web_search")
        self.assertEqual(result["error_code"], "missing_dependency")
        self.assertEqual(result["error"], "opencli not found")

    def test_web_fetch_html_returns_summary_and_metadata(self) -> None:
        toolset = Toolset(Settings(api_key="x", model="configured-web-model"))
        response = httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text=(
                "<html><head><title>Example Title</title></head>"
                "<body><nav>skip</nav><main><h1>Hello</h1><p>World</p></main></body></html>"
            ),
            request=httpx.Request("GET", "https://example.com/final"),
        )
        fake_http = FakeHttpClient(response=response)
        fake_client = FakeOpenAIClient([message_response("Focused summary")])

        with patch("deepfind.web_fetch.httpx.Client", return_value=fake_http):
            with patch.object(Settings, "new_client", return_value=fake_client):
                result = toolset.web_fetch("https://example.com/start", "Summarize the page")

        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "web_fetch")
        self.assertEqual(result["data"]["url"], "https://example.com/start")
        self.assertEqual(result["data"]["final_url"], "https://example.com/final")
        self.assertEqual(result["data"]["title"], "Example Title")
        self.assertEqual(result["data"]["summary"], "Focused summary")
        self.assertEqual(result["data"]["content_type"], "text/html")
        self.assertFalse(result["data"]["truncated"])
        self.assertGreater(result["data"]["markdown_chars"], 0)
        calls = fake_client.chat.completions.calls
        self.assertEqual(calls[0]["model"], "configured-web-model")
        self.assertIn("Example Title", calls[0]["messages"][1]["content"])
        self.assertEqual(fake_http.calls, ["https://example.com/start"])

    def test_web_fetch_truncates_long_content_before_summary(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        long_text = ("line " * (WEB_FETCH_MAX_MARKDOWN_CHARS // 2)) + "TAIL_MARKER"
        response = httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            text=long_text,
            request=httpx.Request("GET", "https://example.com/long"),
        )
        fake_client = FakeOpenAIClient([message_response("Short summary")])

        with patch("deepfind.web_fetch.httpx.Client", return_value=FakeHttpClient(response=response)):
            with patch.object(Settings, "new_client", return_value=fake_client):
                result = toolset.web_fetch("https://example.com/long", "Extract the main idea")

        self.assertTrue(result["ok"])
        self.assertTrue(result["data"]["truncated"])
        self.assertGreater(result["data"]["markdown_chars"], WEB_FETCH_MAX_MARKDOWN_CHARS)
        user_prompt = fake_client.chat.completions.calls[0]["messages"][1]["content"]
        self.assertNotIn("TAIL_MARKER", user_prompt)

    def test_web_fetch_supports_plain_text_content(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        response = httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            text="alpha\nbeta\n",
            request=httpx.Request("GET", "https://example.com/plain"),
        )

        with patch("deepfind.web_fetch.httpx.Client", return_value=FakeHttpClient(response=response)):
            with patch.object(
                Settings,
                "new_client",
                return_value=FakeOpenAIClient([message_response("Plain summary")]),
            ):
                result = toolset.web_fetch("https://example.com/plain", "Summarize")

        self.assertTrue(result["ok"])
        self.assertEqual(result["data"]["content_type"], "text/plain")
        self.assertEqual(result["data"]["title"], "")
        self.assertEqual(result["data"]["summary"], "Plain summary")

    def test_web_fetch_supports_pdf_content(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        response = httpx.Response(
            200,
            headers={"content-type": "application/pdf"},
            content=b"%PDF-1.7 fake body",
            request=httpx.Request("GET", "https://example.com/report.pdf"),
        )
        fake_http = FakeHttpClient(response=response)
        fake_client = FakeOpenAIClient([message_response("PDF summary")])
        fake_pdf = SimpleNamespace(
            metadata=SimpleNamespace(title="Quarterly Report"),
            pages=[FakePdfPage("Revenue increased"), FakePdfPage("Margins improved")],
        )

        with patch("deepfind.web_fetch.httpx.Client", return_value=fake_http) as client_cls:
            with patch("deepfind.web_fetch.PdfReader", return_value=fake_pdf) as pdf_reader:
                with patch.object(Settings, "new_client", return_value=fake_client):
                    result = toolset.web_fetch("https://example.com/report.pdf", "Summarize")

        self.assertTrue(result["ok"])
        self.assertEqual(result["data"]["content_type"], "application/pdf")
        self.assertEqual(result["data"]["title"], "Quarterly Report")
        self.assertEqual(result["data"]["summary"], "PDF summary")
        self.assertEqual(pdf_reader.call_count, 1)
        accept = client_cls.call_args.kwargs["headers"]["Accept"]
        self.assertIn("application/pdf", accept)
        user_prompt = fake_client.chat.completions.calls[0]["messages"][1]["content"]
        self.assertIn("Quarterly Report", user_prompt)
        self.assertIn("Revenue increased", user_prompt)
        self.assertIn("Margins improved", user_prompt)

    def test_web_fetch_sniffs_pdf_from_octet_stream(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        response = httpx.Response(
            200,
            headers={"content-type": "application/octet-stream"},
            content=b"%PDF-1.6 fake body",
            request=httpx.Request("GET", "https://example.com/download?id=1"),
        )
        fake_pdf = SimpleNamespace(
            metadata=SimpleNamespace(title="Binary PDF"),
            pages=[FakePdfPage("Detected via magic header")],
        )

        with patch("deepfind.web_fetch.httpx.Client", return_value=FakeHttpClient(response=response)):
            with patch("deepfind.web_fetch.PdfReader", return_value=fake_pdf):
                with patch.object(
                    Settings,
                    "new_client",
                    return_value=FakeOpenAIClient([message_response("Binary summary")]),
                ):
                    result = toolset.web_fetch("https://example.com/download?id=1", "Summarize")

        self.assertTrue(result["ok"])
        self.assertEqual(result["data"]["content_type"], "application/pdf")
        self.assertEqual(result["data"]["summary"], "Binary summary")

    def test_web_fetch_extracts_text_from_real_pdf_bytes(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        response = httpx.Response(
            200,
            headers={"content-type": "application/pdf"},
            content=build_minimal_pdf("Hello PDF"),
            request=httpx.Request("GET", "https://example.com/real.pdf"),
        )

        with patch("deepfind.web_fetch.httpx.Client", return_value=FakeHttpClient(response=response)):
            with patch.object(
                Settings,
                "new_client",
                return_value=FakeOpenAIClient([message_response("Real PDF summary")]),
            ) as new_client:
                result = toolset.web_fetch("https://example.com/real.pdf", "Summarize")

        self.assertTrue(result["ok"])
        self.assertEqual(result["data"]["content_type"], "application/pdf")
        self.assertEqual(result["data"]["summary"], "Real PDF summary")
        user_prompt = new_client.return_value.chat.completions.calls[0]["messages"][1]["content"]
        self.assertIn("Hello PDF", user_prompt)

    def test_web_fetch_returns_http_error_for_bad_status(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        response = httpx.Response(
            404,
            headers={"content-type": "text/html"},
            text="missing",
            request=httpx.Request("GET", "https://example.com/missing"),
        )

        with patch("deepfind.web_fetch.httpx.Client", return_value=FakeHttpClient(response=response)):
            result = toolset.web_fetch("https://example.com/missing", "Summarize")

        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "http_error")

    def test_web_fetch_returns_timeout_error(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        timeout = httpx.ReadTimeout("slow", request=httpx.Request("GET", "https://example.com/slow"))

        with patch("deepfind.web_fetch.httpx.Client", return_value=FakeHttpClient(exc=timeout)):
            result = toolset.web_fetch("https://example.com/slow", "Summarize")

        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "timeout")

    def test_web_search_success_uses_limit_when_supported(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch.dict("deepfind.tools._OPENCLI_REGISTRY_CACHE", {}, clear=True):
            with patch("deepfind.tools.shutil.which", return_value="/usr/bin/opencli"):
                with patch(
                    "deepfind.tools.subprocess.run",
                    side_effect=[
                        SimpleNamespace(
                            returncode=0,
                            stdout='[{"command":"google/search","args":[{"name":"query"},{"name":"limit"}]}]',
                            stderr="",
                        ),
                        SimpleNamespace(returncode=0, stdout='[{"title":"item"}]', stderr=""),
                    ],
                ) as run_mock:
                    result = toolset.web_search("google", "topic", limit=5)
        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "web_search")
        self.assertEqual(result["engine"], "google")
        self.assertEqual(result["query"], "topic")
        self.assertEqual(result["data"], [{"title": "item"}])
        self.assertEqual(
            run_mock.call_args_list[0][0][0],
            ["/usr/bin/opencli", "list", "-f", "json"],
        )
        self.assertEqual(
            run_mock.call_args_list[1][0][0],
            ["/usr/bin/opencli", "google", "search", "topic", "--limit", "5", "-f", "json"],
        )

    def test_web_search_omits_limit_when_registry_does_not_advertise_it(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch.dict("deepfind.tools._OPENCLI_REGISTRY_CACHE", {}, clear=True):
            with patch("deepfind.tools.shutil.which", return_value="/usr/bin/opencli"):
                with patch(
                    "deepfind.tools.subprocess.run",
                    side_effect=[
                        SimpleNamespace(
                            returncode=0,
                            stdout='[{"command":"bing/search","args":[{"name":"query"}]}]',
                            stderr="",
                        ),
                        SimpleNamespace(returncode=0, stdout='[{"title":"item"}]', stderr=""),
                    ],
                ) as run_mock:
                    result = toolset.web_search("bing", "topic", limit=7)
        self.assertTrue(result["ok"])
        self.assertEqual(
            run_mock.call_args_list[1][0][0],
            ["/usr/bin/opencli", "bing", "search", "topic", "-f", "json"],
        )

    def test_web_search_returns_unsupported_engine_when_missing_from_registry(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch.dict("deepfind.tools._OPENCLI_REGISTRY_CACHE", {}, clear=True):
            with patch("deepfind.tools.shutil.which", return_value="/usr/bin/opencli"):
                with patch(
                    "deepfind.tools.subprocess.run",
                    return_value=SimpleNamespace(
                        returncode=0,
                        stdout='[{"command":"bing/search","args":[{"name":"query"}]}]',
                        stderr="",
                    ),
                ):
                    result = toolset.web_search("google", "topic")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "unsupported_engine")

    def test_web_search_returns_registry_error_when_opencli_list_fails(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch.dict("deepfind.tools._OPENCLI_REGISTRY_CACHE", {}, clear=True):
            with patch("deepfind.tools.shutil.which", return_value="/usr/bin/opencli"):
                with patch(
                    "deepfind.tools.subprocess.run",
                    return_value=SimpleNamespace(returncode=1, stdout="", stderr="registry failed"),
                ):
                    result = toolset.web_search("google", "topic")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "registry_failed")

    def test_web_search_returns_invalid_registry_when_opencli_list_is_not_json(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch.dict("deepfind.tools._OPENCLI_REGISTRY_CACHE", {}, clear=True):
            with patch("deepfind.tools.shutil.which", return_value="/usr/bin/opencli"):
                with patch(
                    "deepfind.tools.subprocess.run",
                    return_value=SimpleNamespace(returncode=0, stdout="not json", stderr=""),
                ):
                    result = toolset.web_search("google", "topic")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "invalid_registry")

    def test_web_search_returns_command_failed_on_non_zero_exit(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch.dict("deepfind.tools._OPENCLI_REGISTRY_CACHE", {}, clear=True):
            with patch("deepfind.tools.shutil.which", return_value="/usr/bin/opencli"):
                with patch(
                    "deepfind.tools.subprocess.run",
                    side_effect=[
                        SimpleNamespace(
                            returncode=0,
                            stdout='[{"command":"google/search","args":[{"name":"query"},{"name":"limit"}]}]',
                            stderr="",
                        ),
                        SimpleNamespace(returncode=1, stdout="", stderr="search failed"),
                    ],
                ):
                    result = toolset.web_search("google", "topic")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "command_failed")
        self.assertEqual(result["returncode"], 1)
        self.assertEqual(result["stderr"], "search failed")

    def test_web_search_returns_invalid_json_when_search_output_is_not_json(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch.dict("deepfind.tools._OPENCLI_REGISTRY_CACHE", {}, clear=True):
            with patch("deepfind.tools.shutil.which", return_value="/usr/bin/opencli"):
                with patch(
                    "deepfind.tools.subprocess.run",
                    side_effect=[
                        SimpleNamespace(
                            returncode=0,
                            stdout='[{"command":"baidu/search","args":[{"name":"query"},{"name":"limit"}]}]',
                            stderr="",
                        ),
                        SimpleNamespace(returncode=0, stdout="not json", stderr=""),
                    ],
                ):
                    result = toolset.web_search("baidu", "topic")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "invalid_json")

    def test_web_search_supports_js_opencli_path(self) -> None:
        toolset = Toolset(Settings(api_key="x", opencli_bin="/tmp/opencli/dist/main.js"))
        with patch.dict("deepfind.tools._OPENCLI_REGISTRY_CACHE", {}, clear=True):
            with patch("deepfind.tools.Path.exists", return_value=True):
                with patch(
                    "deepfind.tools.shutil.which",
                    side_effect=lambda binary: {
                        "opencli": "/usr/bin/opencli",
                        "node": "/usr/bin/node",
                    }.get(binary),
                ):
                    with patch(
                        "deepfind.tools.subprocess.run",
                        side_effect=[
                            SimpleNamespace(
                                returncode=0,
                                stdout='[{"command":"bing/search","args":[{"name":"query"},{"name":"limit"}]}]',
                                stderr="",
                            ),
                            SimpleNamespace(returncode=0, stdout='[{"title":"item"}]', stderr=""),
                        ],
                    ) as run_mock:
                        result = toolset.web_search("bing", "topic", limit=3)
        self.assertTrue(result["ok"])
        self.assertEqual(
            run_mock.call_args_list[0][0][0],
            ["/usr/bin/node", str(Path("/tmp/opencli/dist/main.js")), "list", "-f", "json"],
        )
        self.assertEqual(
            run_mock.call_args_list[1][0][0],
            [
                "/usr/bin/node",
                str(Path("/tmp/opencli/dist/main.js")),
                "bing",
                "search",
                "topic",
                "--limit",
                "3",
                "-f",
                "json",
            ],
        )

    def test_web_search_falls_back_to_installed_opencli_when_js_path_is_missing(self) -> None:
        toolset = Toolset(Settings(api_key="x", opencli_bin="/tmp/opencli/dist/main.js"))
        with patch.dict("deepfind.tools._OPENCLI_REGISTRY_CACHE", {}, clear=True):
            with patch("deepfind.tools.Path.exists", return_value=False):
                with patch(
                    "deepfind.tools.shutil.which",
                    side_effect=lambda binary: {
                        "opencli": "/usr/bin/opencli",
                    }.get(binary),
                ):
                    with patch(
                        "deepfind.tools.subprocess.run",
                        side_effect=[
                            SimpleNamespace(
                                returncode=0,
                                stdout='[{"command":"google/search","args":[{"name":"query"},{"name":"limit"}]}]',
                                stderr="",
                            ),
                            SimpleNamespace(returncode=0, stdout='[{"title":"item"}]', stderr=""),
                        ],
                    ) as run_mock:
                        result = toolset.web_search("google", "topic")
        self.assertTrue(result["ok"])
        self.assertEqual(
            run_mock.call_args_list[0][0][0],
            ["/usr/bin/opencli", "list", "-f", "json"],
        )
        self.assertEqual(
            run_mock.call_args_list[1][0][0],
            ["/usr/bin/opencli", "google", "search", "topic", "--limit", "10", "-f", "json"],
        )

    def test_missing_binary_returns_error(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch("deepfind.tools.shutil.which", return_value=None):
            result = toolset.twitter_search("topic")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "twitter not found")

    def test_successful_run_parses_json(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/xhs"):
            with patch(
                "deepfind.tools.subprocess.run",
                return_value=SimpleNamespace(
                    returncode=0,
                    stdout='{"items":[{"id":"note-1","title":"hello"}],"has_more":false}',
                    stderr="",
                ),
            ):
                result = toolset.xhs_search("topic", page=1)
        self.assertTrue(result["ok"])
        self.assertEqual(
            result["data"]["items"],
            [
                {
                    "id": "note-1",
                    "ref": "search_result/note-1",
                    "url": "https://www.xiaohongshu.com/explore/note-1",
                    "title": "hello",
                    "author": "",
                    "likes": 0,
                    "media_type": "",
                    "published_at": "",
                    "published_date": "",
                    "published_at_ms": 0,
                }
            ],
        )
        self.assertFalse(result["data"]["has_more"])

    def test_twitter_search_uses_supported_flags(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/twitter"):
            with patch(
                "deepfind.tools.subprocess.run",
                return_value=SimpleNamespace(returncode=0, stdout='{"items":[]}', stderr=""),
            ) as run_mock:
                toolset.twitter_search("robotics", max_results=5, tab="Latest")
        command = run_mock.call_args.kwargs["args"] if "args" in run_mock.call_args.kwargs else run_mock.call_args[0][0]
        self.assertEqual(
            command,
            ["/usr/bin/twitter", "search", "--max", "5", "robotics", "--json"],
        )

    def test_twitter_search_keeps_top_when_requested(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/twitter"):
            with patch(
                "deepfind.tools.subprocess.run",
                return_value=SimpleNamespace(returncode=0, stdout='{"items":[]}', stderr=""),
            ) as run_mock:
                toolset.twitter_search("robotics", max_results=5, tab="top")
        command = run_mock.call_args.kwargs["args"] if "args" in run_mock.call_args.kwargs else run_mock.call_args[0][0]
        self.assertEqual(
            command,
            ["/usr/bin/twitter", "search", "--type", "top", "--max", "5", "robotics", "--json"],
        )

    def test_x_search_uses_same_supported_flags(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/twitter"):
            with patch(
                "deepfind.tools.subprocess.run",
                return_value=SimpleNamespace(returncode=0, stdout='{"items":[]}', stderr=""),
            ) as run_mock:
                result = toolset.x_search("robotics", max_results=5, tab="Latest")
        command = run_mock.call_args.kwargs["args"] if "args" in run_mock.call_args.kwargs else run_mock.call_args[0][0]
        self.assertEqual(
            command,
            ["/usr/bin/twitter", "search", "--max", "5", "robotics", "--json"],
        )
        self.assertEqual(result["tool"], "x_search")

    def test_zhihu_search_uses_opencli_query_flag(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch.dict("deepfind.tools._OPENCLI_REGISTRY_CACHE", {}, clear=True):
            with patch("deepfind.tools.shutil.which", return_value="/usr/bin/opencli"):
                with patch(
                    "deepfind.tools.subprocess.run",
                    side_effect=[
                        SimpleNamespace(
                            returncode=0,
                            stdout='[{"command":"zhihu/search","args":[{"name":"query","positional":false},{"name":"limit","positional":false}]}]',
                            stderr="",
                        ),
                        SimpleNamespace(returncode=0, stdout='[{"title":"item"}]', stderr=""),
                    ],
                ) as run_mock:
                    result = toolset.zhihu_search("AI", limit=4)
        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "zhihu_search")
        self.assertEqual(
            run_mock.call_args_list[1][0][0],
            ["/usr/bin/opencli", "zhihu", "search", "--query", "AI", "--limit", "4", "-f", "json"],
        )

    def test_arxiv_search_uses_positional_query(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch.dict("deepfind.tools._OPENCLI_REGISTRY_CACHE", {}, clear=True):
            with patch("deepfind.tools.shutil.which", return_value="/usr/bin/opencli"):
                with patch(
                    "deepfind.tools.subprocess.run",
                    side_effect=[
                        SimpleNamespace(
                            returncode=0,
                            stdout='[{"command":"arxiv/search","args":[{"name":"query","positional":true},{"name":"limit","positional":false}]}]',
                            stderr="",
                        ),
                        SimpleNamespace(returncode=0, stdout='[{"title":"Attention Is All You Need"}]', stderr=""),
                    ],
                ) as run_mock:
                    result = toolset.arxiv_search("transformer", limit=4)
        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "arxiv_search")
        self.assertEqual(
            run_mock.call_args_list[1][0][0],
            ["/usr/bin/opencli", "arxiv", "search", "transformer", "--limit", "4", "-f", "json"],
        )

    def test_boss_search_uses_supported_flags(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch.dict("deepfind.tools._OPENCLI_REGISTRY_CACHE", {}, clear=True):
            with patch("deepfind.tools.shutil.which", return_value="/usr/bin/opencli"):
                with patch(
                    "deepfind.tools.subprocess.run",
                    side_effect=[
                        SimpleNamespace(
                            returncode=0,
                            stdout=(
                                '[{"command":"boss/search","args":['
                                '{"name":"query","positional":true},'
                                '{"name":"city","positional":false},'
                                '{"name":"experience","positional":false},'
                                '{"name":"degree","positional":false},'
                                '{"name":"salary","positional":false},'
                                '{"name":"industry","positional":false},'
                                '{"name":"page","positional":false},'
                                '{"name":"limit","positional":false}'
                                ']}]'
                            ),
                            stderr="",
                        ),
                        SimpleNamespace(returncode=0, stdout='[{"name":"Agent Engineer"}]', stderr=""),
                    ],
                ) as run_mock:
                    result = toolset.boss_search("Agent", city="Shanghai", salary="30-50K", limit=5)
        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "boss_search")
        self.assertEqual(result["query"], "Agent")
        self.assertEqual(result["city"], "Shanghai")
        self.assertEqual(
            run_mock.call_args_list[1][0][0],
            [
                "/usr/bin/opencli",
                "boss",
                "search",
                "Agent",
                "--city",
                "Shanghai",
                "--salary",
                "30-50K",
                "--page",
                "1",
                "--limit",
                "5",
                "-f",
                "json",
            ],
        )

    def test_boss_detail_uses_security_id_flag(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch.dict("deepfind.tools._OPENCLI_REGISTRY_CACHE", {}, clear=True):
            with patch("deepfind.tools.shutil.which", return_value="/usr/bin/opencli"):
                with patch(
                    "deepfind.tools.subprocess.run",
                    side_effect=[
                        SimpleNamespace(
                            returncode=0,
                            stdout='[{"command":"boss/detail","args":[{"name":"security-id","positional":false}]}]',
                            stderr="",
                        ),
                        SimpleNamespace(returncode=0, stdout='{"name":"Agent Engineer"}', stderr=""),
                    ],
                ) as run_mock:
                    result = toolset.boss_detail("sec-123")
        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "boss_detail")
        self.assertEqual(result["security_id"], "sec-123")
        self.assertEqual(
            run_mock.call_args_list[1][0][0],
            ["/usr/bin/opencli", "boss", "detail", "--security-id", "sec-123", "-f", "json"],
        )

    def test_boss_chatlist_uses_supported_flags(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch.dict("deepfind.tools._OPENCLI_REGISTRY_CACHE", {}, clear=True):
            with patch("deepfind.tools.shutil.which", return_value="/usr/bin/opencli"):
                with patch(
                    "deepfind.tools.subprocess.run",
                    side_effect=[
                        SimpleNamespace(
                            returncode=0,
                            stdout=(
                                '[{"command":"boss/chatlist","args":['
                                '{"name":"page","positional":false},'
                                '{"name":"limit","positional":false},'
                                '{"name":"job-id","positional":false}'
                                ']}]'
                            ),
                            stderr="",
                        ),
                        SimpleNamespace(returncode=0, stdout='[{"uid":"user-1"}]', stderr=""),
                    ],
                ) as run_mock:
                    result = toolset.boss_chatlist(page=2, limit=10, job_id="job-123")
        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "boss_chatlist")
        self.assertEqual(result["job_id"], "job-123")
        self.assertEqual(
            run_mock.call_args_list[1][0][0],
            [
                "/usr/bin/opencli",
                "boss",
                "chatlist",
                "--page",
                "2",
                "--limit",
                "10",
                "--job-id",
                "job-123",
                "-f",
                "json",
            ],
        )

    def test_boss_send_uses_uid_and_positional_text(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch.dict("deepfind.tools._OPENCLI_REGISTRY_CACHE", {}, clear=True):
            with patch("deepfind.tools.shutil.which", return_value="/usr/bin/opencli"):
                with patch(
                    "deepfind.tools.subprocess.run",
                    side_effect=[
                        SimpleNamespace(
                            returncode=0,
                            stdout=(
                                '[{"command":"boss/send","args":['
                                '{"name":"uid","positional":false},'
                                '{"name":"text","positional":true}'
                                ']}]'
                            ),
                            stderr="",
                        ),
                        SimpleNamespace(returncode=0, stdout='{"status":"sent"}', stderr=""),
                    ],
                ) as run_mock:
                    result = toolset.boss_send("user-1", "Which company is this job with?")
        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "boss_send")
        self.assertEqual(result["uid"], "user-1")
        self.assertEqual(result["text"], "Which company is this job with?")
        self.assertEqual(
            run_mock.call_args_list[1][0][0],
            ["/usr/bin/opencli", "boss", "send", "--uid", "user-1", "Which company is this job with?", "-f", "json"],
        )

    def test_xhs_search_uses_supported_flags(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/xhs"):
            with patch(
                "deepfind.tools.subprocess.run",
                return_value=SimpleNamespace(returncode=0, stdout='{"items":[]}', stderr=""),
            ) as run_mock:
                toolset.xhs_search("keyword", page=1, sort="most_popular", note_type="image")
        first_call = run_mock.call_args_list[0]
        command = first_call.kwargs["args"] if "args" in first_call.kwargs else first_call[0][0]
        self.assertEqual(
            command,
            ["/usr/bin/xhs", "search", "--sort", "popular", "--type", "image", "--page", "1", "keyword", "--json"],
        )

    def test_xhs_search_fetches_ten_pages_by_default(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        page_payload = SimpleNamespace(returncode=0, stdout='{"items":[],"has_more":true}', stderr="")
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/xhs"):
            with patch("deepfind.tools.subprocess.run", return_value=page_payload) as run_mock:
                toolset.xhs_search("keyword")
        self.assertEqual(run_mock.call_count, 10)
        first = run_mock.call_args_list[0][0][0]
        last = run_mock.call_args_list[-1][0][0]
        self.assertEqual(first, ["/usr/bin/xhs", "search", "--sort", "general", "--type", "all", "--page", "1", "keyword", "--json"])
        self.assertEqual(last, ["/usr/bin/xhs", "search", "--sort", "general", "--type", "all", "--page", "10", "keyword", "--json"])

    def test_xhs_search_uses_page_as_upper_bound(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        page_payload = SimpleNamespace(returncode=0, stdout='{"items":[],"has_more":false}', stderr="")
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/xhs"):
            with patch("deepfind.tools.subprocess.run", return_value=page_payload) as run_mock:
                result = toolset.xhs_search("keyword", page=3)
        self.assertEqual(run_mock.call_count, 3)
        first = run_mock.call_args_list[0][0][0]
        last = run_mock.call_args_list[-1][0][0]
        self.assertEqual(first, ["/usr/bin/xhs", "search", "--sort", "general", "--type", "all", "--page", "1", "keyword", "--json"])
        self.assertEqual(last, ["/usr/bin/xhs", "search", "--sort", "general", "--type", "all", "--page", "3", "keyword", "--json"])
        self.assertEqual(result["data"]["pages_requested"], 3)
        self.assertEqual(result["data"]["pages_fetched"], 3)

    def test_xhs_search_accepts_enveloped_json_output(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        page_payload = SimpleNamespace(
            returncode=0,
            stdout=(
                '{"ok":true,"schema_version":"1","data":{"items":[{"id":"note-1"},{"id":"note-2"}],"has_more":true}}'
            ),
            stderr="",
        )
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/xhs"):
            with patch("deepfind.tools.subprocess.run", return_value=page_payload):
                result = toolset.xhs_search("keyword", page=1, sort="latest")
        self.assertTrue(result["ok"])
        self.assertEqual(
            result["data"]["items"],
            [
                {
                    "id": "note-1",
                    "ref": "search_result/note-1",
                    "url": "https://www.xiaohongshu.com/explore/note-1",
                    "title": "",
                    "author": "",
                    "likes": 0,
                    "media_type": "",
                    "published_at": "",
                    "published_date": "",
                    "published_at_ms": 0,
                },
                {
                    "id": "note-2",
                    "ref": "search_result/note-2",
                    "url": "https://www.xiaohongshu.com/explore/note-2",
                    "title": "",
                    "author": "",
                    "likes": 0,
                    "media_type": "",
                    "published_at": "",
                    "published_date": "",
                    "published_at_ms": 0,
                },
            ],
        )
        self.assertTrue(result["data"]["has_more"])

    def test_xhs_search_keeps_main_fields_for_model_consumption(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        page_payload = SimpleNamespace(
            returncode=0,
            stdout=(
                '{"items":[{"id":"note-1","note_card":{"note_id":"note-1","title":"局势速览","type":"video",'
                '"time":1776182400000,"user":{"nickname":"国际观察员"},'
                '"interact_info":{"liked_count":"61"}}}],"has_more":false}'
            ),
            stderr="",
        )
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/xhs"):
            with patch("deepfind.tools.subprocess.run", return_value=page_payload):
                result = toolset.xhs_search("局势", page=1)
        self.assertTrue(result["ok"])
        item = result["data"]["items"][0]
        self.assertEqual(item["id"], "note-1")
        self.assertEqual(item["ref"], "search_result/note-1")
        self.assertEqual(item["url"], "https://www.xiaohongshu.com/explore/note-1")
        self.assertEqual(item["title"], "局势速览")
        self.assertEqual(item["author"], "国际观察员")
        self.assertEqual(item["likes"], 61)
        self.assertEqual(item["media_type"], "video")
        self.assertEqual(item["published_at"], "2026-04-15 00:00:00")
        self.assertEqual(item["published_date"], "2026-04-15")
        self.assertEqual(item["published_at_ms"], 1776182400000)

    def test_xhs_search_merges_xhs_read_details_into_first_results(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        page_payload = SimpleNamespace(
            returncode=0,
            stdout=(
                '{"items":[{"id":"note-1","note_card":{"note_id":"note-1","title":"Situation brief","type":"video",'
                '"time":1776182400000,"user":{"nickname":"Analyst"},'
                '"interact_info":{"liked_count":"61"}}}],"has_more":false}'
            ),
            stderr="",
        )
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/xhs"):
            with patch("deepfind.tools.subprocess.run", return_value=page_payload):
                with patch.object(
                    toolset,
                    "xhs_read",
                    return_value={
                        "ok": True,
                        "tool": "xhs_read",
                        "data": {
                            "ref": "note-1",
                            "note": {
                                "id": "note-1",
                                "url": "https://www.xiaohongshu.com/explore/note-1",
                                "title": "Situation brief",
                                "author": "Analyst",
                                "author_id": "user-1",
                                "desc": "Detailed body",
                                "tags": ["tag-a"],
                                "media_type": "video",
                                "text_mode": "full",
                                "content_hint": "",
                                "ip_location": "Shanghai",
                                "published_at_ms": 1776182400000,
                                "published_at": "2026-04-15 00:00:00",
                                "published_date": "2026-04-15",
                                "updated_at_ms": 1776186000000,
                                "updated_at": "2026-04-15 01:00:00",
                                "updated_date": "2026-04-15",
                                "image_count": 1,
                                "video_duration_sec": 18,
                                "stats": {
                                    "likes": 102,
                                    "collects": 45,
                                    "comments": 164,
                                    "shares": 62,
                                },
                                "content_text": "Title: Situation brief",
                            }
                        },
                    },
                ) as read_mock:
                    result = toolset.xhs_search("topic", page=1)
        self.assertTrue(result["ok"])
        item = result["data"]["items"][0]
        self.assertEqual(read_mock.call_count, 1)
        self.assertEqual(read_mock.call_args.args[0], "note-1")
        self.assertEqual(item["likes"], 102)
        self.assertEqual(item["collects"], 45)
        self.assertEqual(item["comments"], 164)
        self.assertEqual(item["shares"], 62)
        self.assertEqual(item["desc"], "Detailed body")
        self.assertEqual(item["tags"], ["tag-a"])
        self.assertEqual(item["image_count"], 1)
        self.assertEqual(item["published_date"], "2026-04-15")

    def test_xhs_search_reads_only_first_twenty_notes(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        items = [{"id": f"note-{index}", "title": f"title-{index}"} for index in range(1, 22)]
        page_payload = SimpleNamespace(
            returncode=0,
            stdout=dump_json({"items": items, "has_more": False}),
            stderr="",
        )

        def _fake_read(ref: str) -> dict[str, Any]:
            return {
                "ok": True,
                "tool": "xhs_read",
                "data": {
                    "ref": ref,
                    "note": {
                        "id": ref,
                        "url": f"https://www.xiaohongshu.com/explore/{ref}",
                        "title": f"detail-{ref}",
                        "author": "reader",
                        "author_id": "user-1",
                        "desc": f"body-{ref}",
                        "tags": [],
                        "media_type": "image",
                        "text_mode": "full",
                        "content_hint": "",
                        "ip_location": "",
                        "published_at_ms": 0,
                        "published_at": "",
                        "published_date": "",
                        "updated_at_ms": 0,
                        "updated_at": "",
                        "updated_date": "",
                        "image_count": 1,
                        "video_duration_sec": 0,
                        "stats": {
                            "likes": 10,
                            "collects": 2,
                            "comments": 3,
                            "shares": 4,
                        },
                        "content_text": "",
                    }
                },
            }

        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/xhs"):
            with patch("deepfind.tools.subprocess.run", return_value=page_payload):
                with patch.object(toolset, "xhs_read", side_effect=_fake_read) as read_mock:
                    result = toolset.xhs_search("topic", page=1)

        self.assertTrue(result["ok"])
        self.assertEqual(read_mock.call_count, 20)
        self.assertEqual(read_mock.call_args_list[0].args[0], "note-1")
        self.assertEqual(read_mock.call_args_list[-1].args[0], "note-20")
        self.assertEqual(result["data"]["items"][0]["desc"], "body-note-1")
        self.assertEqual(result["data"]["items"][19]["desc"], "body-note-20")
        self.assertNotIn("desc", result["data"]["items"][20])

    def test_xhs_search_marks_search_phase_failures(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/xhs"):
            with patch(
                "deepfind.tools.subprocess.run",
                return_value=SimpleNamespace(returncode=1, stdout="", stderr="Aborted!"),
            ):
                result = toolset.xhs_search("topic", page=1)
        self.assertFalse(result["ok"])
        self.assertEqual(result["phase"], "search")
        self.assertEqual(result["page"], 1)
        self.assertEqual(result["error"], "Aborted!")

    def test_xhs_search_records_read_phase_failures_without_failing_search(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        page_payload = SimpleNamespace(
            returncode=0,
            stdout=dump_json({"items": [{"id": "note-1", "title": "title-1"}], "has_more": False}),
            stderr="",
        )
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/xhs"):
            with patch("deepfind.tools.subprocess.run", return_value=page_payload):
                with patch.object(
                    toolset,
                    "xhs_read",
                    return_value={
                        "ok": False,
                        "tool": "xhs_read",
                        "error_code": "command_failed",
                        "error": "Aborted!",
                        "returncode": 1,
                        "stderr": "Aborted!",
                    },
                ):
                    result = toolset.xhs_search("topic", page=1)
        self.assertTrue(result["ok"])
        self.assertEqual(result["data"]["enriched_items"], 0)
        self.assertEqual(len(result["data"]["enrichment_errors"]), 1)
        error = result["data"]["enrichment_errors"][0]
        self.assertEqual(error["phase"], "read")
        self.assertEqual(error["note_id"], "note-1")
        self.assertEqual(error["index"], 1)
        self.assertEqual(error["error"], "Aborted!")
        self.assertEqual(error["returncode"], 1)

    def test_xhs_read_normalizes_note_for_model_consumption(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        # opencli xiaohongshu note reports field/value rows.
        payload = SimpleNamespace(
            returncode=0,
            stdout=dump_json(
                {
                    "ok": True,
                    "schema_version": "1",
                    "data": [
                        {"field": "title", "value": "美伊谈判破裂，一场没有赢家的博弈"},
                        {"field": "author", "value": "眀洞四方"},
                        {"field": "type", "value": "video"},
                        {"field": "content", "value": "Tags: #国际新闻[话题]# #中东局势[话题]#"},
                        {"field": "likes", "value": "14"},
                    ],
                }
            ),
            stderr="",
        )
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/opencli"):
            with patch("deepfind.tools.subprocess.run", return_value=payload) as run_mock:
                result = toolset.xhs_read("69db389a000000002103a532", xsec_token="TOKEN")
        self.assertTrue(result["ok"])
        command = run_mock.call_args.args[0]
        self.assertEqual(command[:3], ["/usr/bin/opencli", "xiaohongshu", "note"])
        self.assertIn("69db389a000000002103a532", command[3])
        self.assertIn("xsec_token=TOKEN", command[3])
        self.assertEqual(command[-2:], ["-f", "json"])

        note = result["data"]["note"]
        self.assertEqual(note["id"], "69db389a000000002103a532")
        self.assertEqual(note["title"], "美伊谈判破裂，一场没有赢家的博弈")
        self.assertEqual(note["author"], "眀洞四方")
        self.assertEqual(note["media_type"], "video")
        self.assertEqual(note["stats"]["likes"], 14)
        self.assertEqual(note["url"], "https://www.xiaohongshu.com/explore/69db389a000000002103a532")
        self.assertIn("美伊谈判破裂，一场没有赢家的博弈", note["content_text"])
        self.assertIn("Tags: #国际新闻[话题]#", note["content_text"])

    def test_xhs_read_rejects_truncated_url_before_cli_call(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch("deepfind.tools.subprocess.run") as run_mock:
            result = toolset.xhs_read("https://www.xiaohongshu.com/explore/6a169bc8...")
        self.assertFalse(result["ok"])
        self.assertEqual(result["tool"], "xhs_read")
        self.assertEqual(result["error_code"], "invalid_ref")
        self.assertIn("truncated", result["error"])
        run_mock.assert_not_called()

    def test_xhs_read_empty_note_without_token_requires_xsec_token(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        payload = SimpleNamespace(returncode=0, stdout='{"ok":true,"schema_version":"1","data":{}}', stderr="")
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/xhs"):
            with patch("deepfind.tools.subprocess.run", return_value=payload):
                result = toolset.xhs_read("https://www.xiaohongshu.com/explore/6a169bc80000000007025c7e")
        self.assertFalse(result["ok"])
        self.assertEqual(result["tool"], "xhs_read")
        self.assertEqual(result["error_code"], "xsec_token_required")
        self.assertIn("xsec_token", result["error"])

    def test_xhs_read_passes_explicit_xsec_token_to_cli(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        payload = SimpleNamespace(returncode=0, stdout='{"ok":true,"schema_version":"1","data":[]}', stderr="")
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/opencli"):
            with patch("deepfind.tools.subprocess.run", return_value=payload) as run_mock:
                result = toolset.xhs_read("6a169bc80000000007025c7e", xsec_token="TOKEN")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "invalid_note")
        command = run_mock.call_args.args[0]
        self.assertEqual(command[:3], ["/usr/bin/opencli", "xiaohongshu", "note"])
        self.assertIn("xsec_token=TOKEN", command[3])
        self.assertEqual(command[-2:], ["-f", "json"])

    def test_xhs_read_cmt_normalizes_comment_list(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        # opencli xiaohongshu comments reports a flat list of {"rank", "author", "text", ...}.
        payload = SimpleNamespace(
            returncode=0,
            stdout=dump_json(
                {
                    "ok": True,
                    "schema_version": "1",
                    "data": [
                        {"rank": 1, "author": "Reader", "text": "Top comment", "likes": 5, "time": "2026-05-27", "is_reply": False},
                        {"rank": 2, "author": "Author", "text": "Reply", "likes": 2, "time": "2026-05-27", "is_reply": True, "reply_to": "Top comment"},
                    ],
                }
            ),
            stderr="",
        )
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/opencli"):
            with patch("deepfind.tools.subprocess.run", return_value=payload) as run_mock:
                result = toolset.xhs_read_cmt("note-1", xsec_token="TOKEN")
        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "xhs_read_cmt")
        command = run_mock.call_args.args[0]
        self.assertEqual(command[:3], ["/usr/bin/opencli", "xiaohongshu", "comments"])
        self.assertIn("note-1", command[3])
        self.assertIn("xsec_token=TOKEN", command[3])

        comments = result["data"]
        self.assertEqual(len(comments), 2)
        self.assertEqual(comments[0]["author"], "Reader")
        self.assertEqual(comments[0]["text"], "Top comment")
        self.assertEqual(comments[0]["likes"], 5)
        self.assertFalse(comments[0]["is_reply"])
        self.assertEqual(comments[1]["text"], "Reply")
        self.assertTrue(comments[1]["is_reply"])
        self.assertEqual(comments[1]["reply_to"], "Top comment")

    def test_xhs_read_cmt_passes_cursor_token_and_all_flag(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        payload = SimpleNamespace(
            returncode=0,
            stdout='{"ok":true,"schema_version":"1","data":[]}',
            stderr="",
        )
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/opencli"):
            with patch("deepfind.tools.subprocess.run", return_value=payload) as run_mock:
                result = toolset.xhs_read_cmt("note-1", xsec_token="TOKEN", cursor="CURSOR", fetch_all=True)
        # opencli has no cursor flag; fetch_all maps to the maximum --limit.
        self.assertTrue(result["ok"])
        command = run_mock.call_args.args[0]
        self.assertEqual(command[:3], ["/usr/bin/opencli", "xiaohongshu", "comments"])
        self.assertIn("xsec_token=TOKEN", command[3])
        self.assertNotIn("--cursor", command)
        self.assertEqual(command[-4:], ["--limit", "50", "-f", "json"])

    def test_xhs_read_cmt_empty_payload_without_token_requires_xsec_token(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        payload = SimpleNamespace(returncode=0, stdout='{"ok":true,"schema_version":"1","data":{}}', stderr="")
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/xhs"):
            with patch("deepfind.tools.subprocess.run", return_value=payload):
                result = toolset.xhs_read_cmt("https://www.xiaohongshu.com/explore/note-1")
        self.assertFalse(result["ok"])
        self.assertEqual(result["tool"], "xhs_read_cmt")
        self.assertEqual(result["error_code"], "xsec_token_required")

    def test_xhs_transcribe_full_video_success_payload(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        payload = SimpleNamespace(
            returncode=0,
            stdout=(
                '{"ok":true,"schema_version":"1","data":{"items":[{"id":"note-1","note_card":'
                '{"note_id":"note-1","title":"Talk breakdown","desc":"#tag#","type":"video",'
                '"user":{"nickname":"Analyst","user_id":"user-1"},'
                '"interact_info":{"liked_count":"5","collected_count":"2","comment_count":"1","share_count":"0"},'
                '"video":{"capa":{"duration":42},"media":{"stream":{"h264":[{"master_url":"https://video.example/test.mp4","size":1234}]}}},'
                '"image_list":[{}]}}]}}'
            ),
            stderr="",
        )
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/xhs"):
            with patch("deepfind.tools.subprocess.run", return_value=payload):
                with patch(
                    "deepfind.tools.transcribe_xhs_video",
                    return_value={
                        "note_id": "note-1",
                        "transcript_path": "/tmp/audio/transcripts/xhs/note-1.txt",
                        "transcript": "full spoken transcript",
                    },
                ) as transcribe_mock:
                    result = toolset.xhs_transcribe_full("note-1")
        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "xhs_transcribe_full")
        self.assertEqual(result["data"]["note"]["title"], "Talk breakdown")
        self.assertEqual(result["data"]["transcript_kind"], "audio")
        self.assertEqual(result["data"]["transcript"], "full spoken transcript")
        transcribe_mock.assert_called_once_with(
            "note-1",
            "https://video.example/test.mp4",
            ffmpeg_bin=toolset.settings.ffmpeg_bin,
            asr_model=toolset.settings.asr_model,
            audio_dir=toolset.settings.audio_dir,
            timeout=toolset.settings.subprocess_timeout,
        )

    def test_xhs_transcribe_full_rejects_truncated_url_before_cli_call(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch("deepfind.tools.subprocess.run") as run_mock:
            result = toolset.xhs_transcribe_full("https://www.xiaohongshu.com/explore/6a169bc8...")
        self.assertFalse(result["ok"])
        self.assertEqual(result["tool"], "xhs_transcribe_full")
        self.assertEqual(result["error_code"], "invalid_ref")
        self.assertIn("truncated", result["error"])
        run_mock.assert_not_called()

    def test_xhs_transcribe_full_uses_xsec_token_from_url(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        payload = SimpleNamespace(returncode=0, stdout='{"ok":true,"schema_version":"1","data":{}}', stderr="")
        url = "https://www.xiaohongshu.com/explore/6a169bc80000000007025c7e?xsec_token=TOKEN"
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/xhs"):
            with patch("deepfind.tools.subprocess.run", return_value=payload) as run_mock:
                result = toolset.xhs_transcribe_full(url)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "invalid_note")
        self.assertEqual(run_mock.call_args.args[0], ["/usr/bin/xhs", "read", url, "--xsec-token", "TOKEN", "--json"])

    def test_xhs_transcribe_full_non_video_returns_note_content(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        payload = SimpleNamespace(
            returncode=0,
            stdout=(
                '{"ok":true,"schema_version":"1","data":{"items":[{"id":"note-2","note_card":'
                '{"note_id":"note-2","title":"Field notes","desc":"Long form text body",'
                '"type":"normal","user":{"nickname":"Reporter","user_id":"user-2"},'
                '"interact_info":{"liked_count":"8","collected_count":"1","comment_count":"0","share_count":"0"},'
                '"tag_list":[{"name":"news"}],"image_list":[{}]}}]}}'
            ),
            stderr="",
        )
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/xhs"):
            with patch("deepfind.tools.subprocess.run", return_value=payload):
                with patch("deepfind.tools.transcribe_xhs_video") as transcribe_mock:
                    result = toolset.xhs_transcribe_full("note-2")
        self.assertTrue(result["ok"])
        self.assertEqual(result["data"]["transcript_kind"], "note")
        self.assertEqual(result["data"]["transcript_path"], "")
        self.assertIn("Body: Long form text body", result["data"]["transcript"])
        transcribe_mock.assert_not_called()

    def test_xhs_transcribe_full_video_url_missing_error(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        payload = SimpleNamespace(
            returncode=0,
            stdout=(
                '{"ok":true,"schema_version":"1","data":{"items":[{"id":"note-3","note_card":'
                '{"note_id":"note-3","title":"Video without stream","desc":"#tag#","type":"video",'
                '"user":{"nickname":"Reporter","user_id":"user-3"},'
                '"interact_info":{"liked_count":"1","collected_count":"0","comment_count":"0","share_count":"0"},'
                '"video":{"capa":{"duration":12}},"image_list":[{}]}}]}}'
            ),
            stderr="",
        )
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/xhs"):
            with patch("deepfind.tools.subprocess.run", return_value=payload):
                result = toolset.xhs_transcribe_full("note-3")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "video_unavailable")

    def test_xhs_transcribe_full_download_error(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        payload = SimpleNamespace(
            returncode=0,
            stdout=(
                '{"ok":true,"schema_version":"1","data":{"items":[{"id":"note-4","note_card":'
                '{"note_id":"note-4","title":"Clip","desc":"#tag#","type":"video",'
                '"user":{"nickname":"Analyst","user_id":"user-4"},'
                '"interact_info":{"liked_count":"2","collected_count":"0","comment_count":"0","share_count":"0"},'
                '"video":{"capa":{"duration":18},"media":{"stream":{"h264":[{"master_url":"https://video.example/clip.mp4","size":999}]}}},'
                '"image_list":[{}]}}]}}'
            ),
            stderr="",
        )
        with patch("deepfind.tools.shutil.which", return_value="/usr/bin/xhs"):
            with patch("deepfind.tools.subprocess.run", return_value=payload):
                with patch("deepfind.tools.transcribe_xhs_video", side_effect=XhsDownloadError("failed")):
                    result = toolset.xhs_transcribe_full("note-4")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "download_failed")

    def test_bili_search_enriches_video_results_via_bili_cli(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch("deepfind.tools.resolve_bili_bin", return_value="/usr/bin/bili"):
            with patch("deepfind.tools.shutil.which", side_effect=lambda binary: str(binary)):
                with patch(
                    "deepfind.tools.subprocess.run",
                    side_effect=[
                        SimpleNamespace(
                            returncode=0,
                            stdout=dump_json(
                                {
                                    "items": [
                                        {
                                            "bvid": "BV1jRQxBAERc",
                                            "title": "Search title 1",
                                            "author": "AI效率工具",
                                            "play": "2.7万",
                                            "duration": "20:41",
                                        },
                                        {
                                            "bvid": "BV1bMQwBjETJ",
                                            "title": "Search title 2",
                                            "author": "AI超元域",
                                            "play": "6.8万",
                                            "duration": "13:45",
                                        },
                                    ]
                                }
                            ),
                            stderr="",
                        ),
                        SimpleNamespace(
                            returncode=0,
                            stdout=dump_json(
                                {
                                    "data": {
                                        "video": {
                                            "bvid": "BV1jRQxBAERc",
                                            "title": "Detailed title 1",
                                            "owner": {
                                                "name": "AI效率工具",
                                                "mid": "3546829067127641",
                                            },
                                            "duration": 1241,
                                            "stat": {
                                                "view": "2.7万",
                                                "danmaku": 135,
                                                "like": 608,
                                                "coin": 428,
                                                "favorite": 1501,
                                                "share": 190,
                                            },
                                            "desc": "配套资料见评论区",
                                        }
                                    }
                                }
                            ),
                            stderr="",
                        ),
                        SimpleNamespace(
                            returncode=0,
                            stdout=dump_json(
                                {
                                    "data": {
                                        "video": {
                                            "bvid": "BV1bMQwBjETJ",
                                            "title": "Detailed title 2",
                                            "owner": {
                                                "name": "AI超元域",
                                                "mid": "999",
                                            },
                                            "duration": 825,
                                            "stat": {
                                                "view": "6.8万",
                                                "danmaku": 88,
                                                "like": 456,
                                                "coin": 123,
                                                "favorite": 789,
                                                "share": 12,
                                            },
                                            "desc": "安全防御与迁移",
                                        }
                                    }
                                }
                            ),
                            stderr="",
                        ),
                    ],
                ) as run_mock:
                    result = toolset.bili_search("hermes agent", search_type="video", page=2, limit=2)

        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "bili_search")
        self.assertEqual(result["query"], "hermes agent")
        self.assertEqual(result["search_type"], "video")
        self.assertEqual(result["data"]["enriched_items"], 2)
        self.assertEqual(len(result["data"]["enrichment_errors"]), 0)
        self.assertEqual(
            run_mock.call_args_list[0][0][0],
            [
                "/usr/bin/bili",
                "search",
                "--page",
                "2",
                "--type",
                "video",
                "hermes agent",
                "--json",
            ],
        )
        self.assertEqual(
            run_mock.call_args_list[1][0][0],
            ["/usr/bin/bili", "video", "BV1jRQxBAERc", "--json"],
        )
        self.assertEqual(
            run_mock.call_args_list[2][0][0],
            ["/usr/bin/bili", "video", "BV1bMQwBjETJ", "--json"],
        )
        item = result["data"]["items"][0]
        self.assertEqual(item["bvid"], "BV1jRQxBAERc")
        self.assertEqual(item["title"], "Detailed title 1")
        self.assertEqual(item["uid"], "3546829067127641")
        self.assertEqual(item["duration"], "20:41")
        self.assertEqual(item["duration_seconds"], 1241)
        self.assertEqual(item["play_count"], 27000)
        self.assertEqual(item["danmaku_count"], 135)
        self.assertEqual(item["like_count"], 608)
        self.assertEqual(item["coin_count"], 428)
        self.assertEqual(item["favorite_count"], 1501)
        self.assertEqual(item["share_count"], 190)
        self.assertEqual(item["desc"], "配套资料见评论区")

    def test_bili_search_records_video_enrichment_failures_without_failing_search(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch("deepfind.tools.resolve_bili_bin", return_value="/usr/bin/bili"):
            with patch("deepfind.tools.shutil.which", side_effect=lambda binary: str(binary)):
                with patch(
                    "deepfind.tools.subprocess.run",
                    side_effect=[
                        SimpleNamespace(
                            returncode=0,
                            stdout=dump_json(
                                {
                                    "items": [
                                        {
                                            "bvid": "BV1jRQxBAERc",
                                            "title": "Search title 1",
                                        }
                                    ]
                                }
                            ),
                            stderr="",
                        ),
                        SimpleNamespace(returncode=1, stdout="", stderr="Aborted!"),
                    ],
                ):
                    result = toolset.bili_search("hermes agent", search_type="video", page=1, limit=5)

        self.assertTrue(result["ok"])
        self.assertEqual(result["data"]["enriched_items"], 0)
        self.assertEqual(len(result["data"]["enrichment_errors"]), 1)
        error = result["data"]["enrichment_errors"][0]
        self.assertEqual(error["phase"], "video")
        self.assertEqual(error["bvid"], "BV1jRQxBAERc")
        self.assertEqual(error["index"], 1)
        self.assertEqual(error["error"], "Aborted!")
        self.assertEqual(error["returncode"], 1)

    def test_bili_get_user_videos_uses_supported_flags(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch.dict("deepfind.tools._OPENCLI_REGISTRY_CACHE", {}, clear=True):
            with patch("deepfind.tools.shutil.which", return_value="/usr/bin/opencli"):
                with patch(
                    "deepfind.tools.subprocess.run",
                    side_effect=[
                        SimpleNamespace(
                            returncode=0,
                            stdout=(
                                '[{"command":"bilibili/user-videos","args":['
                                '{"name":"uid","positional":false},'
                                '{"name":"limit","positional":false},'
                                '{"name":"order","positional":false},'
                                '{"name":"page","positional":false}'
                                ']}]'
                            ),
                            stderr="",
                        ),
                        SimpleNamespace(returncode=0, stdout='[{"title":"upload"}]', stderr=""),
                    ],
                ) as run_mock:
                    result = toolset.bili_get_user_videos("946974", order="click", page=3, limit=8)
        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "bili_get_user_videos")
        self.assertEqual(result["uid"], "946974")
        self.assertEqual(result["order"], "click")
        self.assertEqual(
            run_mock.call_args_list[1][0][0],
            [
                "/usr/bin/opencli",
                "bilibili",
                "user-videos",
                "--uid",
                "946974",
                "--limit",
                "8",
                "--order",
                "click",
                "--page",
                "3",
                "-f",
                "json",
            ],
        )

    def test_bili_transcribe_success_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            toolset = Toolset(Settings(api_key="x", model="configured-bili-model", audio_dir=tmpdir))
            fake_client = FakeOpenAIClient([message_response("condensed summary")])
            with patch(
                "deepfind.tools.transcribe_bili_audio",
                return_value={
                    "bili_id": "BV1cgPSzeEj5",
                    "transcript_path": "/tmp/audio/transcripts/BV1cgPSzeEj5.txt",
                    "transcript": "line one\nline two",
                },
            ):
                with patch.object(Settings, "new_client", return_value=fake_client):
                    result = toolset.bili_transcribe(
                        "https://www.bilibili.com/video/BV1cgPSzeEj5",
                        "summarize coverage, gross margin, and profitability",
                    )
        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "bili_transcribe")
        self.assertEqual(result["data"]["bili_id"], "BV1cgPSzeEj5")
        self.assertEqual(result["data"]["summary"], "condensed summary")
        self.assertEqual(result["data"]["transcript"], "condensed summary")
        self.assertEqual(result["data"]["summary_model"], "configured-bili-model")
        self.assertEqual(fake_client.chat.completions.calls[0]["model"], "configured-bili-model")

    def test_bili_transcribe_uses_cache_for_same_bili_id_and_query(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            toolset = Toolset(Settings(api_key="x", audio_dir=tmpdir))
            first_client = FakeOpenAIClient([message_response("cached summary body")])
            with patch(
                "deepfind.tools.transcribe_bili_audio",
                return_value={
                    "bili_id": "BV1cgPSzeEj5",
                    "transcript_path": "/tmp/audio/transcripts/BV1cgPSzeEj5.txt",
                    "transcript": "line one\nline two",
                },
            ) as first_transcribe_mock:
                with patch.object(Settings, "new_client", return_value=first_client):
                    first = toolset.bili_transcribe("BV1cgPSzeEj5", "summarize this video")
            second_client = FakeOpenAIClient([message_response("should not be used")])
            with patch("deepfind.tools.transcribe_bili_audio") as second_transcribe_mock:
                with patch.object(Settings, "new_client", return_value=second_client):
                    second = toolset.bili_transcribe(
                        "https://www.bilibili.com/video/BV1cgPSzeEj5",
                        "  summarize this video  ",
                    )
        self.assertTrue(first["ok"])
        self.assertTrue(second["ok"])
        self.assertEqual(first["data"]["summary"], "cached summary body")
        self.assertEqual(second["data"]["summary"], "cached summary body")
        self.assertEqual(first["data"]["query"], "summarize this video")
        self.assertEqual(second["data"]["query"], "summarize this video")
        first_transcribe_mock.assert_called_once()
        second_transcribe_mock.assert_not_called()
        self.assertEqual(len(first_client.chat.completions.calls), 1)
        self.assertEqual(second_client.chat.completions.calls, [])

    def test_bili_transcribe_full_success_payload(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch(
            "deepfind.tools.transcribe_bili_audio",
            return_value={
                "bili_id": "BV1cgPSzeEj5",
                "transcript_path": "/tmp/audio/transcripts/BV1cgPSzeEj5.txt",
                "transcript": "line one",
            },
        ) as transcribe_mock:
            result = toolset.bili_transcribe_full("https://www.bilibili.com/video/BV1cgPSzeEj5")
        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "bili_transcribe_full")
        self.assertEqual(result["data"]["transcript"], "line one")
        transcribe_mock.assert_called_once_with(
            "https://www.bilibili.com/video/BV1cgPSzeEj5",
            bili_bin=toolset.settings.bili_bin,
            ytdlp_bin=toolset.settings.ytdlp_bin,
            ffmpeg_bin=toolset.settings.ffmpeg_bin,
            asr_model=toolset.settings.asr_model,
            audio_dir=toolset.settings.audio_dir,
            timeout=toolset.settings.subprocess_timeout,
        )

    def test_bili_summary_writes_summary_markdown(self) -> None:
        document = "# 1106 彭博观察\n\n## 摘要\n" + "市场回顾与要点。" * 40 + "\n\n## 结论\n以上。"
        with tempfile.TemporaryDirectory() as tmpdir:
            toolset = Toolset(Settings(api_key="x", model="configured-bili-model", audio_dir=tmpdir))
            fake_client = FakeOpenAIClient(
                [message_response("chunk notes"), message_response(document)]
            )
            with patch(
                "deepfind.tools.transcribe_bili_audio",
                return_value={
                    "bili_id": "BV1cgPSzeEj5",
                    "transcript_path": "/tmp/audio/transcripts/BV1cgPSzeEj5.txt",
                    "transcript": "line one\nline two",
                },
            ):
                with patch.object(Settings, "new_client", return_value=fake_client):
                    result = toolset.bili_summary(
                        "https://www.bilibili.com/video/BV1cgPSzeEj5",
                        title="1106 彭博观察",
                    )
            summary_path = Path(result["data"]["summary_path"])
            self.assertTrue(result["ok"])
            self.assertEqual(result["tool"], "bili_summary")
            self.assertEqual(summary_path.name, "summary.md")
            self.assertEqual(summary_path.parent.name, "text")
            self.assertEqual(summary_path.parent.parent.name, "BV1cgPSzeEj5")
            self.assertTrue(summary_path.is_absolute())
            self.assertTrue(summary_path.is_file())
            self.assertEqual(summary_path.read_text(encoding="utf-8"), result["data"]["summary"])
            self.assertFalse(result["data"]["cached"])

    def test_bili_summary_reuses_existing_summary_file(self) -> None:
        document = "# doc\n\n## 摘要\n" + "正文内容。" * 60 + "\n\n## 结论\n完。"
        with tempfile.TemporaryDirectory() as tmpdir:
            toolset = Toolset(Settings(api_key="x", audio_dir=tmpdir))
            first_client = FakeOpenAIClient(
                [message_response("chunk notes"), message_response(document)]
            )
            with patch(
                "deepfind.tools.transcribe_bili_audio",
                return_value={
                    "bili_id": "BV1cgPSzeEj5",
                    "transcript_path": "/tmp/audio/transcripts/BV1cgPSzeEj5.txt",
                    "transcript": "line one",
                },
            ):
                with patch.object(Settings, "new_client", return_value=first_client):
                    first = toolset.bili_summary("BV1cgPSzeEj5")
            with patch("deepfind.tools.transcribe_bili_audio") as second_transcribe_mock:
                second = toolset.bili_summary("https://www.bilibili.com/video/BV1cgPSzeEj5")
        self.assertTrue(second["ok"])
        self.assertTrue(second["data"]["cached"])
        self.assertEqual(second["data"]["summary"], first["data"]["summary"])
        self.assertEqual(second["data"]["summary_path"], first["data"]["summary_path"])
        second_transcribe_mock.assert_not_called()

    def test_bili_summary_rejects_reasoning_leak_without_writing_file(self) -> None:
        leaked = "We need produce final Chinese Markdown document only. " * 10
        with tempfile.TemporaryDirectory() as tmpdir:
            toolset = Toolset(Settings(api_key="x", audio_dir=tmpdir))
            fake_client = FakeOpenAIClient(
                [message_response("chunk notes"), message_response(leaked)]
            )
            with patch(
                "deepfind.tools.transcribe_bili_audio",
                return_value={
                    "bili_id": "BV1cgPSzeEj5",
                    "transcript_path": "/tmp/audio/transcripts/BV1cgPSzeEj5.txt",
                    "transcript": "line one",
                },
            ):
                with patch.object(Settings, "new_client", return_value=fake_client):
                    result = toolset.bili_summary("BV1cgPSzeEj5")
            written = list(Path(tmpdir).rglob("summary.md"))
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "summary_rejected")
        self.assertEqual(written, [])

    def test_bili_summary_download_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            toolset = Toolset(Settings(api_key="x", audio_dir=tmpdir))
            with patch("deepfind.tools.transcribe_bili_audio", side_effect=BiliDownloadError("failed")):
                result = toolset.bili_summary("BV1cgPSzeEj5")
        self.assertFalse(result["ok"])
        self.assertEqual(result["tool"], "bili_summary")
        self.assertEqual(result["error_code"], "download_failed")

    def test_bili_transcribe_invalid_bili_id_error(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch("deepfind.tools.transcribe_bili_audio", side_effect=InvalidBiliIdError("bad id")):
            result = toolset.bili_transcribe("not a video", "总结这个视频")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "invalid_bili_id")

    def test_bili_transcribe_missing_dependency_error(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch("deepfind.tools.transcribe_bili_audio", side_effect=MissingDependencyError("missing")):
            result = toolset.bili_transcribe("BV1cgPSzeEj5", "总结这个视频")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "missing_dependency")

    def test_bili_transcribe_download_error(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch("deepfind.tools.transcribe_bili_audio", side_effect=BiliDownloadError("failed")):
            result = toolset.bili_transcribe("BV1cgPSzeEj5", "总结这个视频")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "download_failed")

    def test_bili_transcribe_transcription_error(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch("deepfind.tools.transcribe_bili_audio", side_effect=TranscriptionError("failed")):
            result = toolset.bili_transcribe("BV1cgPSzeEj5", "总结这个视频")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "transcription_failed")

    def test_bili_transcribe_rejects_empty_query(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        result = toolset.bili_transcribe("BV1cgPSzeEj5", "   ")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "invalid_query")

    def test_bili_transcribe_summary_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            toolset = Toolset(Settings(api_key="x", audio_dir=tmpdir))
            fake_client = FakeOpenAIClient([message_response("")])
            with patch(
                "deepfind.tools.transcribe_bili_audio",
                return_value={
                    "bili_id": "BV1cgPSzeEj5",
                    "transcript_path": "/tmp/audio/transcripts/BV1cgPSzeEj5.txt",
                    "transcript": "line one",
                },
            ):
                with patch.object(Settings, "new_client", return_value=fake_client):
                    result = toolset.bili_transcribe("BV1cgPSzeEj5", "summarize this video")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "summary_failed")

    def test_youtube_transcribe_success_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            toolset = Toolset(Settings(api_key="x", model="configured-yt-model", audio_dir=tmpdir))
            fake_client = FakeOpenAIClient([message_response("condensed summary")])
            with patch(
                "deepfind.tools.transcribe_youtube_audio",
                return_value={
                    "youtube_id": "dQw4w9WgXcQ",
                    "transcript_path": "/tmp/audio/transcripts/youtube_audio/dQw4w9WgXcQ.txt",
                    "transcript": "line one\nline two",
                },
            ):
                with patch.object(Settings, "new_client", return_value=fake_client):
                    result = toolset.youtube_transcribe(
                        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                        "summarize coverage, gross margin, and profitability",
                    )
        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "youtube_transcribe")
        self.assertEqual(result["data"]["youtube_id"], "dQw4w9WgXcQ")
        self.assertEqual(result["data"]["summary"], "condensed summary")
        self.assertEqual(result["data"]["transcript"], "condensed summary")
        self.assertEqual(result["data"]["summary_model"], "configured-yt-model")
        self.assertEqual(fake_client.chat.completions.calls[0]["model"], "configured-yt-model")

    def test_youtube_transcribe_uses_cache_for_same_youtube_id_and_query(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            toolset = Toolset(Settings(api_key="x", audio_dir=tmpdir))
            first_client = FakeOpenAIClient([message_response("cached summary body")])
            with patch(
                "deepfind.tools.transcribe_youtube_audio",
                return_value={
                    "youtube_id": "dQw4w9WgXcQ",
                    "transcript_path": "/tmp/audio/transcripts/youtube_audio/dQw4w9WgXcQ.txt",
                    "transcript": "line one\nline two",
                },
            ) as first_transcribe_mock:
                with patch.object(Settings, "new_client", return_value=first_client):
                    first = toolset.youtube_transcribe("dQw4w9WgXcQ", "summarize this video")
            second_client = FakeOpenAIClient([message_response("should not be used")])
            with patch("deepfind.tools.transcribe_youtube_audio") as second_transcribe_mock:
                with patch.object(Settings, "new_client", return_value=second_client):
                    second = toolset.youtube_transcribe(
                        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                        "  summarize this video  ",
                    )
        self.assertTrue(first["ok"])
        self.assertTrue(second["ok"])
        self.assertEqual(first["data"]["summary"], "cached summary body")
        self.assertEqual(second["data"]["summary"], "cached summary body")
        self.assertEqual(first["data"]["query"], "summarize this video")
        self.assertEqual(second["data"]["query"], "summarize this video")
        first_transcribe_mock.assert_called_once()
        second_transcribe_mock.assert_not_called()
        self.assertEqual(len(first_client.chat.completions.calls), 1)
        self.assertEqual(second_client.chat.completions.calls, [])

    def test_youtube_transcribe_full_success_payload(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch(
            "deepfind.tools.transcribe_youtube_audio",
            return_value={
                "youtube_id": "dQw4w9WgXcQ",
                "transcript_path": "/tmp/audio/transcripts/youtube_audio/dQw4w9WgXcQ.txt",
                "transcript": "line one",
            },
        ):
            result = toolset.youtube_transcribe_full("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "youtube_transcribe_full")
        self.assertEqual(result["data"]["transcript"], "line one")

    def test_search_x_user_posts_missing_token_returns_error(self) -> None:
        toolset = Toolset(Settings(api_key="x", x_app_bearer_token=""))
        result = toolset.search_x_user_posts("aleabitoreddit")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "missing_token")
        self.assertIn("X_APP_BEARER_TOKEN", result["error"])

    def test_search_x_user_posts_success_returns_posts(self) -> None:
        toolset = Toolset(Settings(api_key="x", x_app_bearer_token="test_bearer_token"))
        
        user_response = SimpleNamespace(
            status_code=200,
            json=lambda: {
                "data": {
                    "id": "123456",
                    "name": "Test User",
                    "username": "aleabitoreddit",
                    "created_at": "2020-01-01T00:00:00.000Z",
                }
            },
            raise_for_status=lambda: None,
        )
        
        posts_response = SimpleNamespace(
            status_code=200,
            json=lambda: {
                "data": [
                    {
                        "id": "1",
                        "text": "First post",
                        "created_at": "2024-01-01T12:00:00.000Z",
                        "public_metrics": {
                            "retweet_count": 10,
                            "like_count": 50,
                        },
                    },
                    {
                        "id": "2",
                        "text": "Second post",
                        "created_at": "2024-01-02T12:00:00.000Z",
                        "public_metrics": {
                            "retweet_count": 5,
                            "like_count": 20,
                        },
                    },
                ],
                "meta": {
                    "result_count": 2,
                    "newest_id": "2",
                    "oldest_id": "1",
                },
            },
            raise_for_status=lambda: None,
        )
        
        class FakeXClient:
            def __enter__(self):
                return self
            
            def __exit__(self, *args):
                pass
            
            def get(self, url, *args, **kwargs):
                return user_response if "users/by/username" in url else posts_response
        
        with patch("deepfind.tools.httpx.Client", return_value=FakeXClient()):
            result = toolset.search_x_user_posts("aleabitoreddit", max_results=50)
        
        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "search_x_user_posts")
        self.assertEqual(result["username"], "aleabitoreddit")
        self.assertEqual(result["user_id"], "123456")
        self.assertEqual(len(result["data"]["posts"]), 2)
        self.assertEqual(result["data"]["posts"][0]["text"], "First post")
        self.assertEqual(result["data"]["meta"]["result_count"], 2)

    def test_search_x_user_posts_user_not_found(self) -> None:
        toolset = Toolset(Settings(api_key="x", x_app_bearer_token="test_bearer_token"))
        
        user_response = SimpleNamespace(status_code=404, raise_for_status=lambda: None)
        
        class FakeXClient:
            def __enter__(self):
                return self
            
            def __exit__(self, *args):
                pass
            
            def get(self, *args, **kwargs):
                return user_response
        
        with patch("deepfind.tools.httpx.Client", return_value=FakeXClient()):
            result = toolset.search_x_user_posts("nonexistentuser")
        
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "user_not_found")
        self.assertIn("not found", result["error"])

    def test_search_x_user_posts_unauthorized(self) -> None:
        toolset = Toolset(Settings(api_key="x", x_app_bearer_token="invalid_token"))
        
        user_response = SimpleNamespace(status_code=401, raise_for_status=lambda: None)
        
        class FakeXClient:
            def __enter__(self):
                return self
            
            def __exit__(self, *args):
                pass
            
            def get(self, *args, **kwargs):
                return user_response
        
        with patch("deepfind.tools.httpx.Client", return_value=FakeXClient()):
            result = toolset.search_x_user_posts("aleabitoreddit")
        
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "unauthorized")
        self.assertIn("Invalid or expired", result["error"])

    def test_search_x_user_posts_empty_username(self) -> None:
        toolset = Toolset(Settings(api_key="x", x_app_bearer_token="test_bearer_token"))
        result = toolset.search_x_user_posts("")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "invalid_username")

    def test_search_x_user_posts_strips_at_symbol(self) -> None:
        toolset = Toolset(Settings(api_key="x", x_app_bearer_token="test_bearer_token"))
        
        user_response = SimpleNamespace(
            status_code=200,
            json=lambda: {"data": {"id": "123", "username": "testuser"}},
            raise_for_status=lambda: None,
        )
        
        posts_response = SimpleNamespace(
            status_code=200,
            json=lambda: {"data": [], "meta": {"result_count": 0}},
            raise_for_status=lambda: None,
        )
        
        calls = []
        
        class FakeXClient:
            def __enter__(self):
                return self
            
            def __exit__(self, *args):
                pass
            
            def get(self, url, *args, **kwargs):
                calls.append(url)
                return user_response if "users/by/username" in url else posts_response
        
        with patch("deepfind.tools.httpx.Client", return_value=FakeXClient()):
            result = toolset.search_x_user_posts("@testuser")
        
        self.assertTrue(result["ok"])
        self.assertIn("/testuser", calls[0])
        self.assertNotIn("/@testuser", calls[0])


    def test_youtube_transcribe_invalid_youtube_id_error(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        result = toolset.youtube_transcribe("not a video", "summarize this video")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "invalid_youtube_id")

    def test_youtube_transcribe_missing_dependency_error(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch(
            "deepfind.tools.transcribe_youtube_audio",
            side_effect=MissingDependencyError("missing"),
        ):
            result = toolset.youtube_transcribe("dQw4w9WgXcQ", "summarize this video")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "missing_dependency")

    def test_youtube_transcribe_download_error(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch(
            "deepfind.tools.transcribe_youtube_audio",
            side_effect=YouTubeDownloadError("failed"),
        ):
            result = toolset.youtube_transcribe("dQw4w9WgXcQ", "summarize this video")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "download_failed")

    def test_youtube_transcribe_transcription_error(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch(
            "deepfind.tools.transcribe_youtube_audio",
            side_effect=TranscriptionError("failed"),
        ):
            result = toolset.youtube_transcribe("dQw4w9WgXcQ", "summarize this video")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "transcription_failed")

    def test_youtube_transcribe_rejects_empty_query(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        result = toolset.youtube_transcribe("dQw4w9WgXcQ", "   ")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "invalid_query")

    def test_youtube_transcribe_summary_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            toolset = Toolset(Settings(api_key="x", audio_dir=tmpdir))
            fake_client = FakeOpenAIClient([message_response("")])
            with patch(
                "deepfind.tools.transcribe_youtube_audio",
                return_value={
                    "youtube_id": "dQw4w9WgXcQ",
                    "transcript_path": "/tmp/audio/transcripts/youtube_audio/dQw4w9WgXcQ.txt",
                    "transcript": "line one",
                },
            ):
                with patch.object(Settings, "new_client", return_value=fake_client):
                    result = toolset.youtube_transcribe("dQw4w9WgXcQ", "summarize this video")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "summary_failed")

    def test_gen_img_success_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            toolset = Toolset(
                Settings(
                    api_key="x",
                    nano_banana_api_key="nb-key",
                    image_dir=tmpdir,
                )
            )
            fake_path = Path(tmpdir) / "image.png"
            with patch(
                "deepfind.tools.generate_image",
                return_value={
                    "prompt": "make art",
                    "model": "gemini-3.1-flash-image-preview",
                    "aspect_ratio": "1:1",
                    "image_size": "2K",
                    "mime_type": "image/png",
                    "image_path": str(fake_path),
                    "response_text": "done",
                },
            ):
                result = toolset.gen_img("make art")
        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "gen_img")
        self.assertEqual(result["data"]["image_path"], str(fake_path))

    def test_gen_img_missing_api_key_error(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch("deepfind.tools.generate_image", side_effect=MissingImageApiKeyError("missing")):
            result = toolset.gen_img("make art")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "missing_api_key")

    def test_gen_img_generation_error(self) -> None:
        toolset = Toolset(Settings(api_key="x", nano_banana_api_key="nb-key"))
        with patch("deepfind.tools.generate_image", side_effect=ImageGenerationError("failed")):
            result = toolset.gen_img("make art")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "generation_failed")

    def test_gen_slides_success_payload(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_path = Path(tmpdir) / "deck.html"
            with patch(
                "deepfind.tools.generate_slides",
                return_value={
                    "title": "AI Briefing",
                    "slide_count": 3,
                    "html_path": str(fake_path),
                },
            ):
                result = toolset.gen_slides("make deck", slide_count=3)
        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "gen_slides")
        self.assertEqual(result["data"]["html_path"], str(fake_path))
        self.assertEqual(result["data"]["slide_count"], 3)

    def test_gen_slides_generation_error(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch("deepfind.tools.generate_slides", side_effect=SlideGenerationError("failed")):
            result = toolset.gen_slides("make deck")
        self.assertFalse(result["ok"])
        self.assertEqual(result["tool"], "gen_slides")
        self.assertEqual(result["error_code"], "generation_failed")

    def test_send_kindle_passes_settings_and_accepts_single_path(self) -> None:
        toolset = Toolset(
            Settings(
                api_key="x",
                smtp_host="smtp.qq.com",
                smtp_port=465,
                smtp_user="me@qq.com",
                smtp_password="code",
                kindle_email="me@free.kindle.com",
            )
        )
        with patch("deepfind.tools.send_to_kindle", return_value={"to": "me@free.kindle.com"}) as sender:
            result = toolset.send_kindle("tmp/report.pdf")

        self.assertTrue(result["ok"])
        self.assertEqual(result["tool"], "send_kindle")
        args, kwargs = sender.call_args
        self.assertEqual(args[0], ["tmp/report.pdf"])
        self.assertEqual(kwargs["recipient"], "me@free.kindle.com")
        self.assertEqual(kwargs["username"], "me@qq.com")
        self.assertEqual(kwargs["password"], "code")

    def test_send_kindle_override_recipient(self) -> None:
        toolset = Toolset(Settings(api_key="x", kindle_email="default@free.kindle.com"))
        with patch("deepfind.tools.send_to_kindle", return_value={}) as sender:
            toolset.send_kindle(["a.pdf"], to="other@free.kindle.com")
        self.assertEqual(sender.call_args.kwargs["recipient"], "other@free.kindle.com")

    def test_send_kindle_title_passed_through_and_used_as_subject(self) -> None:
        toolset = Toolset(Settings(api_key="x", kindle_email="me@free.kindle.com"))
        with patch("deepfind.tools.send_to_kindle", return_value={}) as sender:
            toolset.send_kindle(["a.pdf"], title="  My Report  ")
        kwargs = sender.call_args.kwargs
        self.assertEqual(kwargs["title"], "My Report")
        self.assertEqual(kwargs["subject"], "My Report")

    def test_send_kindle_explicit_subject_wins(self) -> None:
        toolset = Toolset(Settings(api_key="x", kindle_email="me@free.kindle.com"))
        with patch("deepfind.tools.send_to_kindle", return_value={}) as sender:
            toolset.send_kindle(["a.pdf"], subject="convert", title="My Report")
        kwargs = sender.call_args.kwargs
        self.assertEqual(kwargs["title"], "My Report")
        self.assertEqual(kwargs["subject"], "convert")

    def test_send_kindle_title_in_tool_schema(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        spec = next(
            item for item in toolset.specs() if item["function"]["name"] == "send_kindle"
        )
        self.assertIn("title", spec["function"]["parameters"]["properties"])

    def test_send_kindle_missing_config_error(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch(
            "deepfind.tools.send_to_kindle",
            side_effect=MissingKindleConfigError("Set KINDLE_EMAIL in .env to use send_kindle."),
        ):
            result = toolset.send_kindle(["a.pdf"])
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "missing_config")

    def test_send_kindle_send_failure(self) -> None:
        toolset = Toolset(Settings(api_key="x"))
        with patch("deepfind.tools.send_to_kindle", side_effect=KindleSendError("SMTP send failed: boom")):
            result = toolset.send_kindle(["a.pdf"])
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "send_failed")
