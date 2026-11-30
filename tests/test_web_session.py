from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from deepfind.chat_store import ChatStore
from deepfind.web_api import build_app
from deepfind.web_service import DeepFindWebService
from deepfind.web_session import issue_session, verify_session
from tests.test_web_api import FakeApp

TOKEN = "test-token"
BEARER = {"Authorization": f"Bearer {TOKEN}"}


class WebSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        env = patch.dict(
            "os.environ",
            {
                "DEEPFIND_WEB_TOKEN": TOKEN,
                "DEEPFIND_TRUSTED_ORIGINS": "",
                "DEEPFIND_SESSION_COOKIE_SECURE": "1",
            },
            clear=False,
        )
        env.start()
        self.addCleanup(env.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.service = DeepFindWebService(
            store=ChatStore(Path(tmp.name)),
            app_factory=lambda progress: FakeApp(progress),
        )
        # Secure cookies are only replayed over https.
        self.client = TestClient(build_app(self.service), base_url="https://testserver")

    def login(self) -> None:
        self.assertEqual(self.client.post("/api/session", headers=BEARER).status_code, 204)

    def test_s01_post_session_sets_signed_httponly_cookie(self) -> None:
        response = self.client.post("/api/session", headers=BEARER)
        self.assertEqual(response.status_code, 204)
        set_cookie = response.headers["set-cookie"].lower()
        for attr in ("deepfind_session=", "httponly", "secure", "samesite=strict", "path=/", "max-age=2592000"):
            self.assertIn(attr, set_cookie)
        self.assertNotIn(TOKEN, response.headers["set-cookie"])

    def test_s02_wrong_bearer_is_rejected_without_cookie(self) -> None:
        response = self.client.post("/api/session", headers={"Authorization": "Bearer wrong"})
        self.assertEqual(response.status_code, 401)
        self.assertNotIn("set-cookie", response.headers)

    def test_s03_cookie_authenticates_get(self) -> None:
        self.assertEqual(self.client.get("/api/chats").status_code, 401)
        self.login()
        self.assertEqual(self.client.get("/api/chats").status_code, 200)

    def test_s04_cookie_post_requires_same_origin(self) -> None:
        self.login()
        cross = self.client.post(
            "/api/chats",
            json={},
            headers={"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(cross.status_code, 403)
        same = self.client.post("/api/chats", json={}, headers={"Sec-Fetch-Site": "same-origin"})
        self.assertEqual(same.status_code, 200)
        missing = self.client.post("/api/chats", json={})
        self.assertEqual(missing.status_code, 403)
        same_host = self.client.post("/api/chats", json={}, headers={"Origin": "https://testserver"})
        self.assertEqual(same_host.status_code, 200)

    def test_s04_forwarded_host_and_trusted_origins(self) -> None:
        self.login()
        forwarded = self.client.post(
            "/api/chats",
            json={},
            headers={"Origin": "https://mac.tail1.ts.net", "X-Forwarded-Host": "mac.tail1.ts.net"},
        )
        self.assertEqual(forwarded.status_code, 200)
        with patch.dict("os.environ", {"DEEPFIND_TRUSTED_ORIGINS": "https://a.example, https://b.example"}):
            trusted = self.client.post("/api/chats", json={}, headers={"Origin": "https://b.example"})
            self.assertEqual(trusted.status_code, 200)
            untrusted = self.client.post("/api/chats", json={}, headers={"Origin": "https://c.example"})
            self.assertEqual(untrusted.status_code, 403)

    def test_s05_rotating_token_invalidates_session(self) -> None:
        self.login()
        with patch.dict("os.environ", {"DEEPFIND_WEB_TOKEN": "rotated"}):
            self.assertEqual(self.client.get("/api/chats").status_code, 401)

    def test_s06_file_endpoints_require_auth(self) -> None:
        self.assertEqual(self.client.get("/api/files", params={"path": "README.md"}).status_code, 401)
        self.assertEqual(self.client.get("/api/rag/files", params={"citation": "x"}).status_code, 401)

    def test_s07_verify_session_rejects_expired_or_tampered_values(self) -> None:
        value = issue_session(TOKEN, now=1000.0, ttl=60)
        self.assertTrue(verify_session(value, TOKEN, now=1059.0))
        self.assertFalse(verify_session(value, TOKEN, now=1061.0))
        self.assertFalse(verify_session(value, "other", now=1001.0))
        version, expires, signature = value.split(".")
        self.assertFalse(verify_session(f"{version}.{int(expires) + 100}.{signature}", TOKEN, now=1001.0))
        self.assertFalse(verify_session(value[:-1] + ("0" if value[-1] != "0" else "1"), TOKEN, now=1001.0))
        for bad in (None, "", "garbage", "v1.x.y", "v2.2000.abc"):
            self.assertFalse(verify_session(bad, TOKEN, now=1001.0))

    def test_s08_delete_session_logs_out(self) -> None:
        self.login()
        response = self.client.delete("/api/session", headers={"Sec-Fetch-Site": "same-origin"})
        self.assertEqual(response.status_code, 204)
        self.assertEqual(self.client.get("/api/chats").status_code, 401)

    def test_s09_bearer_requests_skip_origin_check(self) -> None:
        response = self.client.post("/api/chats", json={}, headers=BEARER)
        self.assertEqual(response.status_code, 200)

    def test_s10_no_token_configured_keeps_open_access(self) -> None:
        with patch.dict("os.environ", {"DEEPFIND_WEB_TOKEN": ""}):
            self.assertEqual(self.client.get("/api/chats").status_code, 200)
            self.assertEqual(self.client.post("/api/chats", json={}).status_code, 200)
            response = self.client.post("/api/session")
            self.assertEqual(response.status_code, 204)
            self.assertNotIn("set-cookie", response.headers)

    def test_insecure_cookie_opt_out(self) -> None:
        with patch.dict("os.environ", {"DEEPFIND_SESSION_COOKIE_SECURE": "0"}):
            response = self.client.post("/api/session", headers=BEARER)
        self.assertNotIn("secure", response.headers["set-cookie"].lower())


if __name__ == "__main__":
    unittest.main()
