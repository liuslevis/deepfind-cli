from __future__ import annotations

import argparse
import json
import logging
import os
import secrets
import time
from pathlib import Path
import torch

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware

from .chat_store import repo_root
from .web_models import (
    ChatDetailResponse,
    ChatListResponse,
    CreateChatRequest,
    CreateChatResponse,
    HealthResponse,
    ProgressEvent,
    SendMessageRequest,
)
from .config import SettingsError, _load_dotenv
from .web_service import DeepFindWebService
from .web_session import (
    SESSION_COOKIE,
    SESSION_TTL_SECONDS,
    is_same_origin_request,
    issue_session,
    session_cookie_secure,
    verify_session,
)

_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

# Load .env file at module import time
_load_dotenv()

logger = logging.getLogger("uvicorn.error")


def _web_dist_dir() -> Path:
    configured_dir = (os.environ.get("DEEPFIND_WEB_DIST_DIR") or "").strip()
    if configured_dir:
        return Path(configured_dir).expanduser().resolve()
    return repo_root() / "web" / "dist"


def _configured_token() -> str:
    return (os.environ.get("DEEPFIND_WEB_TOKEN") or "").strip()


def require_auth(request: Request) -> None:
    token = _configured_token()
    if not token:
        return
    authorization = request.headers.get("authorization") or ""
    if authorization[:7].lower() == "bearer ":
        provided = authorization[7:].strip()
        if provided and secrets.compare_digest(provided.encode("utf-8"), token.encode("utf-8")):
            return
        raise HTTPException(status_code=401, detail="unauthorized")
    if verify_session(request.cookies.get(SESSION_COOKIE), token, time.time()):
        if request.method in _SAFE_METHODS or is_same_origin_request(request):
            return
        raise HTTPException(status_code=403, detail="cross-origin request rejected")
    raise HTTPException(status_code=401, detail="unauthorized")


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        # SAMEORIGIN allows the app's own iframe artifacts to load
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=()"
        return response


def _allowed_origins() -> list[str]:
    raw = (os.environ.get("DEEPFIND_CORS_ORIGINS") or "").strip()
    if raw:
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    if _configured_token():
        return []
    return ["*"]


def _encode_sse(event: ProgressEvent) -> str:
    payload = json.dumps(
        {
            "timestamp": event.timestamp,
            "data": event.data,
        },
        ensure_ascii=False,
    )
    return f"event: {event.type}\ndata: {payload}\n\n"


def build_app(service: DeepFindWebService | None = None) -> FastAPI:
    app = FastAPI(title="DeepFind Web")

    origins = _allowed_origins()
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Content-Type", "Authorization", "Accept"],
        )

    app.add_middleware(SecurityHeadersMiddleware)
    app.state.service = service or DeepFindWebService()

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        requires_token = bool(_configured_token())
        return HealthResponse(
            ok=True,
            service="deepfind-web",
            local_model=app.state.service.local_model_info(),
            requires_token=requires_token,
        )

    @app.post("/api/session", status_code=204)
    def create_session(request: Request) -> Response:
        token = _configured_token()
        response = Response(status_code=204)
        if not token:
            return response
        authorization = request.headers.get("authorization") or ""
        provided = authorization[7:].strip() if authorization[:7].lower() == "bearer " else ""
        if not provided or not secrets.compare_digest(provided.encode("utf-8"), token.encode("utf-8")):
            raise HTTPException(status_code=401, detail="unauthorized")
        response.set_cookie(
            SESSION_COOKIE,
            issue_session(token, time.time()),
            max_age=SESSION_TTL_SECONDS,
            path="/",
            secure=session_cookie_secure(),
            httponly=True,
            samesite="strict",
        )
        return response

    @app.delete("/api/session", status_code=204)
    def delete_session() -> Response:
        response = Response(status_code=204)
        response.delete_cookie(
            SESSION_COOKIE,
            path="/",
            secure=session_cookie_secure(),
            httponly=True,
            samesite="strict",
        )
        return response

    @app.get("/api/chats", response_model=ChatListResponse)
    def list_chats(_auth: None = Depends(require_auth)) -> ChatListResponse:
        return ChatListResponse(
            chats=app.state.service.list_chats(),
            local_model=app.state.service.local_model_info(),
            tools=app.state.service.tool_options(),
        )

    @app.post("/api/chats", response_model=CreateChatResponse)
    def create_chat(payload: CreateChatRequest | None = None, _auth: None = Depends(require_auth)) -> CreateChatResponse:
        chat = app.state.service.create_chat(title=payload.title if payload else None)
        return CreateChatResponse(chat=chat)

    @app.get("/api/chats/{chat_id}", response_model=ChatDetailResponse)
    def get_chat(chat_id: str, _auth: None = Depends(require_auth)) -> ChatDetailResponse:
        try:
            chat = app.state.service.get_chat(chat_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"chat not found: {chat_id}") from exc
        return ChatDetailResponse(chat=chat, running=app.state.service.is_running(chat_id))

    @app.delete("/api/chats/{chat_id}", status_code=204)
    def delete_chat(chat_id: str, _auth: None = Depends(require_auth)) -> Response:
        try:
            app.state.service.delete_chat(chat_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"chat not found: {chat_id}") from exc
        return Response(status_code=204)

    @app.post("/api/chats/{chat_id}/messages/stream")
    def stream_message(chat_id: str, payload: SendMessageRequest, _auth: None = Depends(require_auth)) -> StreamingResponse:
        try:
            stream = app.state.service.stream_message(
                chat_id,
                payload.content,
                payload.mode,
                payload.model_target,
                deep_mode=payload.deep_mode,
                research_mode=payload.research_mode,
                selected_tools=payload.selected_tools,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"chat not found: {chat_id}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except SettingsError as exc:
            return PlainTextResponse(str(exc), status_code=400)
        return StreamingResponse(
            (_encode_sse(event) for event in stream),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/files")
    def get_file(path: str = Query(...), _auth: None = Depends(require_auth)) -> FileResponse:
        try:
            resolved = app.state.service.resolve_file_path(path)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        root = repo_root().resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="path is outside the repository") from exc
        if not resolved.is_file():
            raise HTTPException(status_code=404, detail="file not found")
        if resolved.suffix.lower() in {".html", ".htm"}:
            # Generated HTML runs in an opaque origin so it cannot call the API as the user.
            return FileResponse(resolved, headers={"Content-Security-Policy": "sandbox allow-scripts"})
        return FileResponse(resolved)

    @app.get("/api/rag/files")
    def get_rag_file(citation: str = Query(...), _auth: None = Depends(require_auth)) -> FileResponse:
        try:
            resolved = app.state.service.resolve_rag_document(citation)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not resolved.is_file():
            raise HTTPException(status_code=404, detail="RAG document not found")
        return FileResponse(
            resolved,
            filename=resolved.name,
            content_disposition_type="attachment",
        )

    dist_dir = _web_dist_dir()
    if dist_dir.exists():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="web")
    else:
        @app.get("/", include_in_schema=False)
        def landing() -> PlainTextResponse:
            return PlainTextResponse("DeepFind Web API is running. Build ./web to serve the UI here.")

    return app


def create_app() -> FastAPI:
    return build_app()


def main(argv: list[str] | None = None) -> int:
    logger.info("PyTorch CUDA available: %s", torch.cuda.is_available())

    parser = argparse.ArgumentParser(prog="deepfind-web")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=62000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args(argv)

    import uvicorn

    uvicorn.run(
        "deepfind.web_api:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
