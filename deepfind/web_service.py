from __future__ import annotations

import inspect
import os
import re
from functools import lru_cache
from pathlib import Path
from threading import Lock, Thread
from urllib.parse import quote, unquote, urlsplit
from uuid import uuid4

from .chat_store import ChatStore, repo_root, summarize_text, utc_now
from .config import Settings, SettingsError
from .json_utils import try_load_json
from .local_runtime import detect_local_model
from .models import ChatMessage, WorkerReport
from .orchestrator import DeepFind
from .tools import Toolset
from .web_models import (
    ArtifactKind,
    ArtifactLink,
    CitationLink,
    ChatMode,
    DEFAULT_MODEL_TARGET,
    KeyPoint,
    LocalModelInfo,
    ModelTarget,
    ResearchMode,
    ToolOption,
    TurnResult,
    WebChatDetail,
    WebMessage,
)
from .web_progress import ToolObservation, WebProgress

_URL_RE = re.compile(r"https?://[^\s<>\"]+")
_DEFAULT_MAX_ITER_PER_AGENT = 50
_LIST_TOOL_COMMAND = "/list-tool"
_SLASH_COMMANDS: tuple[tuple[str, str], ...] = (
    (_LIST_TOOL_COMMAND, "List all available tools and their descriptions."),
)


def mode_to_agent_count(mode: ChatMode) -> int:
    return 1 if mode == "fast" else 4


def model_target_label(model_target: ModelTarget, settings: Settings) -> str:
    return settings.local_model if model_target == "gpu" else settings.model


def chunk_text(text: str, width: int = 180) -> list[str]:
    if not text:
        return [""]
    return [text[index : index + width] for index in range(0, len(text), width)]


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for item in items:
        clean = item.strip().rstrip(").,")
        if not clean or clean in seen:
            continue
        seen.add(clean)
        unique.append(clean)
    return unique


def _extract_urls_from_text(text: str) -> list[str]:
    return _URL_RE.findall(text or "")


def _extract_urls_from_value(value: object) -> list[str]:
    urls: list[str] = []
    if isinstance(value, str):
        return _extract_urls_from_text(value)
    if isinstance(value, dict):
        for item in value.values():
            urls.extend(_extract_urls_from_value(item))
    elif isinstance(value, list):
        for item in value:
            urls.extend(_extract_urls_from_value(item))
    return urls


def _path_from_value(value: object, key: str) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        raw = value.get(key)
        if isinstance(raw, str) and raw.strip():
            found.append(raw)
        for item in value.values():
            found.extend(_path_from_value(item, key))
    elif isinstance(value, list):
        for item in value:
            found.extend(_path_from_value(item, key))
    return found


def _overview_from_envelope(envelope: dict[str, object] | None) -> str:
    if not isinstance(envelope, dict):
        return ""
    lead = envelope.get("lead")
    if not isinstance(lead, dict):
        return ""
    return str(lead.get("overview_md") or "").strip()


def _normalize_string_list(value: object) -> list[str]:
    values: list[str] = []
    if not isinstance(value, list):
        return values
    for item in value:
        text = str(item).strip()
        if text:
            values.append(text)
    return _dedupe_keep_order(values)


def _key_points_from_envelope(envelope: dict[str, object] | None) -> list[KeyPoint]:
    if not isinstance(envelope, dict):
        return []
    lead = envelope.get("lead")
    if not isinstance(lead, dict):
        return []
    raw_points = lead.get("key_points")
    if not isinstance(raw_points, list):
        return []

    points: list[KeyPoint] = []
    for item in raw_points:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        points.append(
            KeyPoint(
                text=text,
                citation_ids=_normalize_string_list(item.get("citation_ids")),
                confidence=str(item.get("confidence") or "medium").strip() or "medium",
            )
        )
    return points


def _citations_from_envelope(envelope: dict[str, object] | None) -> list[CitationLink]:
    if not isinstance(envelope, dict):
        return []
    raw_citations = envelope.get("citations_dedup")
    if not isinstance(raw_citations, list):
        return []

    citations: list[CitationLink] = []
    seen: set[str] = set()
    for item in raw_citations:
        if not isinstance(item, dict):
            continue
        citation_id = str(item.get("id") or "").strip()
        canonical_url = str(item.get("canonical_url") or item.get("url") or "").strip()
        url = str(item.get("url") or canonical_url).strip()
        if not citation_id or not canonical_url or not url or citation_id in seen:
            continue
        seen.add(citation_id)
        citations.append(
            CitationLink(
                id=citation_id,
                canonical_url=canonical_url,
                url=url,
                title=str(item.get("title") or "").strip(),
                publisher=str(item.get("publisher") or "").strip(),
            )
        )
    return citations


def _local_model_info(settings: Settings) -> LocalModelInfo:
    status = detect_local_model(settings)
    return LocalModelInfo(
        available=status.available,
        backend=status.backend,
        model=status.model,
        base_url=status.base_url,
        reason=status.reason,
        gpu={
            "available": status.gpu.available,
            "name": status.gpu.name,
            "memory_total_mb": status.gpu.memory_total_mb,
        },
    )


_DEFAULT_DISABLED_TOOLS = frozenset({"gen_img", "gen_slides", "zhihu_search", "x_search"})
_DEFAULT_DISABLED_TOOL_PREFIXES = ("xhs_", "boss_")


def _tool_default_enabled(name: str) -> bool:
    return name not in _DEFAULT_DISABLED_TOOLS and not name.startswith(_DEFAULT_DISABLED_TOOL_PREFIXES)


@lru_cache(maxsize=2)
def _tool_catalog() -> tuple[tuple[str, str, tuple[str, ...]], ...]:
    catalog: list[tuple[str, str, tuple[str, ...]]] = []
    for item in Toolset.catalog_specs(Settings.from_env(require_api_key=False)):
        if not isinstance(item, dict):
            continue
        function_spec = item.get("function")
        if not isinstance(function_spec, dict):
            continue
        name = str(function_spec.get("name", "")).strip()
        description = str(function_spec.get("description", "")).strip()
        parameters_spec = function_spec.get("parameters")
        properties = parameters_spec.get("properties") if isinstance(parameters_spec, dict) else None
        parameters = tuple(str(parameter) for parameter in properties) if isinstance(properties, dict) else ()
        if name and description:
            catalog.append((name, description, parameters))
    return tuple(catalog)


def _tool_catalog_markdown(
    enabled_tools: list[str] | None = None,
) -> str:
    tools = _tool_catalog()
    if enabled_tools is not None:
        enabled = set(enabled_tools)
        tools = tuple(tool for tool in tools if tool[0] in enabled)
    if not tools:
        return "No tools are currently available."
    lines = [f"- `{name}`: {description}" for name, description, _parameters in tools]
    return "Available tools:\n\n" + "\n".join(lines)


def _unknown_command_markdown(query: str) -> str:
    lines = [f"- `{name}`: {description}" for name, description in _SLASH_COMMANDS]
    return (
        f"Unknown slash command `{query}`.\n\n"
        "Available slash commands:\n\n"
        + "\n".join(lines)
    )


class DeepFindWebService:
    def __init__(
        self,
        store: ChatStore | None = None,
        *,
        app_factory=None,
        max_iter_per_agent: int = _DEFAULT_MAX_ITER_PER_AGENT,
    ) -> None:
        self.store = store or ChatStore()
        self.app_factory = app_factory
        self.max_iter_per_agent = max_iter_per_agent
        self._repo_root = repo_root()
        self._running: dict[str, int] = {}
        self._running_lock = Lock()

    def list_chats(self):
        return self.store.list_chats()

    def local_model_info(self) -> LocalModelInfo:
        return _local_model_info(Settings.from_env(require_api_key=False))

    def tool_options(self) -> list[ToolOption]:
        return [
            ToolOption(
                name=name,
                description=description,
                parameters=list(parameters),
                default_enabled=_tool_default_enabled(name),
            )
            for name, description, parameters in _tool_catalog()
        ]

    def is_running(self, chat_id: str) -> bool:
        with self._running_lock:
            return self._running.get(chat_id, 0) > 0

    def _mark_running(self, chat_id: str) -> None:
        with self._running_lock:
            self._running[chat_id] = self._running.get(chat_id, 0) + 1

    def _mark_finished(self, chat_id: str) -> None:
        with self._running_lock:
            remaining = self._running.get(chat_id, 0) - 1
            if remaining > 0:
                self._running[chat_id] = remaining
            else:
                self._running.pop(chat_id, None)

    def create_chat(self, title: str | None = None) -> WebChatDetail:
        return self.store.create_chat(title=title)

    def get_chat(self, chat_id: str) -> WebChatDetail:
        return self.store.get_chat(chat_id)

    def delete_chat(self, chat_id: str) -> None:
        self.store.delete_chat(chat_id)

    def stream_message(
        self,
        chat_id: str,
        content: str,
        mode: ChatMode,
        model_target: ModelTarget = DEFAULT_MODEL_TARGET,
        *,
        deep_mode: bool = False,
        research_mode: ResearchMode | None = None,
        selected_tools: list[str] | None = None,
    ):
        query = content.strip()
        if not query:
            raise ValueError("message content must not be empty")

        settings = self._settings_for_target(model_target)
        model_label = model_target_label(model_target, settings)
        resolved_research_mode: ResearchMode = (
            research_mode
            if research_mode is not None
            else ("deep_research" if deep_mode else "research")
        )
        enabled_tools = self._validated_selected_tools(selected_tools)
        chat = self.get_chat(chat_id)
        prior_transcript = self._messages_to_transcript(chat.messages)
        updated_chat = chat.model_copy(deep=True)
        user_message = WebMessage(
            id=f"msg_{uuid4().hex}",
            role="user",
            content=query,
            created_at=utc_now(),
            mode=mode,
            research_mode=resolved_research_mode,
            model_target=model_target,
            model_label=model_label,
        )
        updated_chat.messages.append(user_message)
        updated_chat.title = self._next_title(updated_chat, fallback=query)
        updated_chat.updated_at = user_message.created_at
        self.store.save_chat(updated_chat)

        command_result = self._build_slash_command_result(
            query,
            mode,
            model_target=model_target,
            model_label=model_label,
            research_mode=resolved_research_mode,
            enabled_tools=enabled_tools,
        )
        if command_result is not None:
            assistant_message = self._save_assistant_message(chat_id, command_result)
            progress = WebProgress()
            progress.emit_answer_final(command_result)
            progress.emit_done(
                {
                    "chat_id": chat_id,
                    "assistant_message_id": assistant_message.id,
                }
            )
            progress.close()
            return progress.iter_events()

        progress = WebProgress()

        def run_turn() -> None:
            try:
                app = self._app_for_settings(
                    progress,
                    settings,
                    enabled_tools=enabled_tools,
                )
                envelope: dict[str, object] | None = None
                if resolved_research_mode == "chat":
                    if not hasattr(app, "_run_chat_turn"):
                        raise RuntimeError("configured app does not support Chat mode")
                    answer = app._run_chat_turn(
                        query=query,
                        transcript=prior_transcript,
                        max_iter_per_agent=self.max_iter_per_agent,
                    )
                    reports = []
                elif hasattr(app, "_run_turn_structured"):
                    envelope, reports = app._run_turn_structured(
                        query=query,
                        transcript=prior_transcript,
                        num_agent=mode_to_agent_count(mode),
                        max_iter_per_agent=self.max_iter_per_agent,
                        long_report_mode=resolved_research_mode == "deep_research",
                    )
                    answer = _overview_from_envelope(envelope)
                else:
                    answer, reports = app._run_turn_detailed(
                        query=query,
                        transcript=prior_transcript,
                        num_agent=mode_to_agent_count(mode),
                        max_iter_per_agent=self.max_iter_per_agent,
                        long_report_mode=resolved_research_mode == "deep_research",
                    )
                turn_result = self._build_turn_result(
                    answer=answer,
                    reports=reports,
                    observations=list(progress.tool_outputs),
                    mode=mode,
                    research_mode=resolved_research_mode,
                    envelope=envelope,
                    model_target=model_target,
                    model_label=model_label,
                )
                assistant_message = self._save_assistant_message(chat_id, turn_result)

                for delta in chunk_text(turn_result.answer_markdown):
                    progress.emit_answer_delta(delta)
                progress.emit_answer_final(turn_result)
                progress.emit_done(
                    {
                        "chat_id": chat_id,
                        "assistant_message_id": assistant_message.id,
                    }
                )
            except Exception as exc:
                progress.emit_error(str(exc))
                progress.emit_done({"chat_id": chat_id})
            finally:
                self._mark_finished(chat_id)
                progress.close()

        self._mark_running(chat_id)
        try:
            Thread(target=run_turn, daemon=True).start()
        except BaseException:
            self._mark_finished(chat_id)
            raise
        return progress.iter_events()

    def _build_slash_command_result(
        self,
        query: str,
        mode: ChatMode,
        *,
        model_target: ModelTarget,
        model_label: str,
        research_mode: ResearchMode,
        enabled_tools: list[str] | None = None,
    ) -> TurnResult | None:
        if not query.startswith("/"):
            return None
        if query.lower() == _LIST_TOOL_COMMAND:
            answer = _tool_catalog_markdown(enabled_tools)
        else:
            answer = _unknown_command_markdown(query)
        return TurnResult(
            answer_markdown=answer,
            sources=[],
            artifacts=[],
            mode=mode,
            research_mode=research_mode,
            model_target=model_target,
            model_label=model_label,
        )

    def _save_assistant_message(self, chat_id: str, turn_result: TurnResult) -> WebMessage:
        assistant_message = WebMessage(
            id=f"msg_{uuid4().hex}",
            role="assistant",
            content=turn_result.answer_markdown,
            created_at=utc_now(),
            mode=turn_result.mode,
            research_mode=turn_result.research_mode,
            sources=turn_result.sources,
            artifacts=turn_result.artifacts,
            key_points=turn_result.key_points,
            citations=turn_result.citations,
            model_target=turn_result.model_target,
            model_label=turn_result.model_label,
        )
        latest_chat = self.get_chat(chat_id).model_copy(deep=True)
        latest_chat.messages.append(assistant_message)
        latest_chat.updated_at = assistant_message.created_at
        self.store.save_chat(latest_chat)
        return assistant_message

    def _build_turn_result(
        self,
        *,
        answer: str,
        reports: list[WorkerReport],
        observations: list[ToolObservation],
        mode: ChatMode,
        research_mode: ResearchMode = "research",
        envelope: dict[str, object] | None = None,
        model_target: ModelTarget = DEFAULT_MODEL_TARGET,
        model_label: str = "",
    ) -> TurnResult:
        urls: list[str] = []
        urls.extend(_extract_urls_from_text(answer))
        for report in reports:
            urls.extend(_extract_urls_from_value(report.parsed))
            urls.extend(_extract_urls_from_text(report.text))
        artifacts = self._build_artifacts(observations)
        for observation in observations:
            parsed = try_load_json(observation.output)
            urls.extend(_extract_urls_from_value(parsed))
        return TurnResult(
            answer_markdown=answer,
            sources=_dedupe_keep_order(urls),
            artifacts=artifacts,
            key_points=_key_points_from_envelope(envelope),
            citations=_citations_from_envelope(envelope),
            mode=mode,
            research_mode=research_mode,
            model_target=model_target,
            model_label=model_label,
        )

    def _build_artifacts(self, observations: list[ToolObservation]) -> list[ArtifactLink]:
        artifacts: list[ArtifactLink] = []
        seen: set[str] = set()
        for observation in observations:
            parsed = try_load_json(observation.output)
            if not isinstance(parsed, dict) or parsed.get("ok") is not True:
                continue
            paths: list[tuple[str, ArtifactKind]] = []
            paths.extend((path, "image") for path in _path_from_value(parsed, "image_path"))
            paths.extend((path, "slides") for path in _path_from_value(parsed, "html_path"))
            for raw_path, kind in paths:
                try:
                    resolved = self.resolve_file_path(raw_path)
                except ValueError:
                    continue
                key = str(resolved)
                if key in seen or not resolved.exists():
                    continue
                seen.add(key)
                artifacts.append(
                    ArtifactLink(
                        kind=kind,
                        label=resolved.name,
                        path=str(resolved),
                        url=self.file_url_for(resolved),
                    )
                )
        return artifacts

    def resolve_file_path(self, raw_path: str) -> Path:
        if os.path.isabs(raw_path):
            raise ValueError("absolute paths not allowed")
        normalized = os.path.normpath(raw_path)
        if normalized.startswith("..") or "/.." in normalized or "\\.." in normalized:
            raise ValueError("path traversal not allowed")
        path = (self._repo_root / normalized).resolve()
        root_str = str(self._repo_root.resolve())
        if not str(path).startswith(root_str):
            raise ValueError("path escapes repository root")
        _BLOCKED_NAMES = {".env", ".git", ".gitignore"}
        if path.name in _BLOCKED_NAMES or any(part.startswith(".") for part in Path(normalized).parts):
            raise ValueError("access denied")
        return path

    def file_url_for(self, path: Path | str) -> str:
        p = Path(path).resolve()
        try:
            rel = p.relative_to(self._repo_root.resolve())
        except ValueError:
            rel = p
        return f"/api/files?path={quote(str(rel))}"

    def resolve_rag_document(self, citation_uri: str) -> Path:
        try:
            parsed = urlsplit(citation_uri)
        except ValueError as exc:
            raise ValueError("invalid RAG citation") from exc
        if parsed.scheme.lower() != "rag" or parsed.netloc != "knowledge-base":
            raise ValueError("invalid RAG citation")

        raw_path = unquote(parsed.path.lstrip("/"))
        if not raw_path or os.path.isabs(raw_path):
            raise ValueError("invalid RAG document path")
        normalized = os.path.normpath(raw_path)
        if normalized.startswith("..") or "/.." in normalized or "\\.." in normalized:
            raise ValueError("RAG document path traversal not allowed")

        settings = Settings.from_env(require_api_key=False)
        project_root = Path(settings.rag_dir).expanduser()
        if not project_root.is_absolute():
            project_root = self._repo_root / project_root
        project_root = project_root.resolve()
        path = (project_root / normalized).resolve()
        try:
            path.relative_to(project_root)
        except ValueError as exc:
            raise ValueError("RAG document path escapes knowledge base") from exc
        return path

    def _settings_for_target(self, model_target: ModelTarget) -> Settings:
        base_settings = Settings.from_env(require_api_key=False)
        if model_target == "gpu":
            local_status = detect_local_model(base_settings)
            if not local_status.available:
                raise SettingsError(
                    local_status.reason or f"Local model {base_settings.local_model} is unavailable."
                )
            return base_settings.with_local_gpu()
        if model_target == "mimo":
            return base_settings.with_mimo_remote()
        if model_target == "minimax":
            return base_settings.with_minimax_remote()
        if model_target == "glm":
            return base_settings.with_glm_remote()
        if model_target == "deepseek":
            return base_settings.with_deepseek_remote()
        return base_settings.with_qwen_remote()

    def _app_for_settings(
        self,
        progress: WebProgress,
        settings: Settings,
        *,
        enabled_tools: list[str] | None = None,
    ):
        if self.app_factory is None:
            return DeepFind(
                progress=progress,
                settings=settings,
                enabled_tools=enabled_tools,
            )

        signature = inspect.signature(self.app_factory)
        parameters = signature.parameters
        kwargs = {}
        if "settings" in parameters:
            kwargs["settings"] = settings
        if "enabled_tools" in parameters:
            kwargs["enabled_tools"] = enabled_tools
        if kwargs:
            return self.app_factory(progress, **kwargs)
        if len(parameters) >= 2:
            return self.app_factory(progress, settings)
        return self.app_factory(progress)

    def _validated_selected_tools(self, selected_tools: list[str] | None) -> list[str]:
        if selected_tools is None:
            return [name for name, _description, _parameters in _tool_catalog()]
        available = {name for name, _description, _parameters in _tool_catalog()}
        normalized: list[str] = []
        seen: set[str] = set()
        for raw_name in selected_tools:
            name = raw_name.strip()
            if not name or name in seen:
                continue
            if name not in available:
                raise ValueError(f"unknown tool: {name}")
            normalized.append(name)
            seen.add(name)
        return normalized

    def _messages_to_transcript(self, messages: list[WebMessage]) -> list[ChatMessage]:
        return [ChatMessage(role=message.role, content=message.content) for message in messages]

    def _next_title(self, chat: WebChatDetail, fallback: str) -> str:
        if chat.title.strip() and chat.title != "New chat":
            return chat.title
        first_user = next((message.content for message in chat.messages if message.role == "user"), fallback)
        return summarize_text(first_user, width=48) or "New chat"
