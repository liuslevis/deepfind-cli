from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import parse_qs, urljoin, urlparse

import httpx

from .asr import (
    AUDIO_SUFFIXES,
    DEFAULT_ASR_MODEL,
    SEGMENT_SECONDS,
    MissingDependencyError,
    TranscriptionError,
    gpu_asr_slot,
    load_model,
    transcribe_audio,
    resolve_audio_root,
    transcribe_segments,
    load_text,
    write_text,
)
from .youtube_audio_transcribe import resolve_ffmpeg_bin, resolve_ytdlp_bin
from .video_resources import video_resource_paths

BVID_PATTERN = re.compile(r"(BV[0-9A-Za-z]{10})")
BILI_SHORT_HOST = "b23.tv"
_TRANSCRIPTION_LOCKS: dict[str, Lock] = {}
_TRANSCRIPTION_LOCKS_GUARD = Lock()


class BiliTranscribeError(RuntimeError):
    """Base error for Bilibili transcription failures."""


class InvalidBiliIdError(BiliTranscribeError):
    """Raised when input does not contain a valid Bilibili BVID."""


class BiliDownloadError(BiliTranscribeError):
    """Raised when audio download fails."""


@dataclass(frozen=True)
class BiliVideoRef:
    bvid: str
    page: int | None = None

    @property
    def resource_id(self) -> str:
        if self.page is None:
            return self.bvid
        return f"{self.bvid}_p{self.page}"

    @property
    def download_value(self) -> str:
        if self.page is None:
            return self.bvid
        return f"https://www.bilibili.com/video/{self.bvid}?p={self.page}"


def _parse_page(value: str) -> int | None:
    parsed = urlparse(value)
    values = parse_qs(parsed.query).get("p")
    if not values:
        return None
    try:
        page = int(values[0])
    except ValueError as exc:
        raise InvalidBiliIdError("Bilibili page parameter p must be a positive integer.") from exc
    if page < 1:
        raise InvalidBiliIdError("Bilibili page parameter p must be a positive integer.")
    return page


def parse_bili_ref(value: str) -> BiliVideoRef:
    raw = value.strip()
    if not raw:
        raise InvalidBiliIdError("bili_id cannot be empty.")

    match = BVID_PATTERN.search(raw)
    if match:
        return BiliVideoRef(match.group(1), _parse_page(raw))

    parsed = urlparse(raw)
    if parsed.scheme in {"http", "https"} and parsed.hostname == BILI_SHORT_HOST:
        try:
            with httpx.Client(follow_redirects=False, timeout=10.0) as client:
                response = client.get(raw)
        except httpx.HTTPError as exc:
            raise InvalidBiliIdError(f"Failed to resolve Bilibili short URL: {exc}") from exc

        redirect_url = urljoin(raw, response.headers.get("location", ""))
        match = BVID_PATTERN.search(redirect_url)
        if match:
            return BiliVideoRef(match.group(1), _parse_page(redirect_url))

    raise InvalidBiliIdError(
        "Invalid bili_id. Provide a Bilibili URL, b23.tv short URL, "
        "or BVID like BV1cgPSzeEj5."
    )


def parse_bili_id(value: str) -> str:
    return parse_bili_ref(value).bvid


def parse_bili_resource_id(value: str) -> str:
    return parse_bili_ref(value).resource_id


def resolve_bili_bin(configured_bin: str | None) -> str:
    candidates: list[Path] = []
    if configured_bin:
        configured = configured_bin.strip()
        if configured:
            candidates.append(Path(configured).expanduser())
            which_configured = shutil.which(configured)
            if which_configured:
                candidates.append(Path(which_configured))

    if os.name == "nt":
        appdata = os.environ.get("APPDATA")
        if appdata:
            candidates.append(Path(appdata) / "uv" / "tools" / "bilibili-cli" / "Scripts" / "bili.exe")
        candidates.append(Path.home() / ".local" / "bin" / "bili.exe")
    else:
        candidates.append(Path.home() / ".local" / "bin" / "bili")

    which_default = shutil.which("bili")
    if which_default:
        candidates.append(Path(which_default))

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    raise MissingDependencyError(
        "bili CLI not found. Install bilibili-cli or set BILI_BIN to the executable path."
    )


def find_segments(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES and path.stem.startswith("seg_")
    )


def find_source_audio(root: Path) -> Path | None:
    candidates = [
        path
        for path in root.iterdir()
        if path.is_file()
        and path.suffix.lower() in AUDIO_SUFFIXES
        and not path.stem.startswith("seg_")
    ]
    if not candidates:
        return None
    try:
        return max(candidates, key=lambda path: path.stat().st_size)
    except OSError:
        return candidates[0]


def load_cached_transcript(audio_root: Path, bili_id: str) -> tuple[Path, str] | None:
    candidate = video_resource_paths(audio_root, "bili", bili_id).transcript
    transcript = load_text(candidate)
    if transcript is None:
        return None
    return candidate, transcript


def _transcription_lock(bili_id: str) -> Lock:
    with _TRANSCRIPTION_LOCKS_GUARD:
        return _TRANSCRIPTION_LOCKS.setdefault(bili_id, Lock())


def ensure_segments(
    bili_id: str,
    output_dir: Path,
    bili_bin: str | None,
    timeout: int,
    ffmpeg_bin: str | None = None,
    *,
    page: int | None = None,
    ytdlp_bin: str | None = None,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    segments = find_segments(output_dir)
    if segments:
        return segments

    source_audio = find_source_audio(output_dir)
    if source_audio is None:
        if page is None:
            resolved_bin = resolve_bili_bin(bili_bin)
            command = [resolved_bin, "audio", bili_id, "--no-split", "-o", str(output_dir)]
        else:
            resolved_bin = resolve_ytdlp_bin(ytdlp_bin)
            command = [
                resolved_bin,
                "--no-update",
                "--no-playlist",
                "-f",
                "bestaudio/best",
                "-o",
                str(output_dir / "source.%(ext)s"),
                f"https://www.bilibili.com/video/{bili_id}?p={page}",
            ]
        try:
            proc = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=max(timeout, 1),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise BiliDownloadError(f"bili audio download timed out: {exc}") from exc
        except OSError as exc:
            raise MissingDependencyError(str(exc)) from exc

        if proc.returncode != 0:
            message = (proc.stderr or proc.stdout).strip() or "bili audio download failed."
            raise BiliDownloadError(message[:4000])

        source_audio = find_source_audio(output_dir)
        if source_audio is None:
            raise BiliDownloadError(f"bili finished but no audio file was created under {output_dir}")

    resolved_ffmpeg = resolve_ffmpeg_bin(ffmpeg_bin)
    segment_template = output_dir / "seg_%03d.wav"
    command = [
        resolved_ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source_audio),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "segment",
        "-segment_time",
        str(SEGMENT_SECONDS),
        "-reset_timestamps",
        "1",
        str(segment_template),
    ]
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=max(timeout, 1),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise BiliDownloadError(f"ffmpeg segment timed out: {exc}") from exc
    except OSError as exc:
        raise MissingDependencyError(str(exc)) from exc

    if proc.returncode != 0:
        message = (proc.stderr or proc.stdout).strip() or "ffmpeg segment failed."
        raise BiliDownloadError(message[:4000])

    segments = find_segments(output_dir)
    if not segments:
        raise BiliDownloadError(f"No segmented audio files were created under {output_dir}")
    return segments


def transcribe_bili_audio(
    bili_id: str,
    *,
    bili_bin: str | None = None,
    ytdlp_bin: str | None = None,
    ffmpeg_bin: str | None = None,
    asr_model: str = DEFAULT_ASR_MODEL,
    audio_dir: str | None = None,
    timeout: int = 90,
) -> dict[str, Any]:
    video_ref = parse_bili_ref(bili_id)
    resolved_id = video_ref.bvid
    resource_id = video_ref.resource_id
    audio_root = resolve_audio_root(audio_dir)
    cached = load_cached_transcript(audio_root, resource_id)
    if cached:
        transcript_path, transcript = cached
        return {
            "bili_id": resolved_id,
            "bili_page": video_ref.page,
            "resource_id": resource_id,
            "transcript_path": str(transcript_path),
            "transcript": transcript,
        }

    with _transcription_lock(resource_id):
        cached = load_cached_transcript(audio_root, resource_id)
        if cached:
            transcript_path, transcript = cached
            return {
                "bili_id": resolved_id,
                "bili_page": video_ref.page,
                "resource_id": resource_id,
                "transcript_path": str(transcript_path),
                "transcript": transcript,
            }

        resources = video_resource_paths(audio_root, "bili", resource_id, create=True)
        segments = ensure_segments(
            resolved_id,
            output_dir=resources.audio,
            bili_bin=bili_bin,
            timeout=timeout,
            ffmpeg_bin=ffmpeg_bin,
            page=video_ref.page,
            ytdlp_bin=ytdlp_bin,
        )
        transcript = transcribe_segments(segments, asr_model=asr_model)

        transcript_path = resources.transcript
        write_text(transcript_path, transcript)
        return {
            "bili_id": resolved_id,
            "bili_page": video_ref.page,
            "resource_id": resource_id,
            "transcript_path": str(transcript_path),
            "transcript": transcript,
        }


__all__ = [
    "BiliDownloadError",
    "BiliTranscribeError",
    "DEFAULT_ASR_MODEL",
    "InvalidBiliIdError",
    "MissingDependencyError",
    "TranscriptionError",
    "parse_bili_id",
    "parse_bili_ref",
    "parse_bili_resource_id",
    "resolve_audio_root",
    "transcribe_bili_audio",
]
