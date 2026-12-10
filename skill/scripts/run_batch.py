"""Deterministic batch runner for the daily Bloomberg/BB Kindle workflow.

This is the stable, version-controlled execution path referenced by
``skill/SUMNMARY_BB.md``. It replaces the per-day ``tmp/run_batch_*.py`` scripts
that agents used to write from scratch, so behaviour is repeatable and testable.

What it does, per D-1 item (from ``tmp/bili_uploads.json``):

0. skip shows excluded by rule (``Asia Trade`` / any ``Weekend`` show) before
   anything else: no transcription, no PDF, no mail — see ``bb_rules.py``;
1. skip anything already sent (idempotence: a ``doc/kd/<Kindle title>.md`` archive
   newer than the rendered PDF means the mail already went out);
2. transcribe + summarize (``bili_summary``), re-running once with ``refresh=True``
   when the summary fails the quality gate (heading / Chinese body / no thought
   residue) under the general rule that a bad summary must never be mailed;
3. render the PDF in ``doc/video/bili/<BV>/text`` and archive the Markdown to
   ``doc/kd``;
4. mail both via ``send_kindle._deliver`` (max 2 attempts, 60 s apart on 535).

Date conflicts in the summary body are *recorded*, never block: a scheduled run
has nobody to ask, so the note goes into the log and the tracking table instead.

Usage:
  python skill/scripts/run_batch.py --dry-run            # show what would happen
  python skill/scripts/run_batch.py                      # transcribe + send
  python skill/scripts/run_batch.py --only BV1abc        # restrict to some BVIDs
  python skill/scripts/run_batch.py --json               # machine-readable result

Exit codes: 0 all done, 2 a summary failed its quality gate, 3 SMTP failure left
items unsent, 4 nothing to do but items were pending (kept for parity with
run.ps1), 1 unexpected error.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import smtplib
import sys
import time
from datetime import datetime
from pathlib import Path

from deepfind import tools as tools_module
from deepfind.config import Settings, _load_dotenv
from deepfind.kindle_pdf import _convert_to_pdf
from deepfind.send_kindle import _deliver, sanitize_filename_stem

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
# Kindle naming lives in skill/scripts/send_summaries_kindle.py (stable, in git);
# tmp/ is gitignored and gets cleaned, so it is only a legacy fallback.
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from send_summaries_kindle import kindle_title
except ImportError:  # pragma: no cover - keep legacy tmp/ copy working if it exists
    sys.path.insert(0, str(REPO_ROOT / "tmp"))
    from send_summaries_kindle import kindle_title  # type: ignore[no-redef]

# Show-level skip rules (Asia Trade / Weekend): no transcription, no PDF, no mail.
from bb_rules import skip_reason

UPLOADS_PATH = REPO_ROOT / "tmp" / "bili_uploads.json"
KINDLE_DIR = REPO_ROOT / "doc" / "kd"
VIDEO_ROOT = REPO_ROOT / "doc" / "video" / "bili"
THOUGHT_RESIDUE = re.compile(
    r"\b(?:we need|need to|i need|let me|the user|must provide|should produce)\b",
    re.IGNORECASE,
)
# A PDF rendered before its archive by less than this margin counts as "the one
# that was mailed"; mirrors verify_videos.ARCHIVE_GRACE_SECONDS.
ARCHIVE_GRACE_SECONDS = 300


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


# --- summary quality gate ---------------------------------------------------

def summary_errors(path: Path, title: str) -> list[str]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    errors: list[str] = []
    if not lines or not lines[0].startswith("# ") or not lines[0][2:].strip():
        errors.append("first line is not '# <title>'")
    if len(re.findall(r"[\u3400-\u9fff]", text)) < 30:
        errors.append("Chinese body too short")
    if "摘要" not in text and "要点" not in text:
        errors.append("missing 摘要/要点 section")
    if THOUGHT_RESIDUE.search(text):
        errors.append("contains English thought residue")
    # A date in the body that contradicts the upload's YYMMDD is recorded, not fatal.
    return errors


def date_conflict(path: Path, upload_title: str) -> str:
    """Return a note when the summary body cites a different year-month-day."""
    match = re.match(r"^(\d{2})(\d{2})(\d{2})\b", upload_title.strip())
    if not match:
        return ""
    year, month, day = match.groups()
    body = path.read_text(encoding="utf-8")
    if not body:
        return ""
    cited = {
        (m.group(1), m.group(2))
        for m in re.finditer(r"(?<!\d)(\d{1,2})\s*月\s*(\d{1,2})\s*日", body)
    }
    stamped = f"{int(month)}月{int(day)}日"
    # Only flag when the body never mentions the upload's own date at all.
    if cited and not any(f"{int(m2)}月{int(d2)}日" == stamped for m2, d2 in cited):
        month_n, day_n = sorted(cited)[0]
        return f"body cites {month_n}/{day_n} but upload title is {month}/{day}"
    return ""


# --- idempotence ------------------------------------------------------------

def already_sent(stem: str, pdf: Path, archive: Path) -> bool:
    """True when this exact item was mailed already (archive present and fresh)."""
    if not archive.is_file():
        return False
    if not pdf.is_file():
        return True  # archive exists, PDF was cleaned up -> assume delivered
    return pdf.stat().st_mtime >= archive.stat().st_mtime - ARCHIVE_GRACE_SECONDS


# --- SMTP helpers -----------------------------------------------------------

def smtp_details(exc: BaseException) -> dict[str, object]:
    current: BaseException | None = exc
    details: dict[str, object] = {"type": type(exc).__name__, "message": str(exc)}
    while current is not None:
        code = getattr(current, "smtp_code", None)
        error = getattr(current, "smtp_error", None)
        if code is not None:
            details["smtp_code"] = code
        if error is not None:
            details["smtp_error"] = (
                error.decode("utf-8", errors="replace") if isinstance(error, bytes) else str(error)
            )
        current = current.__cause__ or current.__context__
    return details


class LoggingSMTPSSL(smtplib.SMTP_SSL):
    def login(self, user, password, *, initial_response_ok=True):
        result = super().login(user, password, initial_response_ok=initial_response_ok)
        print(
            "SMTP_LOGIN "
            + json.dumps({"code": result[0], "message": result[1].decode("utf-8", errors="replace")}),
            flush=True,
        )
        return result

    def send_message(self, *args, **kwargs):
        result = super().send_message(*args, **kwargs)
        print("SMTP_SEND " + json.dumps({"refused_recipients": result}), flush=True)
        return result


# --- main pipeline ----------------------------------------------------------

def process(toolset, item: dict, dry_run: bool) -> dict[str, object]:
    bvid = item["bvid"]
    upload_title = (item.get("title") or "").strip()
    title, _ = kindle_title(upload_title)
    stem = sanitize_filename_stem(title) or bvid
    text_dir = VIDEO_ROOT / bvid / "text"
    summary_path = text_dir / "summary.md"
    pdf = text_dir / f"{stem}.pdf"
    archive = KINDLE_DIR / f"{stem}.md"

    entry: dict[str, object] = {
        "bvid": bvid,
        "upload_title": upload_title,
        "kindle_title": title,
        "stem": stem,
    }

    # Rule-skipped shows come first: even an old archive must not make the run
    # look like it had work to do for a programme the user opted out of.
    skipped = skip_reason(upload_title)
    if skipped:
        entry.update({"status": "skipped", "skipped_reason": skipped, "sent": False})
        return entry

    if already_sent(stem, pdf, archive):
        entry.update({"status": "already_sent", "sent": True, "sent_at": ""})
        return entry

    if dry_run:
        entry.update({"status": "would_process", "sent": False})
        return entry

    started = time.time()
    refresh = summary_path.is_file() and bool(summary_errors(summary_path, upload_title))
    result = toolset.bili_summary(bvid, title=upload_title, refresh=refresh)
    data = result.get("data") or {}
    entry["summary_ok"] = result.get("ok")
    entry["cached"] = data.get("cached", False)
    if not result.get("ok"):
        entry.update({"status": "summary_failed", "error": result.get("error"), "sent": False})
        return entry

    summary_path = Path(data["summary_path"]).resolve()
    errors = summary_errors(summary_path, upload_title)
    if errors:
        refreshed = toolset.bili_summary(bvid, title=upload_title, refresh=True)
        entry["refresh_ok"] = refreshed.get("ok")
        if refreshed.get("ok"):
            summary_path = Path(refreshed["data"]["summary_path"]).resolve()
            errors = summary_errors(summary_path, upload_title)
    entry["summary_seconds"] = round(time.time() - started)
    entry["summary"] = str(summary_path)
    if errors:
        entry.update({"status": "summary_rejected", "validation_errors": errors, "sent": False})
        return entry

    conflict = date_conflict(summary_path, upload_title)
    if conflict:
        entry["date_conflict"] = conflict

    text_dir.mkdir(parents=True, exist_ok=True)
    KINDLE_DIR.mkdir(parents=True, exist_ok=True)
    pdf = _convert_to_pdf(summary_path, text_dir / f"{stem}.pdf").resolve()
    entry["pdf"] = str(pdf)

    attempts: list[dict[str, object]] = []
    sent = None
    for attempt in (1, 2):
        try:
            sent = _deliver(
                attachments=[pdf],
                sources=[summary_path],
                smtp_host="smtp.qq.com",
                smtp_user=os.environ["SMTP_USER"],
                smtp_password=os.environ["SMTP_PASSWORD"],
                from_address=os.environ["SMTP_USER"],
                to_address=os.environ["KINDLE_EMAIL"],
                port=465,
                use_ssl=True,
                subject=stem,
                body=f"Bilibili 视频《{upload_title}》（{bvid}）的中文摘要，Kindle 版式 PDF。",
                timeout=90,
            )
            attempts.append({"attempt": attempt, "ok": True, "to": sent.get("to")})
            break
        except Exception as exc:  # noqa: BLE001 - report every SMTP failure
            details = smtp_details(exc)
            attempts.append({"attempt": attempt, "ok": False, **details})
            if attempt == 1 and details.get("smtp_code") == 535:
                print(f"SMTP_RETRY {json.dumps({'bvid': bvid, 'wait_seconds': 60})}", flush=True)
                time.sleep(60)
                continue
            break

    entry["smtp_attempts"] = attempts
    if sent is None:
        entry.update({"status": "smtp_failed", "sent": False})
        return entry

    archive.write_text(summary_path.read_text(encoding="utf-8"), encoding="utf-8")
    entry.update({"status": "sent", "sent": True, "sent_at": now(), "sent_to": sent.get("to")})
    print("SEND " + json.dumps(entry, ensure_ascii=True), flush=True)
    return entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_batch.py")
    parser.add_argument("--uploads", default=str(UPLOADS_PATH), help="D-1 listing from fetch_uploads.py")
    parser.add_argument("--only", nargs="*", default=None, help="restrict to these BVIDs")
    parser.add_argument("--dry-run", action="store_true", help="report actions without sending")
    parser.add_argument("--json", action="store_true", help="machine-readable final report")
    args = parser.parse_args(argv)

    _load_dotenv()
    listing_path = Path(args.uploads)
    if not listing_path.is_file():
        print(f"missing listing {listing_path}", file=sys.stderr)
        return 1
    payload = json.loads(listing_path.read_text(encoding="utf-8"))
    items = list(payload.get("data") or [])
    if args.only:
        wanted = set(args.only)
        items = [item for item in items if item.get("bvid") in wanted]

    results: list[dict[str, object]] = []
    toolset = None if args.dry_run else tools_module.Toolset(Settings.from_env())
    original_smtp_ssl = smtplib.SMTP_SSL
    if not args.dry_run:
        smtplib.SMTP_SSL = LoggingSMTPSSL
    try:
        for item in items:
            result = process(toolset, item, args.dry_run)
            results.append(result)
            print("ITEM " + json.dumps(result, ensure_ascii=True), flush=True)
    finally:
        smtplib.SMTP_SSL = original_smtp_ssl

    summary = {
        "dry_run": args.dry_run,
        "items": len(results),
        "sent": sum(1 for r in results if r.get("status") == "sent"),
        "already_sent": sum(1 for r in results if r.get("status") == "already_sent"),
        "skipped": [r["bvid"] for r in results if r.get("status") == "skipped"],
        "failed": [r["bvid"] for r in results if r.get("status") in {"summary_failed", "summary_rejected"}],
        "smtp_failed": [r["bvid"] for r in results if r.get("status") == "smtp_failed"],
        "date_conflicts": [r["bvid"] for r in results if r.get("date_conflict")],
        "results": results,
    }
    if args.json:
        print("REPORT " + json.dumps(summary, ensure_ascii=True), flush=True)
    else:
        print(
            f"items={summary['items']} sent={summary['sent']} "
            f"already_sent={summary['already_sent']} skipped={len(summary['skipped'])} "
            f"failed={len(summary['failed'])} "
            f"smtp_failed={len(summary['smtp_failed'])}",
            flush=True,
        )

    if summary["failed"]:
        return 2
    if summary["smtp_failed"]:
        return 3
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - scheduled runs must fail loudly, not traceback
        print(f"run_batch.py crashed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
