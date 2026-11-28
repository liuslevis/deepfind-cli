"""Send already-generated video summaries to Kindle from a writable directory.

The in-process ``send_kindle`` tool renders PDFs inside the process temp
directory, which this sandbox denies. This script renders next to the source
and then reuses ``send_kindle._deliver`` unchanged.
"""

from __future__ import annotations

import json
import os
import re
import sys
import unicodedata
from pathlib import Path

from deepfind.config import _load_dotenv
from deepfind.kindle_pdf import _convert_to_pdf
from deepfind.send_kindle import _deliver, sanitize_filename_stem

_load_dotenv()

VIDEO_ROOT = Path(r"C:\Users\david\dev\deepfind-cli\assets\video\bili")
KINDLE_DIR = Path(r"C:\Users\david\dev\deepfind-cli\assets\kd")


def headline(summary_path: Path) -> str:
    for line in summary_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return summary_path.parent.parent.name


# Upload titles are "261107 Bloomberg Wall street week"; Kindle titles are
# "11/07 BB Wall Street Week". The source prefix is preserved as an abbreviation.
_SHOW_ALIASES = {
    "surveillance": "Surveillance",
    "weekend": "Weekend",
    "tech": "Tech",
    "wall street week": "Wall Street Week",
    "wallstreetweek": "Wall Street Week",
    "wsw": "Wall Street Week",
    "money": "Money",
    "the asia trade": "Asia Trade",
    "asia trade": "Asia Trade",
    "the china show": "China Show",
    "china show": "China Show",
    "market builders": "Market Builders",
    "the close": "The Close",
    "open interest": "Open Interest",
    "crypto": "Crypto",
    "pursuits": "Pursuits",
}
_ALIAS_PATTERNS = {
    "wallstreetweek": (r"\bwall\s*street\s*week\b", r"\bwsw\b"),
    "the asia trade": (r"\bthe\s+asia\s+trade\b",),
    "asia trade": (r"\basia\s+trade\b",),
    "the china show": (r"\bthe\s+china\s+show\b",),
    "china show": (r"\bchina\s+show\b",),
    "market builders": (r"\bmarket\s+builders\b",),
    "the close": (r"\bthe\s+close\b",),
    "open interest": (r"\bopen\s+interest\b",),
    "crypto": (r"\bcrypto\b",),
    "pursuits": (r"\bpursuits\b",),
}
_NETWORK_ALIASES = {
    "bloomberg": "BB",
    "bb": "BB",
    "abc": "ABC",
    "cnn": "CNN",
    "nbc": "NBC",
    "cbs": "CBS",
    "cnbc": "CNBC",
    "bbc": "BBC",
    "msnbc": "MSNBC",
    "fox": "FOX",
}


def _dedupe(words: list[str]) -> list[str]:
    """Drop a word repeated by its neighbour, e.g. "a / a"."""
    out: list[str] = []
    for word in words:
        if out and word.lower() == out[-1].lower():
            continue
        out.append(word)
    return out


def kindle_title(raw_title: str) -> tuple[str, bool]:
    """Map an upload title to the Kindle naming convention.

    Returns ``(title, converted)``. Unrecognised shows keep their upload title
    (prefix stripped) so the convention never invents a name.
    """
    # Titles use a full-width "｜" as a separator; fold it onto plain spaces.
    # NFKC also folds "：" to ":", which would garble Chinese subtitles, so the
    # full-width colon is swapped back afterwards.
    raw = unicodedata.normalize("NFKC", raw_title or "").replace(":", "：")
    raw = " ".join(raw.replace("|", " ").split())
    date = re.match(r"^(\d{2})(\d{2})(\d{2})\b", raw)
    prefix = f"{date.group(2)}/{date.group(3)}" if date else ""
    rest = raw[date.end() :].strip() if date else raw
    part_match = re.search(r"(?<![A-Za-z0-9])(P[12])\s*$", rest, flags=re.IGNORECASE)
    part = part_match.group(1).upper() if part_match else ""
    if part_match:
        rest = rest[: part_match.start()].strip()

    network = ""
    network_match = re.match(
        rf"^({'|'.join(re.escape(name) for name in _NETWORK_ALIASES)})\b",
        rest,
        flags=re.IGNORECASE,
    )
    if network_match:
        network = _NETWORK_ALIASES[network_match.group(1).lower()]
        rest = rest[network_match.end() :].strip()

    show_text = " ".join(part for part in rest.split() if part != "+")
    if not show_text:
        return " ".join(part for part in (prefix, network, part) if part), bool(network or part)

    for key, pattern in _ALIAS_PATTERNS.items():
        match = re.search(pattern[0], show_text, flags=re.IGNORECASE)
        if match is None:
            continue
        show = _SHOW_ALIASES[key]
        head = show_text[: match.start()].strip()
        if head:
            # e.g. "+ Bloomberg Tech": keep the extra segment alongside the show.
            title = " ".join(segment for segment in (prefix, network, f"{head} / {show}", part) if segment)
            return title, True
        title = " ".join(segment for segment in (prefix, network, show, part) if segment)
        return title, True

    show = " ".join(_dedupe(show_text.split()))
    title = " ".join(segment for segment in (prefix, network, show, part) if segment)
    return title, bool(prefix or network or part)


def send_one(bvid: str) -> dict:
    text_dir = VIDEO_ROOT / bvid / "text"
    summary_path = text_dir / "summary.md"
    if not summary_path.is_file():
        return {"bvid": bvid, "ok": False, "error": "summary.md missing"}

    heading = headline(summary_path)
    title, converted = kindle_title(heading)
    stem = sanitize_filename_stem(title) or sanitize_filename_stem(bvid)
    pdf = _convert_to_pdf(summary_path, text_dir / f"{stem}.pdf")
    KINDLE_DIR.mkdir(parents=True, exist_ok=True)
    archive = KINDLE_DIR / f"{stem}.md"
    archive.write_text(summary_path.read_text(encoding="utf-8"), encoding="utf-8")

    result = _deliver(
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
        body=f"Bilibili 视频《{heading}》（{bvid}）的中文摘要，Kindle 版式 PDF。",
        timeout=90,
    )
    return {
        "bvid": bvid,
        "ok": True,
        "heading": heading,
        "kindle_title": title,
        "converted": converted,
        "pdf": str(pdf),
        "pdf_bytes": pdf.stat().st_size,
        "subject": result["subject"],
        "to": result["to"],
        "archive": str(archive),
    }


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--names":
        # Print the Kindle title for each upload title without rendering or sending.
        print(json.dumps({raw: kindle_title(raw) for raw in args[1:]}, ensure_ascii=False, indent=1))
    else:
        print(json.dumps([send_one(bvid) for bvid in args], ensure_ascii=False, indent=1))
