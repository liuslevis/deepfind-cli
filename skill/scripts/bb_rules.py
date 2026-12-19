"""Show-level allowlist for the daily Bloomberg/BB Kindle run.

Only **The China Show** and **Surveillance** are processed. Every other
programme is skipped before transcription, PDF rendering, or mail delivery.
The uploader frequently misspells Surveillance as ``Surveilliance``, so both
spellings are accepted.

The rule lives here, in one place, because two scripts must agree on it:

* ``run_batch.py`` uses it to skip the work itself;
* ``verify_videos.py`` uses it so a skipped item is reported as 跳过 instead of
  转译 否 / 发送 否 — otherwise ``run.ps1`` would see it as pending forever and
  burn every retry attempt on a show the user does not want.

Matching runs on the upload title (``261203 Bloomberg｜The China Show P1``),
which is the only title available before a summary exists.
"""

from __future__ import annotations

import re

ALLOWED_SHOWS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:the\s+)?china\s+show\b", re.IGNORECASE),
    re.compile(r"\bsurveill(?:ance|iance)\b", re.IGNORECASE),
)


def skip_reason(title: str) -> str:
    """Return why *title* is outside the show allowlist, else ``""``.

    The full-width ``｜`` separator used by Bilibili titles is folded onto a
    space first so ``Bloomberg｜The China Show`` matches as well.
    """
    text = (title or "").replace("｜", " ")
    if any(pattern.search(text) for pattern in ALLOWED_SHOWS):
        return ""
    return "Other program"
