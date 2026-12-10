"""Show-level skip rules for the daily Bloomberg/BB Kindle run.

Two programmes are deliberately outside the pipeline: **The Asia Trade** (with
or without a ``P1``/``P2`` suffix) and every **Weekend** show (``Bloomberg
Weekend``, ``This Weekend P1/P2``). They are never transcribed, no PDF is
rendered for them, and nothing is mailed.

The rule lives here, in one place, because two scripts must agree on it:

* ``run_batch.py`` uses it to skip the work itself;
* ``verify_videos.py`` uses it so a skipped item is reported as 跳过 instead of
  转译 否 / 发送 否 — otherwise ``run.ps1`` would see it as pending forever and
  burn every retry attempt on a show the user does not want.

Matching runs on the upload title (``261203 Bloomberg｜The Asia Trade P1``),
which is the only title available before a summary exists.
"""

from __future__ import annotations

import re

# (label written to logs and the tracking table, pattern matched against the title).
SKIP_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Asia Trade", re.compile(r"\basia\s+trade\b", re.IGNORECASE)),
    ("Weekend", re.compile(r"\bweekend\b", re.IGNORECASE)),
)


def skip_reason(title: str) -> str:
    """Return the show label when *title* is skipped by rule, else ``""``.

    ``"Wall Street Week"`` must not match, hence the word-boundary ``weekend``
    pattern; the full-width ``｜`` separator used by Bilibili titles is folded
    onto a space first so ``Bloomberg｜The Asia Trade`` matches as well.
    """
    text = (title or "").replace("｜", " ")
    for label, pattern in SKIP_RULES:
        if pattern.search(text):
            return label
    return ""
