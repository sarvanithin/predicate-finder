"""Tokenization shared (by specification) with web/lib/text.ts.

Any change here must be mirrored in the TypeScript port; tests/fixtures/tokens.json
holds golden vectors that both test suites check.
"""
from __future__ import annotations

import re

_NON_ALNUM = re.compile(r"[^a-z0-9]+")

STOPWORDS = frozenset(
    """a an and are as at be by for from in into is it its of on or that the this to
    with without use used using device devices system systems""".split()
)


def stem(tok: str) -> str:
    """Very light plural folding: catheters -> catheter, assemblies -> assembly."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def normalize(text: str) -> str:
    """Lowercase and collapse every non-alphanumeric run to one space."""
    return _NON_ALNUM.sub(" ", text.lower()).strip()


def tokenize(text: str) -> list[str]:
    """Word tokens for BM25: normalized, stopwords removed, plural-folded."""
    out: list[str] = []
    for tok in normalize(text).split():
        if tok in STOPWORDS:
            continue
        out.append(stem(tok))
    return out
