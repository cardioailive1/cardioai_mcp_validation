"""Transport-only normalization of encoded echo-report line breaks.

Mayo echo reports can contain *literal* percent-encoded CR/LF markers
(e.g., "ventricular%0aseptum" and "abnormalities.%0a3.").
Only CR/LF encodings are normalized. Do not unquote other percent
sequences, alter clinical words, infer labels, or strip report text.

Within a wrapped alphabetic phrase a marker represents a word break;
elsewhere it represents a sentence/row line break. This function must
remain independent of both automatic wall-motion labeling rules.
"""
from __future__ import annotations

import re

_ENCODED_CRLF = re.compile(r"(?i)%0d%0a|%0a|%0d")


def normalize_echo_report_breaks(text: str) -> str:
    if not isinstance(text, str):
        return text
    matches = list(_ENCODED_CRLF.finditer(text))
    if not matches:
        return text
    out = []
    last = 0
    for m in matches:
        out.append(text[last:m.start()])
        # Handle wrapped words/phrases without severing the nearby
        # anatomy or negation from a finding. Tables and numbered
        # report sections retain newline boundaries.
        left = text[m.start() - 1] if m.start() else ""
        right = text[m.end()] if m.end() < len(text) else ""
        out.append(" " if left.isalpha() and right.isalpha() else "\n")
        last = m.end()
    out.append(text[last:])
    return "".join(out)
