"""The narrative projection R as a typed document rather than a string.

R is prose, so a check on it can either compare strings or ask a model. Neither
is acceptable for a structural claim: string comparison breaks under any
legitimate rewrite, and asking a model makes the check semantic, which is the
thing the gate is supposed to be free of.

The way out is to stop treating R as text that happens to contain claims, and
treat it as a sequence of spans, each carrying the identifier of the claim in
S* it renders together with that claim's certainty and qualifiers. Markdown is
then the serialization of the typed document, not the document itself. Checking
"did R preserve claim c's qualification and uncertainty" becomes a lookup by
identifier and a comparison of enumerated values -- deterministic, and cheap.

The anchor is an HTML comment, so it is invisible in any rendered view and
survives a rewrite that reflows the prose around it. ``strip`` removes anchors
for the human-facing artifact; the anchored form is what the gate sees.

    render(spans)         typed document -> anchored markdown
    parse(markdown)       anchored markdown -> typed document
    strip(markdown)       anchored markdown -> plain markdown

Pure stdlib, so the gate can import it.
"""

import json
import re

from dataclasses import dataclass, field

__all__ = [
    "Span", "CLAIM", "TEXT",
    "render", "parse", "strip", "mark", "claim_spans", "anchor_open",
    "anchor_close",
    "ANCHOR_OPEN_RE", "ANCHOR_CLOSE_RE",
]

CLAIM = "claim"
TEXT = "text"

# A single-line HTML comment carrying JSON. Single-line so a reflow cannot split
# it; JSON so the fields parse without a bespoke grammar; a comment so it is
# invisible wherever the markdown is rendered.
_OPEN = "<!--claim {payload}-->"
_CLOSE = "<!--/claim-->"
ANCHOR_OPEN_RE = re.compile(r"<!--\s*claim\s+(\{.*?\})\s*-->", re.DOTALL)
ANCHOR_CLOSE_RE = re.compile(r"<!--\s*/\s*claim\s*-->")
_ANY_ANCHOR_RE = re.compile(
    r"<!--\s*/?\s*claim\b.*?-->", re.DOTALL)


@dataclass
class Span:
    """One block of R: either a rendered claim or connective text.

    A claim span carries what the gate compares against S*. The values are
    declared, not inferred from the prose: inferring them would require reading
    the sentence, and a checker that reads sentences is not a structural check.
    """

    kind: str = TEXT
    text: str = ""
    claim_id: str = ""
    certainty: str = ""
    qualifiers: dict = field(default_factory=dict)
    # Set when an anchor was present but could not be read.
    malformed: str = ""

    def to_dict(self):
        return {"kind": self.kind, "text": self.text, "claim_id": self.claim_id,
                "certainty": self.certainty, "qualifiers": self.qualifiers,
                "malformed": self.malformed}


def anchor_open(claim_id, certainty="", qualifiers=None):
    """The opening anchor for a claim span."""
    payload = {"id": str(claim_id)}
    if certainty:
        payload["certainty"] = str(certainty)
    if qualifiers:
        payload["qualifiers"] = qualifiers
    return _OPEN.format(payload=json.dumps(payload, sort_keys=True,
                                           separators=(",", ":")))


def anchor_close():
    return _CLOSE


def render(spans, anchors=True):
    """Serialize a typed document to markdown.

    With ``anchors`` the claim identifiers travel with the prose, which is the
    form the Synthesis Agent is handed and the form the gate reads. Without them
    it is the human-facing artifact.
    """
    parts = []
    for span in spans:
        text = (span.text or "").strip("\n")
        if not text.strip():
            continue        # a blank span would render as an empty paragraph
        if span.kind == CLAIM and anchors and span.claim_id:
            parts.append(anchor_open(span.claim_id, span.certainty,
                                     span.qualifiers))
            parts.append(text)
            parts.append(anchor_close())
        else:
            parts.append(text)
    return "\n\n".join(parts)


def parse(markdown):
    """Recover the typed document from anchored markdown.

    An opening anchor that never closes, or a closing anchor with nothing open,
    is recorded on the span rather than raised: a rewrite that damages an anchor
    is exactly what the gate exists to report, and raising here would lose the
    rest of the document.
    """
    text = str(markdown or "")
    spans, cursor, open_span = [], 0, None

    def flush_text(chunk):
        if chunk.strip():
            spans.append(Span(kind=TEXT, text=chunk.strip()))

    for match in _ANY_ANCHOR_RE.finditer(text):
        preceding = text[cursor:match.start()]
        cursor = match.end()
        token = match.group(0)

        if ANCHOR_CLOSE_RE.fullmatch(token.strip()):
            if open_span is None:
                flush_text(preceding)
                spans.append(Span(kind=CLAIM, text="",
                                  malformed="closing anchor with none open"))
                continue
            open_span.text = preceding.strip()
            spans.append(open_span)
            open_span = None
            continue

        opening = ANCHOR_OPEN_RE.fullmatch(token.strip())
        if open_span is not None:
            # An anchor opened inside an open span: the previous one never
            # closed. Keep what it held, and record why it is untrustworthy.
            open_span.text = preceding.strip()
            open_span.malformed = "opening anchor never closed"
            spans.append(open_span)
            open_span = None
        else:
            flush_text(preceding)

        if opening is None:
            spans.append(Span(kind=CLAIM, text="",
                              malformed=f"unreadable anchor: {token[:80]}"))
            continue
        try:
            payload = json.loads(opening.group(1))
        except (ValueError, TypeError):
            spans.append(Span(kind=CLAIM, text="",
                              malformed=f"anchor is not valid JSON: {token[:80]}"))
            continue
        if not isinstance(payload, dict) or not payload.get("id"):
            spans.append(Span(kind=CLAIM, text="",
                              malformed="anchor carries no claim identifier"))
            continue
        open_span = Span(
            kind=CLAIM, claim_id=str(payload["id"]),
            certainty=str(payload.get("certainty", "")),
            qualifiers=payload.get("qualifiers") or {})

    remainder = text[cursor:]
    if open_span is not None:
        open_span.text = remainder.strip()
        open_span.malformed = "opening anchor never closed"
        spans.append(open_span)
    else:
        flush_text(remainder)
    return spans


def mark(markdown, marks):
    """Put a reader-visible note at the head of the claim spans in ``marks``.

    ``marks`` is ``{claim_id: note}``. Anchors never reach the reader, so anything
    the state knows about a claim and the reader must see has to become prose
    before ``strip``. It is applied after the last rewrite rather than handed to
    the writer: a note the model carried could be reworded or dropped, and a note
    read from S* at assembly cannot. R1's 72 no-publication paragraphs reached the
    reader with nothing to set them apart from cited prose.
    """
    if not marks:
        return str(markdown or "")

    def _note_after(match):
        try:
            claim_id = str(json.loads(match.group(1)).get("id", ""))
        except (ValueError, TypeError, AttributeError):
            return match.group(0)
        note = marks.get(claim_id)
        return f"{match.group(0)}\n\n{note}" if note else match.group(0)

    return ANCHOR_OPEN_RE.sub(_note_after, str(markdown or ""))


def strip(markdown):
    """The human-facing form: the same prose with every anchor removed."""
    without = _ANY_ANCHOR_RE.sub("", str(markdown or ""))
    return re.sub(r"\n{3,}", "\n\n", without).strip()


def claim_spans(markdown_or_spans):
    """``{claim_id: Span}`` for every well-formed claim span, first wins."""
    spans = (markdown_or_spans if isinstance(markdown_or_spans, list)
             else parse(markdown_or_spans))
    out = {}
    for span in spans:
        if span.kind == CLAIM and span.claim_id and not span.malformed:
            out.setdefault(span.claim_id, span)
    return out
