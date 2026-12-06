"""Polish R before freezing S*, then serialize its stored R2 without a model.

The LLM produces a narrative document, not HTML. Its accepted spans and reference
metadata live in EvidenceState.attributes so old state files remain readable.
The final projector only serializes that document; it does not polish prose.
"""
import copy
import hashlib
import json
import re
from pathlib import Path

from . import document, gate
from .utils.general_utils import get_pubmed_link


# Explicit citations only: ordinary years, counts and "e.g." parentheses are prose.
_CITES = re.compile(
    r"\[(?:\[[^\]]*\]|[^\[\]])*\]\(https?://pubmed\.ncbi\.nlm\.nih\.gov/(?P<link>\d{5,9})/?\)"
    r"|https?://pubmed\.ncbi\.nlm\.nih\.gov/(?P<url>\d{5,9})/?"
    r"|(?P<group>[\[(](?:PubMed|PMID):\s*\d{5,9}(?:\s*[,;]\s*(?:(?:PubMed|PMID):\s*)?\d{5,9})*[\])])"
    r"|(?:PubMed|PMID):\s*(?P<label>\d{5,9})(?!\d)", re.IGNORECASE)


def _ids(match):
    if match.group("group"):
        return re.findall(r"\d{5,9}", match.group("group"))
    return [match.group("link") or match.group("url") or match.group("label")]


def _citations(text):
    return {pmid for match in _CITES.finditer(text) for pmid in _ids(match)}


def gate_text(text):
    """Give the gate the same explicit IDs the serializer reads; retain anchors."""
    if not isinstance(text, str):
        return text
    parts = re.split(r"(<!--\s*/?\s*claim\b.*?-->)", text, flags=re.DOTALL)
    return "".join(part if part.startswith("<!--") else _CITES.sub(
        lambda m: " ".join(f"(PubMed:{p})" for p in _ids(m)), part) for part in parts)


def _fingerprint(state):
    payload = state.to_dict()
    payload["attributes"] = {k: v for k, v in payload["attributes"].items()
                             if k != "report_r2"}
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _chunks(draft, limit=12000):
    # Never split a claim anchor or a Markdown table across model calls.
    blocks = []
    for span in document.parse(draft):
        if span.kind == document.CLAIM:
            blocks.append(document.render([span]))
        else:
            blocks.extend(p for p in re.split(r"\n\s*\n", span.text) if p.strip())
    current, size = [], 0
    for block in blocks:
        if current and size + len(block) > limit:
            yield "\n\n".join(current)
            current, size = [], 0
        current.append(block)
        size += len(block) + 2
    if current:
        yield "\n\n".join(current)


def polish(state, draft, produce, references=None, model="", notes=None):
    """Gate each polished chunk, then freeze R2 in S; produce(text, context, i).

    A failed rewrite falls back only to a source chunk that itself passes against
    the state. No partial or unvalidated R2 is stored. This does not alter R.
    """
    spans, fallback = [], []
    for index, source in enumerate(_chunks(draft)):
        source_spans = document.parse(source)
        source_claims = document.claim_spans(source_spans)
        visible_source = document.strip(source)
        claims = {cid: {"certainty": c.certainty, "qualifiers": c.qualifiers}
                  for cid, c in state.claims.items() if cid in source_claims}
        # Use the gate's identifier readers on both sides of this boundary.
        source_cites = {}
        required = set()
        for span in source_spans:
            held = state.pmids()
            if span.kind == document.CLAIM and span.claim_id in state.claims:
                held = {state.evidence[eid].pmid for eid in state.claims[span.claim_id].evidence_ids
                        if eid in state.evidence}
                source_cites[span.claim_id] = _citations(span.text) & held
            required.update(_citations(span.text) & held)
        context = {"source_text": gate_text(source), "claims": claims,
                   "request": {"disease": state.disease},
                   "placement_vocabulary": [e.attributes.get("symbol") or e.label
                                            for e in state.genes()],
                   "expected_publications": sorted(required),
                   "expected_terms": sorted(gate._term_ids(visible_source) & state.held_identifiers()),
                   "required_publications": sorted(required),
                   "required_terms": sorted(gate._term_ids(visible_source) & state.held_identifiers())}
        # A single oversized table/claim stays intact rather than exceeding the model budget.
        candidate = produce(source, context, index) if len(source) <= 12000 else source
        scaffold = lambda text: [line.strip() for line in document.strip(text or "").splitlines()
                                 if line.lstrip().startswith(("#", "|", "!"))]

        def admitted(text):
            verdict = gate.evaluate(gate.SYNTHESIS, "Finalize_Report", gate_text(text), context)
            cited = {cid: _citations(span.text) for cid, span in
                     document.claim_spans(document.parse(text or "")).items()}
            return (verdict.passed and cited == source_cites
                    and _citations(document.strip(text)) == required
                    and scaffold(text) == scaffold(source))

        if not admitted(candidate):
            if not admitted(source):
                raise ValueError(f"R2 section {index} and its source fail state or claim fidelity checks")
            candidate = source
            fallback.append(index)
        spans.extend(document.parse(candidate))
    if not spans:
        raise ValueError("R2 cannot be frozen from an empty report")
    record = {"schema": "biorelay-report-r2-1", "model": model,
              "source_sha256": _fingerprint(state),
              "spans": [span.to_dict() for span in spans],
              "references": copy.deepcopy(references or {}),
              "claim_notes": copy.deepcopy(notes or {}),
              "fallback_sections": fallback}
    state.attributes["report_r2"] = record
    return record


def render(state):
    """Deterministic R2 Markdown from S* alone; legacy states return None."""
    record = state.attributes.get("report_r2")
    if record is None:
        return None
    if record["source_sha256"] != _fingerprint(state):
        raise ValueError("R2 belongs to a different evidence state; polish it again")
    anchored = document.render([document.Span(**s) for s in record["spans"]])
    text = document.strip(document.mark(anchored, record["claim_notes"]))
    ordered = []

    def cite(match):
        links = []
        for pmid in _ids(match):
            if pmid not in state.pmids():
                raise ValueError(f"R2 citation {pmid} is absent from the evidence state")
            if pmid not in ordered:
                ordered.append(pmid)
            links.append(f"[{ordered.index(pmid) + 1}]({get_pubmed_link(pmid)})")
        return " ".join(links)

    formatted = _CITES.sub(cite, text)
    metadata = record["references"]
    held = {e.pmid: e for e in state.evidence.values()}
    refs = []
    for i, pmid in enumerate(ordered, 1):
        info = metadata.get(pmid)
        if not info:
            e = held.get(pmid)
            info = f"{e.title}. *{e.journal}*. {e.year}." if e else f"PubMed:{pmid}"
        refs.append(f"[{i}]({get_pubmed_link(pmid)}) {info}")
    return formatted + "\n\n## References\n\n" + "\n\n".join(refs)


def write_html(markdown_text, path):
    """Write the already-projected R2; no model, source lookup or state mutation."""
    import markdown
    body = markdown.markdown(markdown_text, extensions=["tables"])
    style = ("body{max-width:1000px;margin:40px auto;padding:0 24px;font:16px/1.6 Arial,sans-serif}"
             "table{border-collapse:collapse;width:100%}th,td{border:1px solid #ddd;padding:8px}"
             "img{max-width:100%;height:auto}a{color:#176597}")
    Path(path).write_text('<!doctype html><html><head><meta charset="utf-8">'
                          f"<style>{style}</style></head><body>{body}</body></html>", encoding="utf-8")
