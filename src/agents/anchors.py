"""What names a supplied record, read from the record alone.

The gate's statement checks (``gate._check_statements``, the set-aside reason
check) need to know, for each record a call was handed, which words say what
that record is about: a STRING partner, a GO term, a pathway, the function
statement a publication is a reference for. The gate cannot know this -- it is
generic over packets -- so the caller declares it in ``context["record_anchors"]``,
and this module is the one place that derives it.

It reads a record's ``id``, ``type`` and ``text`` and nothing else. A benchmark
record also carries what its scorer needs (``role``, ``about_protein``,
``supports``) and its task carries the required evidence E*; reading any of
those would make the gate enforce the benchmark's answer key instead of what
the call was shown. ``test_anchors.py`` pins that the output does not change
when they are removed.

``supplied_pairs`` is the same declaration for the relation check: the protein
pairs a call was given, from its interaction edges and from function records
that name two of the call's proteins.

Standard library only.
"""

import re

# BioInsight-3k: "GNAS is associated with ADGRG2 in STRING (combined score 0.85)."
# BioInsight-1k: "KALRN interacts with the case protein (functional_association, ...)"
_PPI_3K = re.compile(r"^\s*(\S+) is associated with (\S+) in STRING")
_PPI_1K = re.compile(r"^\s*(\S+) interacts with the case protein")
# "Gene Ontology annotation of APOA2: cholesterol efflux."
_GO_3K = re.compile(r"^\s*Gene Ontology annotation of (\S+):\s*(.+?)\.?\s*$", re.S)
# "ASS1 is a member of the Reactome pathway Urea cycle." / "Reactome pathway Urea cycle"
_REACTOME_3K = re.compile(r"^\s*(\S+) is a member of the Reactome pathway (.+?)\.?\s*$", re.S)
_REACTOME_1K = re.compile(r"^\s*Reactome pathway (.+?)\.?\s*$", re.S)
# "Publication PMID:23999003 about SYT1. UniProt cites it as a reference for ..."
_PUBLICATION_3K = re.compile(r"^\s*Publication PMID:\s*\d+ about (\S+?)\.")
_QUOTED = re.compile(r'"([^"]{3,})"')
_RECORD_ID = re.compile(r"\bE:[A-Za-z_]+:[A-Za-z0-9:._\-]*[A-Za-z0-9]")
_DISEASE_NAMES = ["UK Biobank", "UKB", "hazard ratio", "HR"]
_SYMBOL = re.compile(r"\b[A-Z][A-Z0-9]{2,}(?:-[A-Z0-9]+)?\b")


def _namespace(identifier):
    parts = str(identifier).split(":")
    return parts[1] if len(parts) > 2 and parts[0] == "E" else ""


def _anchor(names=(), named_by=(), backs=(), quote=""):
    return {"names": [n for n in names if n], "named_by": [list(g) for g in named_by if g],
            "backs": list(backs), "quote": quote}


def _ppi(identifier, text, subject):
    match = _PPI_3K.match(text)
    if match:
        a, b = match.group(1), match.group(2)
        if b == subject:
            return _anchor([a], [[a]])
        if a == subject:
            return _anchor([b], [[b]])
        # A sibling's edge: about two other proteins. Naming one of them is not
        # talking about this record; naming both is.
        return _anchor([a, b], [[a, b]])
    match = _PPI_1K.match(text)
    partner = match.group(1) if match else str(identifier).split(":", 2)[-1]
    return _anchor([partner], [[partner]])


def _with_protein(names, protein, subject):
    return names + ([protein] if protein and protein != subject else [])


def for_record(record, subject):
    """The anchor of one record: ``{"names", "named_by", "backs", "quote"}``."""
    identifier = str(record.get("id") or "")
    text = str(record.get("text") or "")
    kind = _namespace(identifier)
    if kind == "ppi" or record.get("type") == "ppi":
        return _ppi(identifier, text, subject)
    if kind == "go":
        match = _GO_3K.match(text)
        if match:
            return _anchor(_with_protein([match.group(2).strip()], match.group(1), subject))
        return _anchor([text.strip().rstrip(".")])
    if kind == "reactome":
        match = _REACTOME_3K.match(text)
        if match:
            return _anchor(_with_protein([match.group(2).strip()], match.group(1), subject))
        match = _REACTOME_1K.match(text)
        return _anchor([match.group(1).strip()] if match else [])
    if kind == "pmid" or record.get("type") == "literature":
        backs = sorted({m.group(0) for m in _RECORD_ID.finditer(text)} - {identifier})
        names = [phrase.strip() for phrase in _QUOTED.findall(text)]
        match = _PUBLICATION_3K.match(text)
        about = match.group(1) if match else ""
        # A bare "publication PMID:N" has nothing to name it by, and is exempt.
        return _anchor(_with_protein(names, about, subject), backs=backs)
    if kind in ("ukb", "uniprot_disease") or record.get("type") == "disease_association":
        return _anchor(list(_DISEASE_NAMES))
    # A function statement, or anything else with no shorter name: quoting it
    # is the only way to say which one is meant.
    return _anchor(quote=text)


def for_records(records, subject):
    """``{record id: anchor}`` for every record a call was handed.

    A publication that is a reference for another supplied record is also named
    by that record's text: "HNRNPUL1 acts as a basic transcriptional regulator
    (PubMed:12489984)" restates the function statement the paper is cited for,
    and says what the paper is about as plainly as citing the statement would.
    """
    records = [r for r in records or () if r.get("id")]
    texts = {str(r.get("id")): str(r.get("text") or "") for r in records}
    out = {}
    for record in records:
        anchor = for_record(record, subject)
        if anchor["backs"] and not anchor["quote"]:
            anchor["quote"] = " ".join(texts[b] for b in anchor["backs"] if b in texts)
        out[str(record.get("id"))] = anchor
    return out


def supplied_pairs(edges=(), function_texts=None, symbols=None):
    """The protein pairs one call was handed, for ``C.relation_not_backed``.

    ``edges``: ``(a, b, physical)`` for each interaction edge the call was given,
    ``physical`` true when an experimental or curated channel backs it.
    ``function_texts``: ``{symbol: function record text}``; a record of one
    protein that names another of ``symbols`` supplies that pair, never as a
    physical one. With ``symbols=None`` any symbol the record names counts: a
    record reading "binds to and is activated by its ligand CD70" was handed to
    the call, CD70 included. Returns ``[{"pair": [a, b], "physical": bool}]``.
    """
    pairs = {}
    for edge in edges or ():
        a, b = str(edge[0]).strip(), str(edge[1]).strip()
        physical = bool(edge[2]) if len(edge) > 2 else False
        if a and b and a != b:
            key = tuple(sorted((a, b)))
            pairs[key] = pairs.get(key, False) or physical
    known = None if symbols is None else {str(s) for s in symbols}
    for owner, text in (function_texts or {}).items():
        named = set(_SYMBOL.findall(str(text or "")))
        named = (named if known is None else named & known) | {str(owner)}
        # Every two proteins the record names together, not only the owner and
        # one other: "Receptor for EDA that activates JNK via TRAF3 and TRAF6"
        # restated from the record it was handed is backed by that record.
        for a in named:
            for b in named:
                if a < b:
                    pairs.setdefault((a, b), False)
    return [{"pair": list(key), "physical": physical}
            for key, physical in sorted(pairs.items())]
