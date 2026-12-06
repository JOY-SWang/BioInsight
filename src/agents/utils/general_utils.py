def get_pubmed_link(pmid):
    return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}"


def extract_pmids_from_citations(citations):
    """Normalize model-returned citation strings into a de-duplicated PMID list."""
    import re

    if not citations:
        return []
    if isinstance(citations, str):
        citations = [citations]

    pmids = []
    seen = set()
    for citation in citations:
        for pmid in re.findall(r'(?:PubMed|PMID)?\s*:?\s*(\d{5,})', str(citation)):
            if pmid not in seen:
                seen.add(pmid)
                pmids.append(pmid)
    return pmids


def citation_links_markdown(citations):
    pmids = extract_pmids_from_citations(citations)
    return " ".join(
        f"[PubMed:{pmid}]({get_pubmed_link(pmid)})"
        for pmid in pmids
    )


def append_citations_to_paragraphs(text, citations):
    """Fallback citation attachment for paragraphs that have NO inline citation.

    The reasoning agents now embed citations inline (e.g. ``(PubMed:12345678)``)
    immediately after the specific claim they support, which preserves the
    claim-to-reference link. This helper therefore only acts as a safety net: it
    appends the supplied citation list to a narrative paragraph ONLY when that
    paragraph contains no inline citation at all. Tables, headings, figures, and
    already-cited lines are left untouched, so we never produce the "wall of
    citations" dump at the end of an already-cited paragraph.
    """
    import re

    citation_text = citation_links_markdown(citations)
    if not text or not citation_text:
        return text or ""

    # Any of these signal a line that already carries an inline citation, so the
    # bulk fallback must NOT be appended to it.
    inline_cite_re = re.compile(
        r'pubmed\.ncbi\.nlm\.nih\.gov'
        r'|\[PubMed:\d+\]'
        r'|\[\[\d+\]\]'
        r'|(?:PubMed|PMID)\s*:?\s*\d{4,}'   # inline (PubMed:12345678) / PMID: 12345678
        r'|\(\s*\d{5,}\s*[\),;]',           # inline bare-id parenthetical, e.g. (12345678)
        re.IGNORECASE,
    )

    out = []
    for line in str(text).splitlines():
        stripped = line.strip()
        if not stripped:
            out.append(line)
            continue
        if (
            stripped.startswith("#")
            or stripped.startswith("|")
            or stripped.startswith("!")
            or stripped.startswith("[")
            or stripped.startswith("<")
            or inline_cite_re.search(stripped)
        ):
            out.append(line)
            continue
        out.append(line.rstrip() + " " + citation_text)
    return "\n".join(out)

def format_citations_inline(report_draft):
    import re

    # Step 1: Special case for (e.g., PMID:..., ...)
    eg_pattern = re.compile(r'\(e\.g\.,\s*(.*?)\)')

    pmid_to_number = {}
    ordered_pmids = []

    def replace_eg_block(match):
        original = match.group(0)
        content = match.group(1)

        pmid_matches = re.findall(r'(?:PMID:|PubMed:)?\s*(\d{5,})', content)
        replacement = "(e.g., "
        seen = set()
        for i, pmid in enumerate(pmid_matches):
            if pmid not in pmid_to_number:
                pmid_to_number[pmid] = len(ordered_pmids) + 1
                ordered_pmids.append(pmid)
            if pmid not in seen:
                if i > 0:
                    replacement += ", "
                replacement += f"[[{pmid_to_number[pmid]}]]({get_pubmed_link(pmid)})"
                seen.add(pmid)
        replacement += ")"
        return replacement

    report_draft = re.sub(eg_pattern, replace_eg_block, report_draft)

    # Step 2: General citations
    pattern = re.compile(r"""
        \[PubMed:(\d+)\]\(https?://pubmed\.ncbi\.nlm\.nih\.gov/\d+\)     # [PubMed:12345678](...)
        |
        \(
            (?:
                (?:PubMed|PMID):\s*\d+ | \d+                              # PubMed:12345678 or just digits
            )
            (?:
                [,;]\s*
                (?:
                    (?:PubMed|PMID):\s*\d+ | \d+
                )
            )*
        \)
    """, re.VERBOSE)

    citation_blocks = list(pattern.finditer(report_draft))

    for block in citation_blocks:
        raw_text = block.group(0)
        pmid_matches = re.findall(r'(?:PubMed|PMID):\s*(\d+)|\b(\d{5,})\b', raw_text)
        for match in pmid_matches:
            pmid = match[0] if match[0] else match[1]
            if pmid not in pmid_to_number:
                pmid_to_number[pmid] = len(ordered_pmids) + 1
                ordered_pmids.append(pmid)

    def replace_citation(match):
        raw_text = match.group(0)
        pmid_matches = re.findall(r'(?:PubMed|PMID):\s*(\d+)|\b(\d{5,})\b', raw_text)
        replacement = ""
        seen = set()
        for match in pmid_matches:
            pmid = match[0] if match[0] else match[1]
            if pmid in pmid_to_number and pmid not in seen:
                number = pmid_to_number[pmid]
                replacement += f"[[{number}]]({get_pubmed_link(pmid)}) "
                seen.add(pmid)
        return replacement.strip()

    formatted_text = re.sub(pattern, replace_citation, report_draft)

    return formatted_text, ordered_pmids
