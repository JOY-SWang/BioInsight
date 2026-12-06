"""Export the finalized gainState evidence state as R2 and the interactive v3 report."""
import argparse
import html as html_mod
import json
import re
from collections import defaultdict
from pathlib import Path

from agents import budgets, final_report, gate
from agents import state as evidence_state
from agents.utils.drug_target_utils import build_drug_target_evidence, render_drug_target_summary_html
from agents.utils.source_taxonomy import GROUP_LABELS, GROUP_ORDER, RANKED_GROUPS


PROTEIN_COLOR = "#6b7280"


PATHWAY_COLOR = "#016994"


DISEASE_COLORS = {
    "cardiac": {"pathway": PATHWAY_COLOR, "protein": PROTEIN_COLOR, "drug": "#1b5e20"},
    "neuro":   {"pathway": PATHWAY_COLOR, "protein": PROTEIN_COLOR, "drug": "#1b5e20"},
    "immun":   {"pathway": PATHWAY_COLOR, "protein": PROTEIN_COLOR, "drug": "#e65100"},
    "kidney":  {"pathway": PATHWAY_COLOR, "protein": PROTEIN_COLOR, "drug": "#1a237e"},
    "liver":   {"pathway": PATHWAY_COLOR, "protein": PROTEIN_COLOR, "drug": "#004d40"},
    "default": {"pathway": PATHWAY_COLOR, "protein": PROTEIN_COLOR, "drug": "#27ae60"},
}


_PATHWAY_FAMILY_PREFIXES = [
    (("metalloproteinase", "metalloprotease"), ("MMP", "TIMP", "ADAM", "ADAMTS")),
    (("interleukin",), ("IL",)),
    (("chemokine",), ("CXCL", "CCL", "CX3CL", "XCL", "CXCR", "CCR")),
    (("collagen",), ("COL",)),
    (("tumor necrosis factor", "tumour necrosis factor"), ("TNF", "TNFRSF", "TNFSF")),
    (("integrin",), ("ITGA", "ITGB", "ITG")),
    (("complement",), ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "CFB", "CFH", "CFD")),
    (("caspase", "apoptos"), ("CASP",)),
    (("matrix metalloprotein",), ("MMP", "TIMP")),
    (("fibroblast growth factor",), ("FGF",)),
    (("wnt",), ("WNT", "FZD")),
    (("notch",), ("NOTCH", "DLL", "JAG")),
    (("histone",), ("HIST", "H1", "H2A", "H2B", "H3", "H4")),
]


def pathway_core_family_members(pathway_name, genes):
    """Return the subset of ``genes`` whose symbol matches the pathway's named
    protein family (heuristic, based on gene-symbol prefixes)."""
    name = (pathway_name or "").lower()
    prefixes = []
    for keywords, prefs in _PATHWAY_FAMILY_PREFIXES:
        if any(k in name for k in keywords):
            prefixes.extend(prefs)
    if not prefixes:
        return []
    prefixes = tuple(prefixes)
    return [g for g in genes if str(g).upper().startswith(prefixes)]


_TAG_RE   = re.compile(r"<[^>]+>")


_SPACE_RE = re.compile(r"\s+")


def strip_tags(text: str) -> str:
    return _SPACE_RE.sub(" ", _TAG_RE.sub(" ", text)).strip()


def decode_entities(text: str) -> str:
    return (text.replace("&lt;", "<").replace("&gt;", ">")
                .replace("&amp;", "&").replace("&nbsp;", " ")
                .replace("&#39;", "'").replace("&quot;", '"'))


def clean_text(text: str) -> str:
    return decode_entities(strip_tags(text))


def first_sentence(text: str, max_chars: int = 280) -> str:
    """Return first ~2 sentences of plain text, capped at max_chars."""
    text = clean_text(text)
    # Split on period followed by space/end
    parts = re.split(r"(?<=[.!?])\s+", text)
    out = ""
    for p in parts:
        candidate = (out + " " + p).strip()
        if len(candidate) > max_chars:
            break
        out = candidate
    return out.strip() or _cut_at_word_boundary(text, max_chars)


def _cut_at_word_boundary(text: str, max_chars: int) -> str:
    """Truncate without splitting a token, because a split citation is a lie.

    The fallback used to be ``text[:max_chars]``, which cuts wherever the count
    runs out. When that landed inside a citation it produced an identifier that
    looks real and is not -- PubMed:39407894 became PubMed:3940, four digits
    being enough to satisfy any PMID pattern -- and the gate reported it as a
    publication the projection had introduced. It was right to: a projection
    that renders PubMed:3940 is asserting a paper nobody wrote.
    """
    if len(text) <= max_chars:
        return text.strip()
    cut = text[:max_chars]
    if not text[max_chars].isspace() and " " in cut:
        cut = cut[:cut.rfind(" ")]
    # A citation whose digits the cut removed leaves an opener with nothing
    # after it. Harmless to the gate, which needs digits to see a PMID, but it
    # reads as a defect, so it goes too.
    cut = re.sub(r"[\(\[]?\s*(?:PubMed|PMID)\s*[:#]?\s*$", "", cut,
                 flags=re.IGNORECASE)
    return cut.strip()


_CLAIM_CITE_RE = re.compile(
    r"\(\s*(?:(?:PubMed|PMID)\s*:\s*\d{4,}\s*[,;]?\s*)+\)", re.IGNORECASE)


def render_claim_with_inline_cites(text: str) -> str:
    """Claim text from S* as paragraph HTML, each citation kept where it sits."""
    placeholders: list[str] = []

    def _stash(m):
        anchors = " ".join(
            f'<a class="inline-cite" target="_blank" '
            f'href="https://pubmed.ncbi.nlm.nih.gov/{pmid}">[PubMed:{pmid}]</a>'
            for pmid in re.findall(r"\d{4,}", m.group(0))
        )
        token = f"\x00CITE{len(placeholders)}\x00"
        placeholders.append(anchors)
        return f" {token} "

    protected = _CLAIM_CITE_RE.sub(_stash, text or "")
    out = html_mod.escape(clean_text(protected))
    out = re.sub(r"\s+", " ", out).strip()
    for i, anchor in enumerate(placeholders):
        out = out.replace(f"\x00CITE{i}\x00", anchor)
    return re.sub(r"\s+([,.;:)])", r"\1", out)


def _claim_paragraphs(text: str) -> list[str]:
    """Paragraphs of a claim.

    Unlike the legacy path there is nothing to filter out here: claim text comes
    from the state, not from scraped prose, so every paragraph is content that
    was accepted. Dropping a short one would silently discard a supported claim.
    """
    return [b.strip() for b in re.split(r"\n\s*\n", str(text or "")) if b.strip()]


def project_state(state, top_n: int = 10, enable_ppi: bool = True,
                  enable_pharmaco: bool = True) -> dict:
    """One deterministic projector, two views of the same finalized S*.

    R2's LLM-polished document was admitted before S* was saved. Here it is
    serialized, while D's topology is built from the typed evidence records.
    No model or external evidence source is consulted for either view.
    """
    report = final_report.render(state)
    info, proteins, omissions = build_info_from_state(state, top_n=top_n)
    interactions = held_interactions_from_state(state)
    drugs = held_drug_targets_from_state(state)
    memberships = held_memberships_from_state(state)
    labels = {e.curie: (e.label or e.curie) for e in state.entities.values()
              if e.attributes.get("role") == "drug_indication"}
    elements = build_elements(info["pathways"], proteins,
        enable_ppi=enable_ppi, enable_pharmaco=enable_pharmaco,
        held_interactions=interactions, held_drugs=drugs,
        indication_state_labels=labels, held_memberships=memberships)
    return {"R2": report, "D": {"info": info, "proteins": proteins,
            "omissions": omissions, "elements": elements,
            "interactions": interactions, "drugs": drugs, "memberships": memberships}}


def build_info_from_state(state, top_n: int = 10) -> tuple[dict, dict, dict]:
    """Project S* into ``(info, proteins, omissions)`` for the interface builders.

    ``omissions`` maps a declared budget name to the items that budget set aside.
    D renders the top ``top_n`` ranked terms; the rest are omitted by a display
    limit this run declares, not lost, and the gate needs the difference. Handing
    back only what was kept is what made the coverage check vacuous: it compared
    the rendered terms against the rendered output.
    """
    proteins: dict = {}
    symbol_by_curie: dict = {}
    for entity in state.genes():
        symbol = entity.attributes.get("symbol") or entity.label
        symbol_by_curie[entity.curie] = symbol
        proteins[symbol] = {
            "name": symbol,
            "curie": entity.curie,
            "desc": entity.attributes.get("desc", ""),
            "hr_str": entity.attributes.get("hr_str", ""),
            "hr_val": entity.attributes.get("hr_val", ""),
            "hr_float": entity.attributes.get("hr_float", 1.0),
            "pval_str": entity.attributes.get("pval_str", ""),
        }

    ranked_terms, over_budget = budgets.apply_budget(
        state.terms(RANKED_GROUPS), top_n)
    omissions = {"projection_terms": [term.attributes.get("native", term.curie)
                                      for term in over_budget]}

    pathways: list[dict] = []
    for idx, term in enumerate(ranked_terms, start=1):
        native = term.attributes.get("native", term.curie)
        member_proteins = [symbol_by_curie.get(g.curie, g.label)
                           for g in state.genes_for_term(term.curie)]

        claims = state.claims_for_term(term.curie)
        claim_text = "\n\n".join(c.text for c in claims if c.text)
        context = clean_text(claim_text)

        pmids, refs = [], []
        for claim in claims:
            for eid in claim.evidence_ids:
                record = state.evidence.get(eid)
                if record is None or not record.pmid or record.pmid in pmids:
                    continue
                pmids.append(record.pmid)
                refs.append(
                    f'[{len(refs) + 1}] {record.title}. '
                    f'<em>{record.journal}</em>. {record.year}. '
                    f'<a href="https://pubmed.ncbi.nlm.nih.gov/{record.pmid}" '
                    f'target="_blank">PubMed</a>'
                )

        # A "context protein" layer used to be derived here: every input symbol
        # the term's claim text matched by regex, rendered as a dashed
        # "mentioned in context" edge to the pathway, as an amber list on the
        # pathway card, and as a node on the canvas. S* held no relation behind
        # any of it. The C_k audit found the one that shows why it cannot stay:
        # CD4 attached to an immunoregulatory pathway because the claims say
        # "CD4+ T cells" -- a cell-type marker, not the protein. D renders only
        # the memberships S* holds.

        pathways.append({
            "id":       f"P{idx}",
            "termId":   native,
            "name":     term.label,
            "count":    term.attributes.get("intersection_size", len(member_proteins)),
            "score":    term.attributes.get("score", ""),
            "pval":     term.attributes.get("p_value", ""),
            "source":   term.attributes.get("evidence_label", ""),
            "context":  context,
            "context_html": "\n".join(
                f"<p>{render_claim_with_inline_cites(p)}</p>"
                for p in _claim_paragraphs(claim_text)),
            "summary":  first_sentence(context, 260),
            "img_src":  term.attributes.get("ppi_image", "") or "",
            "proteins": member_proteins,
            "member_proteins":  member_proteins,
            "core_family":      pathway_core_family_members(term.label, member_proteins),
            "pmids":    pmids,
            "refs":     refs,
        })

    # Literature-evidence counts per gene, mirroring the legacy path.
    gene_pmids: dict[str, set[str]] = defaultdict(set)
    gene_pathways: dict[str, set[str]] = defaultdict(set)
    for pathway in pathways:
        for gene in pathway["proteins"]:
            gene_pmids[gene].update(pathway["pmids"])
            gene_pathways[gene].add(pathway["id"])

    evidence_by_pmid = {}
    for record in state.evidence.values():
        evidence_by_pmid.setdefault(record.pmid, record)

    for gene, info in proteins.items():
        info["lit_pmids"] = sorted(gene_pmids.get(gene, set()))
        info["lit_count"] = len(info["lit_pmids"])
        info["pathway_ids"] = sorted(gene_pathways.get(gene, set()))
        info["pathway_hits"] = len(info["pathway_ids"])
        info["lit_refs"] = []
        for number, pmid in enumerate(info["lit_pmids"], start=1):
            record = evidence_by_pmid.get(pmid)
            info["lit_refs"].append({
                "pmid": pmid,
                "num": str(number),
                "title": record.title if record else "",
                "journal": record.journal if record else "",
                "year": record.year if record else "",
            })

    supporting = []
    for term in state.terms():
        group = term.attributes.get("evidence_group")
        if group in RANKED_GROUPS:
            continue
        supporting.append({
            "termId": term.attributes.get("native", term.curie),
            "name": term.label,
            "count": term.attributes.get("intersection_size", ""),
            "score": term.attributes.get("score", ""),
            "pval": term.attributes.get("p_value", ""),
            "group": group,
            "evidence_label": term.attributes.get("evidence_label", ""),
            "group_label": GROUP_LABELS.get(group, "Other Evidence"),
        })

    attributes = state.attributes or {}
    n_case = attributes.get("n_case") or 0
    n_control = attributes.get("n_control") or 0
    info = {
        "disease_name":    state.disease,
        "n_proteins":      attributes.get("n_proteins") or len(proteins),
        "n_pathways":      attributes.get("n_enriched_terms") or len(ranked_terms),
        "n_participants":  (int(n_case) + int(n_control)) if n_case or n_control else 0,
        # The report's introduction is R's projection of the state, not part of
        # the state; the interface synthesizes its own overview from S*.
        "intro_paragraphs": [],
        "pathways":        pathways,
        "supporting_fallback": supporting,
    }
    return info, proteins, omissions


def _js_str(s: str) -> str:
    """Escape a Python string for embedding in a JS single-quoted literal."""
    return (s.replace("\\", "\\\\")
             .replace("'", "\\'")
             .replace("\n", " ")
             .replace("\r", " "))


PROJECTION_MAX_EDGES = 120


PROJECTION_MAX_DRUGS = 40


PROJECTION_MAX_INDICATIONS = 30


def held_interactions_from_state(state):
    """S*'s associations, keyed by the symbol pair D renders them under.

    Built once and used twice -- to project the edges and to validate them --
    so the renderer and the gate cannot be looking at different sets. When they
    were built separately, D re-fetched its own interaction layer and 86% of the
    shared edges arrived carrying a narrower channel set than S* recorded.
    """
    held = {}
    for record in state.interactions.values():
        subject = state.entity(record.subject)
        obj = state.entity(record.object)
        if subject is None or obj is None:
            continue
        key = "|".join(sorted((subject.label.upper(), obj.label.upper())))
        held[key] = {
            "evidence_channels": list(record.evidence_channels),
            "interaction_type": record.interaction_type,
            "score": float(record.score or 0.0),
        }
    return held


def held_memberships_from_state(state):
    """S*'s gene-pathway memberships, keyed as D draws them: SYMBOL|term native.

    The third relation layer, and the last to be projected rather than assumed:
    until the C_k audit, D's pathway edges were never compared with S* at all,
    and one of them -- a "context" edge -- had no record behind it.
    """
    held = {}
    for assoc in state.associations.values():
        if assoc.predicate != evidence_state.PREDICATE_PARTICIPATES_IN:
            continue
        gene, term = state.entity(assoc.subject), state.entity(assoc.object)
        if gene is None or term is None:
            continue
        if gene.category != evidence_state.CATEGORY_GENE:
            continue
        native = term.attributes.get("native")
        if native:
            held[f"{gene.label.upper()}|{native}"] = {}
    return held


def held_drug_targets_from_state(state):
    """S*'s drug edges, keyed by the (drug, target) pair D renders them under.

    Built once and used twice, like the interaction layer -- to project the
    nodes and to validate them -- because a second derivation is how D came to
    render a drug layer S* had never heard of. Before this, D's drug nodes came
    from a keyword match over protein descriptions and a live API call inside
    the renderer; neither reached the state, so neither could be checked.

    The key is directed: a drug acts on a target, and sorting the pair the way
    the symmetric interaction key does would lose which end is which.
    """
    held = {}
    for record in state.drug_targets.values():
        drug = state.entity(record.subject)
        target = state.entity(record.object)
        if drug is None or target is None:
            continue
        key = f"{drug.label.upper()}|{target.label.upper()}"
        held[key] = {
            "action_type": record.action_type,
            "max_phase": int(record.max_phase or 0),
            "stage_label": record.stage_label,
            "drug_type": record.drug_type,
            "source": record.source,
            "mechanism": record.mechanism,
            "indications": list(record.indications),
            "indications_total": int(record.indications_total or 0),
            "drug_label": drug.label,
            "target_label": target.label,
        }
    return held


def _project_drug_targets(held, used_proteins, max_drugs=None):
    """Take D's drug layer from S* instead of fetching it again.

    Ranked by clinical stage first: when the display budget cuts, what survives
    should be the edges with the strongest evidence behind them, not whichever
    ones the source happened to list first. Returns the kept edges and the keys
    the cut set aside, so the gate can tell a declared omission from a loss.
    """
    if max_drugs is None:
        max_drugs = PROJECTION_MAX_DRUGS
    by_upper = {g.upper(): g for g in used_proteins}
    projected, off_view = [], []
    for key, record in held.items():
        drug_uc, _, target_uc = key.partition("|")
        gene = by_upper.get(target_uc)
        if not gene:
            # The target is not on the canvas, so its drug edge has nowhere to
            # attach. Absent for a different reason than the drug budget, and
            # reported under the budget that actually caused it -- lumping the
            # two together would attribute a protein-budget loss to the drug
            # budget, and which budget caused an omission is exactly what the
            # attrition accounting needs to keep apart.
            off_view.append(key)
            continue
        projected.append((key, record, gene))
    # Stage descending, then the drug name, so the order is total and the same
    # state always projects the same layer.
    projected.sort(key=lambda item: (-item[1]["max_phase"], item[0]))
    kept = projected[:max_drugs]
    over_budget = sorted(key for key, _, _ in projected[max_drugs:])
    return kept, over_budget, sorted(off_view)


def _project_interactions(held, used_proteins, max_edges=PROJECTION_MAX_EDGES):
    """Take D's edges from S* instead of fetching them again.

    Ordering is by recorded score and then by symbol pair, so the cut the
    display budget makes is the same cut on every run rather than whatever
    order a database happened to answer in. Both endpoints must already be
    rendered as nodes; an edge to a node that is not there is not a rendering
    of the association, it is a broken graph.
    """
    by_upper = {g.upper(): g for g in used_proteins}
    projected = []
    for key, record in held.items():
        a_uc, _, b_uc = key.partition("|")
        ga, gb = by_upper.get(a_uc), by_upper.get(b_uc)
        if not ga or not gb or ga == gb:
            continue
        projected.append((ga, gb, float(record.get("score") or 0.0),
                          list(record.get("evidence_channels") or []),
                          record.get("interaction_type") or ""))
    projected.sort(key=lambda e: (-e[2], e[0], e[1]))
    kept = projected[:max_edges]
    # What the budget set aside, named so the gate can tell a declared cut from
    # a silent loss. Reporting only the kept edges would make the two identical.
    kept_keys = {"|".join(sorted((a.upper(), b.upper()))) for a, b, *_ in kept}
    projected_keys = {"|".join(sorted((a.upper(), b.upper())))
                      for a, b, *_ in projected}
    # Two reasons an edge S* holds is not drawn, kept apart: the display budget
    # cut it, or one of its endpoints is not on the canvas. Both are declared,
    # but not under the same budget.
    over_budget = sorted(projected_keys - kept_keys)
    off_view = sorted(set(held) - projected_keys)
    return kept, over_budget, off_view


def build_elements(pathways: list[dict], proteins: dict, *,
                   enable_ppi: bool = True,
                   enable_pharmaco: bool = True,
                   held_interactions: dict,
                   held_drugs: dict | None = None,
                   indication_state_labels: dict | None = None,
                   held_memberships: dict | None = None
                   ) -> tuple[list, list, list, list, dict]:
    """
    Build Cytoscape elements: (pathway_nodes, protein_nodes, drug_nodes, edges).

    Edge `relation` labels are added on every edge:
      * gene → pathway        : "belongs to"
      * gene ↔ gene (STRING)  : "PPI"
      * gene → drug           : the action type S* recorded ("INHIBITOR", ...)
    """
    # What D actually renders as an association, for the gate to compare
    # against what the state holds, and what its display budget set aside.
    rendered_interactions: dict = {}
    budgeted_edges: list = []
    rendered_drug_targets: dict = {}
    budgeted_drugs: list = []
    # Relations whose endpoint never reached the canvas. Declared under the
    # protein budget, which is what removed the endpoint.
    off_view_edges: list = []
    off_view_drugs: list = []
    budgeted_indications: list = []
    indication_state_labels = indication_state_labels or {}
    rendered_memberships: dict = {}
    membership_omissions: dict = {}
    pathway_nodes: list[str] = []
    protein_nodes: list[str] = []
    drug_nodes:    list[str] = []
    edges:         list[str] = []

    # Collect all proteins that appear in at least one pathway
    used_proteins: set = set()
    for pw in pathways:
        used_proteins.update(p for p in pw["proteins"] if p in proteins)

    # If no proteins matched via text, fall back to ALL csv proteins
    if not used_proteins:
        used_proteins = set(proteins.keys())

    # ── Pathway nodes ──
    for pw in pathways:
        ctx_escaped = _js_str(pw["context"])
        name_escaped = _js_str(pw["name"])
        citation_html_escaped = _js_str(build_inline_citations_html(pw))
        pathway_nodes.append(
            f"{{ data: {{ id: '{pw['id']}', type: 'pathway', "
            f"termId: '{pw['termId']}', name: '{name_escaped}', "
            f"count: {pw['count']}, score: '{pw['score']}', pval: '{pw['pval']}', "
            f"source: '{pw['source']}', "
            f"context: '{ctx_escaped}', "
            f"citationHtml: '{citation_html_escaped}' }} }}"
        )

    # ── Protein nodes (rank by literature evidence) ──
    # Tie-break order: lit_count → pathway_hits → |HR − 1| → symbol.
    #
    # The symbol is the last component and it is not decoration. Without it the
    # key leaves genuine ties -- two proteins with the same literature count and
    # the same pathway hits -- and ``sorted`` is stable, so a tie keeps the input
    # order. The input is a set of strings, whose iteration order Python
    # randomises per process, so two renders of one state produced different
    # rankings and different litRank values. D was not reproducible, and nothing
    # in the output said so.
    def _rank_key(g: str):
        info = proteins.get(g, {})
        return (-(info.get("lit_count") or 0),
                -(info.get("pathway_hits") or 0),
                -abs((info.get("hr_float") or 1.0) - 1.0),
                g)

    sorted_genes = sorted(used_proteins, key=_rank_key)
    for rank, gene in enumerate(sorted_genes, start=1):
        p = proteins[gene]
        desc_esc = _js_str(p["desc"])
        lit_count   = int(p.get("lit_count") or 0)
        path_hits   = int(p.get("pathway_hits") or 0)
        protein_nodes.append(
            f"{{ data: {{ id: '{gene}', name: '{gene}', type: 'protein', "
            f"hr: '{p['hr_val']}', hr_ci: '{_js_str(p.get('hr_str') or '')}', pval: '{p['pval_str']}', "
            f"desc: '{desc_esc}', litCount: {lit_count}, pathwayHits: {path_hits}, "
            f"litRank: {rank} }} }}"
        )

    # ── Gene → Pathway edges ──
    # Enrichment membership only -- the relation S* holds as participates_in.
    # Each drawn edge is recorded for the gate, which compares it with S*.
    pathway_edge_seen: set = set()
    for pw in pathways:
        members = pw.get("member_proteins") or pw.get("proteins", [])
        for gene in members:
            if gene in used_proteins:
                key = (gene, pw["id"])
                if key in pathway_edge_seen:
                    continue
                pathway_edge_seen.add(key)
                rendered_memberships[f"{gene.upper()}|{pw['termId']}"] = {}
                edges.append(
                    f"{{ data: {{ source: '{gene}', target: '{pw['id']}', "
                    f"relation: 'pathway member', edge_type: 'pathway' }} }}"
                )

    # Held memberships not drawn, by the budget that removed them: the term was
    # not among those rendered, or the protein never reached the canvas. An
    # absence neither explains is left undeclared, so the gate reports it as a
    # loss.
    if held_memberships is not None:
        rendered_terms = {str(pw["termId"]) for pw in pathways}
        on_canvas = {g.upper() for g in used_proteins}
        for key in sorted(set(held_memberships) - set(rendered_memberships)):
            gene_uc, _, term = key.partition("|")
            if term not in rendered_terms:
                membership_omissions.setdefault("projection_terms", []).append(key)
            elif gene_uc not in on_canvas:
                membership_omissions.setdefault("projection_proteins", []).append(key)

    # The keyword-derived drug-category layer used to be built here: a node per
    # therapy class, matched from words in the protein's free-text description,
    # with an edge asserting that the protein is targeted by that class. It had
    # no source, reached no state, and could not be checked -- and an edge that
    # asserts a relation nothing holds is precisely what D is not allowed to
    # render. The classification survives where it belongs, as an annotation on
    # the protein's own tooltip, and the drug layer below is projected from S*.

    # ── Drug layer ──
    if enable_pharmaco and held_drugs is not None:
        # Projected. Every drug node and every drug edge below is one S* holds,
        # carrying the direction and the clinical stage S* recorded -- so D
        # cannot disagree with the state about what a drug does to a target, and
        # the gate's comparison is true by construction rather than by luck.
        kept, budgeted_drugs, off_view_drugs = _project_drug_targets(
            held_drugs, used_proteins)
        drug_id_by_label: dict[str, str] = {}
        drug_idx = 1
        for key, record, gene in kept:
            label = record["drug_label"]
            if label not in drug_id_by_label:
                did = f"PD{drug_idx}"
                drug_id_by_label[label] = did
                drug_idx += 1
                drug_nodes.append(
                    f"{{ data: {{ id: '{did}', name: '{_js_str(label)}', "
                    f"type: 'drug', subtype: 'pharmaco', "
                    f"approved: {'true' if record['max_phase'] >= 4 else 'false'}, "
                    f"max_phase: {record['max_phase']}, "
                    f"stage: '{_js_str(record['stage_label'])}', "
                    f"drug_type: '{_js_str(record['drug_type'])}', "
                    f"record_source: '{_js_str(record['source'])}', "
                    f"indications_total: {record['indications_total']} }} }}"
                )
            did = drug_id_by_label[label]
            # The edge carries the direction and the stage. Rendering it as a
            # bare adjacency would drop what makes it an assertion, and the
            # obligation for this projection says it may not.
            rendered_drug_targets[key] = {
                "action_type": record["action_type"],
                "max_phase": record["max_phase"],
            }
            edges.append(
                f"{{ data: {{ source: '{gene}', target: '{did}', "
                f"relation: '{_js_str(record['action_type'] or 'targets')}', "
                f"edge_type: 'pharmaco', "
                f"action_type: '{_js_str(record['action_type'])}', "
                f"max_phase: {record['max_phase']}, "
                f"stage: '{_js_str(record['stage_label'])}', "
                f"mechanism: '{_js_str(record['mechanism'])}' }} }}"
            )
        # ── Indication layer ──
        # The diseases the rendered drugs are studied or approved for. Mostly
        # *other* diseases than the one under analysis, which is the point: a
        # drug reached through a disease-associated protein but indicated
        # elsewhere is a repurposing hypothesis, and stating one takes a path of
        # three hops. D carries that path as a sequence of edges; a narrative
        # has to spend a paragraph on each one and start over for the next.
        indication_labels = {}
        for key, record, _gene in kept:
            for curie in record["indications"]:
                indication_labels.setdefault(curie, indication_state_labels.get(
                    curie, curie))
        ranked = sorted(indication_labels.items(),
                        key=lambda item: (item[1].lower(), item[0]))
        kept_indications = ranked[:PROJECTION_MAX_INDICATIONS]
        budgeted_indications = [curie for curie, _ in
                                ranked[PROJECTION_MAX_INDICATIONS:]]
        indication_id_by_curie = {}
        for idx, (curie, name) in enumerate(kept_indications, start=1):
            iid = f"IND{idx}"
            indication_id_by_curie[curie] = iid
            # The label, not the identifier: an opaque ontology code renders as
            # noise to a reader and collides with the enrichment term namespace.
            # The identifier stays in S*, where the gate reads it.
            drug_nodes.append(
                f"{{ data: {{ id: '{iid}', name: '{_js_str(name)}', "
                f"type: 'indication', subtype: 'indication' }} }}"
            )
        # A drug kept through two of its targets arrives as two records carrying
        # the same indications; the edge is drawn once.
        indication_edges_drawn: set = set()
        for key, record, _gene in kept:
            did = drug_id_by_label[record["drug_label"]]
            for curie in record["indications"]:
                iid = indication_id_by_curie.get(curie)
                if not iid or (did, iid) in indication_edges_drawn:
                    continue
                indication_edges_drawn.add((did, iid))
                # Approved drugs treat their indication; a candidate short of
                # approval has been studied against it. The hedge rides on the
                # edge, where a projection cannot drop it.
                relation = ("treats" if record["max_phase"] >= 4
                            else "studied in")
                edges.append(
                    f"{{ data: {{ source: '{did}', target: '{iid}', "
                    f"relation: '{relation}', edge_type: 'indication', "
                    f"max_phase: {record['max_phase']}, "
                    f"stage: '{_js_str(record['stage_label'])}' }} }}"
                )
    # ── Gene-gene associations (PPI) ──
    if enable_ppi:
        ppi_rows, budgeted_edges, off_view_edges = _project_interactions(
            held_interactions, used_proteins)

        ppi_seen = set()
        for ga, gb, score, channel_list, interaction_type in ppi_rows:
            key = tuple(sorted((ga, gb)))
            if key in ppi_seen:
                continue
            ppi_seen.add(key)
            rendered_interactions["|".join(sorted((ga.upper(), gb.upper())))] = {
                "evidence_channels": channel_list,
                "interaction_type": interaction_type,
            }
            edges.append(
                f"{{ data: {{ source: '{ga}', target: '{gb}', "
                f"relation: 'STRING PPI', edge_type: 'ppi', "
                f"channels: {json.dumps(channel_list)}, "
                f"interaction_type: '{interaction_type}', "
                f"score: {score:.2f} }} }}"
            )

    # What was drawn and what each budget set aside, per relation layer -- the
    # gate needs all of it and the element lists need none of it.
    projection = {
        "rendered_interactions": rendered_interactions,
        "budgeted_edges": budgeted_edges,
        "rendered_drug_targets": rendered_drug_targets,
        "budgeted_drugs": budgeted_drugs,
        "off_view": sorted(off_view_edges) + sorted(off_view_drugs),
        "budgeted_indications": sorted(budgeted_indications),
        "rendered_memberships": rendered_memberships,
        "membership_omissions": membership_omissions,
    }
    return pathway_nodes, protein_nodes, drug_nodes, edges, projection


def pick_colors(disease_name: str) -> dict:
    name_lc = disease_name.lower()
    if any(k in name_lc for k in ["atrial", "heart", "cardiac", "arrhythmia",
                                   "fibrillation", "flutter", "coronary"]):
        return DISEASE_COLORS["cardiac"]
    if any(k in name_lc for k in ["alzheimer", "parkinson", "depression",
                                   "neuro", "stroke", "dementia"]):
        return DISEASE_COLORS["neuro"]
    if any(k in name_lc for k in ["arthritis", "rheumat", "lupus", "immun"]):
        return DISEASE_COLORS["immun"]
    if any(k in name_lc for k in ["kidney", "renal", "nephro"]):
        return DISEASE_COLORS["kidney"]
    if any(k in name_lc for k in ["liver", "hepat", "cirrhosis", "fibrosis"]):
        return DISEASE_COLORS["liver"]
    return DISEASE_COLORS["default"]


def unique_pmids(pmids) -> list[str]:
    """Return cleaned PMIDs in first-seen order."""
    cleaned = []
    seen = set()
    for pmid in pmids or []:
        pmid = str(pmid).strip()
        if not pmid or pmid in seen:
            continue
        seen.add(pmid)
        cleaned.append(pmid)
    return cleaned


def _reference_labels_by_pmid(pmids, refs) -> dict[str, str]:
    """Extract v1 reference numbers from formatted reference strings."""
    labels = {}
    for idx, pmid in enumerate(pmids or []):
        pmid = str(pmid).strip()
        if not pmid or idx >= len(refs or []):
            continue
        match = re.match(r"\[([^\]]+)\]", str(refs[idx]))
        if match and pmid not in labels:
            labels[pmid] = match.group(1)
    return labels


def build_inline_citations_html(source, refs: list | None = None,
                                max_items: int | None = None) -> str:
    """Return compact PubMed citation links for any PMID-backed section."""
    if isinstance(source, dict):
        pmids = source.get("pmids") or []
        refs = source.get("refs") or refs or []
    else:
        pmids = source or []
        refs = refs or []

    label_by_pmid = _reference_labels_by_pmid(pmids, refs)
    pmids = unique_pmids(pmids)
    if max_items is not None:
        pmids = pmids[:max_items]

    links = []
    for pmid in pmids:
        label = label_by_pmid.get(pmid) or f"PubMed:{pmid}"
        links.append(
            f'<a class="inline-cite" target="_blank" '
            f'href="https://pubmed.ncbi.nlm.nih.gov/{html_mod.escape(pmid)}">'
            f'[{html_mod.escape(label)}]</a>'
        )
    if not links:
        return ""
    return '<span class="inline-citations"> ' + " ".join(links) + "</span>"


def build_pathway_group_citations_html(pathways: list, *,
                                       max_pathways: int | None = None,
                                       max_items: int = 6) -> str:
    """Build a short citation span from a group of pathway records."""
    selected = pathways[:max_pathways] if max_pathways is not None else pathways
    pmids = []
    refs = []
    for pw in selected:
        pw_pmids = pw.get("pmids") or []
        pw_refs = pw.get("refs") or []
        for idx, pmid in enumerate(pw_pmids):
            pmids.append(pmid)
            refs.append(pw_refs[idx] if idx < len(pw_refs) else "")
    return build_inline_citations_html(pmids, refs=refs, max_items=max_items)


def build_protein_group_citations_html(protein_items, *,
                                       max_genes: int | None = None,
                                       max_items: int = 6) -> str:
    """Build a short citation span from ranked protein literature records."""
    selected = protein_items[:max_genes] if max_genes is not None else protein_items
    pmids = []
    refs = []
    for _, info in selected:
        lit_refs = info.get("lit_refs") or []
        if lit_refs:
            for ref in lit_refs:
                pmid = ref.get("pmid")
                if not pmid:
                    continue
                pmids.append(pmid)
                refs.append(f"[{ref.get('num')}]" if ref.get("num") else "")
        else:
            for pmid in (info.get("lit_pmids") or []):
                pmids.append(pmid)
                refs.append("")
    return build_inline_citations_html(pmids, refs=refs, max_items=max_items)


def build_candidate_target_citations_html(evidence: dict, proteins: dict,
                                          *, max_items: int = 6) -> str:
    """Build a citation span from the proteins in the candidate target table."""
    candidate_genes = [
        cand.get("gene")
        for cand in (evidence.get("candidate_targets") or [])
        if cand.get("gene") in proteins
    ]
    protein_items = [(gene, proteins[gene]) for gene in candidate_genes]
    return build_protein_group_citations_html(protein_items, max_items=max_items)


def build_pathway_sections_html(pathways: list, proteins: dict) -> str:
    blocks = []
    for i, pw in enumerate(pathways, 1):
        name_esc = html_mod.escape(pw["name"])
        term_id  = pw["termId"]
        # The Agent Summary is a one-line overview, so it only carries a small
        # set of representative citations rather than the full reference dump.
        summary_citation_html = build_inline_citations_html(pw, max_items=3)

        def _gene_links(genes):
            genes = list(genes)
            return "".join(
                f'<span class="entity-link" onclick="highlightNode(\'{g}\')">{g}</span>'
                + (", " if j < len(genes) - 1 else "")
                for j, g in enumerate(genes)
            )

        # Direct pathway members (enrichment overlap) are the only proteins the
        # card names, because they are the only protein-pathway relation S*
        # holds. Core family members (matching the pathway name) are listed
        # first so the displayed key proteins line up with the pathway title.
        members = pw.get("member_proteins") or pw.get("proteins", [])
        core_family = pw.get("core_family") or []
        ordered_members = core_family + [g for g in members if g not in core_family]

        summary = pw["summary"] or f"This pathway is involved in {name_esc} and is enriched in this disease context."
        summary_html = html_mod.escape(summary)
        member_links = _gene_links(ordered_members[:6])
        if member_links:
            label = ("Core family members" if core_family
                     else "Pathway members (enrichment overlap)")
            summary_html += f" {label}: {member_links}."
        if summary_citation_html:
            summary_html += summary_citation_html

        img_html = ""
        if pw["img_src"]:
            img_html = f'\n                            <img src="{pw["img_src"]}" alt="PPI Network" class="local-img">'

        # Prefer the citation-preserving narrative (inline citations kept next to
        # the claim they support). Fall back to the plain GPT summary only when
        # no narrative paragraphs were recovered from the v1 report.
        context_html = pw.get("context_html") or ""
        if not context_html:
            context_plain = pw["context"] or summary
            context_inner = html_mod.escape(context_plain)
            fallback_citation_html = build_inline_citations_html(pw)
            if fallback_citation_html:
                context_inner += fallback_citation_html
            context_html = f"<p>{context_inner}</p>"

        blocks.append(f"""
                    <h3>{i}. {name_esc} ({term_id})</h3>
                    <div class="summary-box">
                        <strong>Agent Summary:</strong> {summary_html}
                    </div>
                    <details>
                        <summary>Read Context ▽</summary>
                        <div class="details-content">
                            {context_html}{img_html}
                        </div>
                    </details>""")
    return "\n".join(blocks)


def build_pathway_refs_js(pathways: list) -> str:
    lines = []
    for pw in pathways:
        items = ",\n                ".join(f"`{r}`" for r in pw["refs"])
        if not items:
            items = "`No references extracted.`"
        lines.append(f"            {pw['id']}: [\n                {items}\n            ]")
    return ",\n".join(lines)


def summarize_functional_landscape(pathways: list) -> str:
    """Create a compact functional synthesis from enriched pathway names."""
    text = " ".join(
        f"{pw.get('name', '')} {pw.get('source', '')} {pw.get('summary', '')}"
        for pw in pathways
    ).lower()
    categories = [
        ("synaptic and neuronal communication",
         ["synap", "neuron", "axon", "neurotrans", "vesicle"]),
        ("immune and inflammatory regulation",
         ["immune", "inflam", "cytokine", "complement", "interleukin"]),
        ("receptor-mediated communication",
         ["receptor", "ligand", "signaling", "signal"]),
        ("lipid metabolism and lipoprotein receptor biology",
         ["lipid", "lipoprotein", "cholesterol", "apolipoprotein"]),
        ("secretory, vesicle trafficking, and intracellular transport processes",
         ["vesicle", "secret", "traffick", "transport", "endocyt"]),
        ("cytoskeletal, extracellular, and compartment-level organization",
         ["filament", "cytoskeleton", "extracellular", "cellular component", "axon"]),
        ("stress-responsive transcriptional and cellular regulation",
         ["stress", "transcription", "differentiation", "lineage", "regulation"]),
        ("gut-associated epithelial and host interaction pathways",
         ["gut", "epithelial", "host", "microbial", "infection"]),
    ]
    matched = [
        label for label, keywords in categories
        if any(keyword in text for keyword in keywords)
    ]
    if not matched:
        matched = [
            "receptor-mediated signaling",
            "immune and inflammatory regulation",
            "intracellular transport",
            "cellular compartment biology",
        ]
    return (
        "These results reveal a strongly interconnected molecular landscape "
        f"dominated by {', '.join(matched[:-1])}, and {matched[-1]}."
        if len(matched) > 1
        else f"These results reveal a focused molecular landscape dominated by {matched[0]}."
    )


def build_representative_pathway_summary(pathways: list, limit: int = 8) -> str:
    """Summarize the top displayed enriched pathways with counts and P values."""
    items = []
    for pw in pathways[:limit]:
        name = pw.get("name", "")
        if not name:
            continue
        source = pw.get("source") or pw.get("termId") or "pathway resource"
        count = pw.get("count")
        pval = pw.get("pval")
        detail = f"{source}"
        if count:
            detail += f", {count} associated proteins"
        if pval:
            detail += f", P = {pval}"
        items.append(f"{name} ({detail})")
    return "; ".join(items)


def build_literature_evidence_summary(pathways: list, proteins: dict | None) -> str:
    """Summarize PubMed-backed evidence used for protein/pathway interpretation."""
    pmids = set()
    for pw in pathways:
        pmids.update(pw.get("pmids") or [])

    top_genes = []
    if proteins:
        ranked = sorted(
            proteins.items(),
            key=lambda kv: (
                -(kv[1].get("lit_count") or 0),
                -(kv[1].get("pathway_hits") or 0),
                -abs((kv[1].get("hr_float") or 1.0) - 1.0),
            ),
        )
        for gene, info in ranked:
            lit_count = int(info.get("lit_count") or 0)
            pathway_hits = int(info.get("pathway_hits") or 0)
            if lit_count <= 0 and pathway_hits <= 0:
                continue
            paper_label = "paper" if lit_count == 1 else "papers"
            path_label = "pathway section" if pathway_hits == 1 else "pathway sections"
            top_genes.append(f"{gene} ({lit_count} {paper_label}, {pathway_hits} {path_label})")
            if len(top_genes) >= 5:
                break

    parts = []
    if pmids:
        parts.append(
            f"The literature-evidence layer integrates {len(pmids)} distinct PubMed "
            "references extracted from the displayed pathway sections, so the narrative "
            "does not rely only on the primary proteomic association study."
        )
    if top_genes:
        parts.append("Top literature-ranked proteins include " + ", ".join(top_genes) + ".")
    return " ".join(parts)


def summarize_ppi_network(edges: list[str] | None) -> str:
    """Summarize STRING PPI edges already included in the Cytoscape network."""
    if edges is None:
        return ""

    degree: dict[str, int] = defaultdict(int)
    ppi_edges = 0
    scores = []
    for edge in edges:
        if "edge_type: 'ppi'" not in edge and 'edge_type: "ppi"' not in edge:
            continue
        src = re.search(r"source:\s*'([^']+)'", edge)
        tgt = re.search(r"target:\s*'([^']+)'", edge)
        if not src or not tgt:
            continue
        a, b = src.group(1), tgt.group(1)
        degree[a] += 1
        degree[b] += 1
        ppi_edges += 1
        score = re.search(r"score:\s*([0-9.]+)", edge)
        if score:
            try:
                scores.append(float(score.group(1)))
            except ValueError:
                pass

    if ppi_edges == 0:
        return ""

    hubs = sorted(degree.items(), key=lambda item: (-item[1], item[0]))[:5]
    hub_text = ", ".join(
        f"{gene} (degree {count})" for gene, count in hubs
    )
    score_text = ""
    if scores:
        score_text = f" The mean STRING interaction score is {sum(scores) / len(scores):.2f}."
    edge_label = "edge" if ppi_edges == 1 else "edges"
    return (
        f"The retained STRING protein association layer adds {ppi_edges} high-confidence "
        f"network {edge_label} among {len(degree)} displayed proteins.{score_text} "
        f"Highest-degree proteins include {hub_text}, suggesting that these proteins "
        "are the most connected nodes in the retained network view. "
        "This network topology complements enrichment analysis by showing whether "
        "the associated proteins form coordinated interaction neighborhoods rather "
        "than isolated pathway annotations."
    )


def render_overview_paragraphs(text: str, citation_html: str = "") -> str:
    """Render model/fallback introduction text as escaped HTML paragraphs."""
    text = re.sub(r"(?i)^#+\s*introduction\s*", "", text.strip())
    text = text.replace("**", "")
    paragraphs = [
        p.strip() for p in re.split(r"\n\s*\n+", text)
        if p.strip()
    ]
    if not paragraphs:
        paragraphs = [text] if text else []
    rendered = []
    for idx, paragraph in enumerate(paragraphs):
        body = html_mod.escape(paragraph)
        if citation_html and idx == len(paragraphs) - 1:
            body += citation_html
        rendered.append(f"<p>{body}</p>")
    return "\n".join(rendered)


def build_overview_html(
    disease_name: str,
    n_proteins: int,
    n_pathways: int,
    pathways: list,
    intro_paragraphs: list[str] | None,
    proteins: dict | None = None,
    edges: list[str] | None = None,
) -> str:
    """Compose the introduction from the finalized evidence."""
    source_intro = "\n\n".join(p for p in (intro_paragraphs or []) if p)
    pathway_count = n_pathways or len(pathways)
    representative = ", ".join(pw["name"] for pw in pathways[:5])
    representative_detail = build_representative_pathway_summary(pathways)
    literature_summary = build_literature_evidence_summary(pathways, proteins)
    ppi_summary = summarize_ppi_network(edges)
    source_lc = source_intro.lower()
    database_candidates = [
        ("Gene Ontology Molecular Function", ["gene ontology molecular function", "go:mf"]),
        ("Gene Ontology Biological Process", ["gene ontology biological process", "go:bp"]),
        ("Gene Ontology Cellular Component", ["gene ontology cellular component", "go:cc"]),
        ("Reactome", ["reactome", "reac"]),
        ("KEGG", ["kyoto encyclopedia of genes and genomes", "kegg"]),
        ("WikiPathways", ["wikipathways", "wp"]),
    ]
    databases = [
        label for label, keys in database_candidates
        if any(key in source_lc for key in keys)
    ]
    if not databases:
        source_codes = " ".join(pw.get("source", "") for pw in pathways).lower()
        databases = [
            label for label, keys in database_candidates
            if any(key in source_codes for key in keys)
        ]
    database_names = ", ".join(databases)

    fallback_parts = []
    if source_intro:
        fallback_parts.append(source_intro)
    else:
        fallback_parts.append(
            f"{disease_name} is a complex disease analyzed through UK Biobank "
            f"proteomics, with {n_proteins} significant plasma proteins identified."
        )
    fallback_parts.append(
        "Studying these proteins can clarify disease mechanisms, biological "
        "heterogeneity, progression, and potential diagnostic or therapeutic targets."
    )
    fallback_parts.append(
        "Functional enrichment analysis was performed across "
        f"{database_names or 'GO, Reactome, KEGG, and related pathway resources'}, "
        f"identifying {pathway_count} significantly enriched terms; the genuine "
        f"pathways and biological processes are ranked in Table 1"
        f"{', including ' + representative if representative else ''}."
    )
    if representative_detail:
        fallback_parts.append(
            "Representative enriched pathways include " + representative_detail + "."
        )
    fallback_parts.append(summarize_functional_landscape(pathways))
    if literature_summary:
        fallback_parts.append(literature_summary)
    if ppi_summary:
        fallback_parts.append(ppi_summary)
    fallback_parts.append(
        "Together, these enrichments provide a systems-level view of how circulating "
        "protein associations may converge on coherent molecular programs rather "
        "than isolated biomarkers."
    )
    fallback_parts.append(
        "The following sections examine the literature-ranked disease-associated "
        "proteins, enriched pathways, druggability annotations, and molecular "
        "interaction patterns in greater detail."
    )
    fallback_text = "\n\n".join(p for p in fallback_parts if p)

    overview = fallback_text
    overview = re.sub(r"\s*\[\s*Items to verify\s*:[^\]]*\]", "", overview,
                      flags=re.IGNORECASE)
    trailing = re.search(r"\bItems to verify\s*:\s*", overview, re.IGNORECASE)
    if trailing:
        candidate = overview[:trailing.start()].strip()
        overview = candidate if len(candidate.split()) >= 220 else fallback_text
    overview_lc = overview.lower()
    if literature_summary and not any(k in overview_lc for k in ("pubmed", "literature", "references")):
        overview = overview.rstrip() + "\n\n" + literature_summary
        overview_lc = overview.lower()
    if ppi_summary and not any(k in overview_lc for k in ("ppi", "string", "protein-protein")):
        overview = overview.rstrip() + "\n\n" + ppi_summary
    intro_citations = build_pathway_group_citations_html(
        pathways, max_pathways=5, max_items=6)
    return render_overview_paragraphs(overview, citation_html=intro_citations)


def build_supporting_evidence_html(supporting: list[dict]) -> str:
    """Render supporting (non-pathway) evidence grouped by type (Table 2).

    Each evidence group (phenotype, tissue/cell expression, disease maps,
    regulatory motifs, Gene Ontology molecular function / cellular component,
    protein complexes) is rendered as its own small table, ordered by
    :data:`GROUP_ORDER`.
    """
    if not supporting:
        return ""

    by_group: dict[str, list[dict]] = defaultdict(list)
    for r in supporting:
        by_group[r.get("group_label") or "Other Evidence"].append(r)

    order = {GROUP_LABELS.get(g, g): i for i, g in enumerate(GROUP_ORDER)}
    ordered_labels = sorted(by_group.keys(), key=lambda gl: order.get(gl, 99))

    blocks = []
    for glabel in ordered_labels:
        rows_html = []
        for r in by_group[glabel]:
            rows_html.append(
                "<tr>"
                f"<td>{html_mod.escape(str(r.get('termId', '')))}</td>"
                f"<td>{html_mod.escape(str(r.get('name', '')))}</td>"
                f"<td>{html_mod.escape(str(r.get('evidence_label', '')))}</td>"
                f"<td style='text-align:center'>{html_mod.escape(str(r.get('count', '')))}</td>"
                f"<td style='text-align:center'>{html_mod.escape(str(r.get('score', '')))}</td>"
                f"<td style='text-align:center'>{html_mod.escape(str(r.get('pval', '')))}</td>"
                "</tr>"
            )
        table = (
            "<table style='width:100%; border-collapse:collapse; margin:6px 0 16px; font-size:13px;'>"
            "<thead><tr style='background:#f3e9f7; text-align:left;'>"
            "<th style='padding:6px 8px;'>Term ID</th>"
            "<th style='padding:6px 8px;'>Name</th>"
            "<th style='padding:6px 8px;'>Evidence Type</th>"
            "<th style='padding:6px 8px;'>Proteins</th>"
            "<th style='padding:6px 8px;'>Score</th>"
            "<th style='padding:6px 8px;'>p-value</th>"
            "</tr></thead><tbody>"
            + "".join(rows_html)
            + "</tbody></table>"
        )
        blocks.append(
            f"<h4 style='margin:14px 0 2px; color:#6a1b9a;'>{html_mod.escape(glabel)}</h4>" + table
        )
    return "\n".join(blocks)


def generate_v3_html(
    disease_name: str,
    n_proteins: int,
    n_pathways: int,
    intro_paragraphs: list[str] | None,
    pathways: list,
    proteins: dict,
    pathway_nodes: list,
    protein_nodes: list,
    drug_nodes: list,
    edges: list,
    colors: dict,
    supporting: list | None = None,
) -> str:
    pathway_html   = build_pathway_sections_html(pathways, proteins)
    refs_js        = build_pathway_refs_js(pathways)

    # Supporting (non-pathway) evidence — rendered as Table 2 below the overview.
    supporting_evidence_html = build_supporting_evidence_html(supporting or [])
    supporting_section_html = ""
    if supporting_evidence_html:
        supporting_section_html = (
            '<h2>Supporting Molecular Evidence (Table 2)</h2>\n'
            '                    <div class="summary-box" style="border-left-color:#9c27b0; background:#f8f0fb;">\n'
            '                        <p style="margin:0 0 10px;">The terms below are <strong>not</strong> '
            'biological pathways and are reported separately as supporting evidence, grouped by type '
            '(phenotype associations, tissue / cell expression, disease maps, regulatory motifs, and '
            'Gene Ontology molecular function / cellular component). They are intentionally excluded from '
            'the ranked pathway network above.</p>\n'
            + supporting_evidence_html +
            '\n                    </div>'
        )

    n_displayed    = len(proteins)
    spacing        = "1.0" if n_displayed > 15 else "1.2"

    # ── Per-gene literature references (shown in protein detail panel) ──
    gene_lit_js: dict[str, list[dict]] = {}
    for gene, info in proteins.items():
        gene_lit_js[gene] = info.get("lit_refs", [])
    gene_lit_json = json.dumps(gene_lit_js, ensure_ascii=False)

    # ── Literature-evidence ranking (full list, rendered client-side) ──
    # The full ordered list is exposed to JS so the user can drag a slider
    # to expand the display from the default top-N up to ALL CSV proteins.
    # Same key as the node ranking, symbol included, so the side panel and the
    # canvas agree on who is rank 13 -- and so both are reproducible.
    lit_ranked = sorted(
        proteins.items(),
        key=lambda kv: (-(kv[1].get("lit_count") or 0),
                        -(kv[1].get("pathway_hits") or 0),
                        -abs((kv[1].get("hr_float") or 1.0) - 1.0),
                        kv[0])
    )
    lit_rank_data = []
    for rank, (gene, info) in enumerate(lit_ranked, start=1):
        lit_rank_data.append({
            "rank":         rank,
            "gene":         gene,
            "lit_count":    int(info.get("lit_count") or 0),
            "pathway_hits": int(info.get("pathway_hits") or 0),
            "hr_val":       info["hr_val"],
        })
    # Default display count: keep the original behavior (top 5 plus any
    # additional genes that still have >=1 paper of literature evidence).
    lit_default_n = 0
    for item in lit_rank_data:
        if item["lit_count"] <= 0 and item["rank"] > 5:
            break
        lit_default_n = item["rank"]
    if lit_default_n == 0:
        lit_default_n = min(5, len(lit_rank_data))
    lit_total_n   = len(lit_rank_data)
    lit_rank_json = json.dumps(lit_rank_data, ensure_ascii=False)
    literature_rank_citations = build_protein_group_citations_html(
        lit_ranked, max_genes=lit_default_n, max_items=6)
    pathway_overview_citations = build_pathway_group_citations_html(
        pathways, max_pathways=5, max_items=6)

    if lit_total_n == 0:
        lit_top_html = ('<em style="color:#999">'
                        'No publication is linked in the displayed state records.</em>')
    else:
        slider_disabled = "" if lit_total_n > 1 else "disabled"
        lit_top_html = (
            '<div class="lit-rank-controls">'
            '<label class="lit-rank-label">Show top '
            f'<strong id="lit-rank-num">{lit_default_n}</strong> '
            f'of <span id="lit-rank-total">{lit_total_n}</span> proteins'
            '</label>'
            f'<input type="range" id="lit-rank-slider" class="lit-rank-slider" '
            f'min="1" max="{lit_total_n}" value="{lit_default_n}" '
            f'step="1" {slider_disabled}>'
            '<span class="lit-rank-quick">'
            f'<button class="toolbar-btn" type="button" '
            f'onclick="setLitRank({lit_default_n})">Default</button>'
            f'<button class="toolbar-btn" type="button" '
            f'onclick="setLitRank({lit_total_n})">All</button>'
            '</span></div>'
            '<ol class="lit-rank-list" id="lit-rank-list"></ol>'
        )

    # JS elements array
    all_elements = (
        ["            // Pathways"] + pathway_nodes +
        ["            // Proteins"] + protein_nodes +
        ["            // Drugs"]    + drug_nodes +
        ["            // Edges"]    + edges
    )
    elements_js = ",\n            ".join(
        e for e in all_elements if not e.startswith("//")
    )

    overview_html = build_overview_html(
        disease_name, n_proteins, n_pathways, pathways, intro_paragraphs,
        proteins=proteins, edges=edges)
    drug_target_evidence = build_drug_target_evidence(
        disease_name=disease_name,
        pathways=pathways,
        proteins=proteins,
        drug_nodes=drug_nodes,
        edges=edges,
        top_n=6,
    )
    drug_target_citations = build_candidate_target_citations_html(
        drug_target_evidence, proteins, max_items=6)
    drug_target_html = render_drug_target_summary_html(drug_target_evidence)
    if drug_target_citations:
        drug_target_html += (
            '<p class="clinical-muted">PubMed support for the candidate target '
            f'evidence summarized here: {drug_target_citations}</p>'
        )
    clinical_panel_html = render_drug_target_summary_html(
        drug_target_evidence,
        include_title=True,
    )
    if drug_target_citations:
        clinical_panel_html += (
            '<p class="clinical-muted">PubMed support for the candidate target '
            f'evidence summarized here: {drug_target_citations}</p>'
        )

    first_gene_link = next(iter(proteins), "")
    first_gene_html = (f'(<span class="entity-link" onclick="highlightNode(\'{first_gene_link}\')">'
                       f'{first_gene_link}</span>)') if first_gene_link else ""

    # Disease name short
    disease_short = disease_name.split(",")[0].strip()

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>BioInsight Multi-Agent System - {html_mod.escape(disease_short)}</title>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/cytoscape/3.26.0/cytoscape.min.js"></script>
    <script src="https://unpkg.com/webcola@3.4.0/WebCola/cola.min.js"></script>
    <script src="https://unpkg.com/cytoscape-cola@2.5.1/cytoscape-cola.js"></script>
    <style>
        :root {{
            --primary-bg: #f8f9fa;
            --panel-bg: #ffffff;
            --header-bg: #1a2530;
            --text-main: #2c3e50;
            --text-muted: #6c757d;
            --border-color: #dee2e6;
            --color-pathway: {colors['pathway']};
            --color-protein: {colors['protein']};
            --color-drug: {colors['drug']};
        }}
        body {{
            margin: 0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
                         "Helvetica Neue", Arial, sans-serif;
            background-color: var(--primary-bg);
            color: var(--text-main);
            height: 100vh;
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }}
        header {{
            background-color: var(--header-bg);
            color: white;
            padding: 0 20px;
            height: 50px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            z-index: 10;
        }}
        .logo {{ font-weight: 600; font-size: 16px; letter-spacing: 0.5px; }}
        .demo-selector {{ background: #2c3e50; color: white; border: 1px solid #4a5c6e;
                          padding: 4px 12px; border-radius: 4px; }}
        main {{ display: flex; flex: 1; height: calc(100vh - 50px); }}
        .left-pane {{ flex: 4; display: flex; flex-direction: column;
                     border-right: 1px solid var(--border-color); background: var(--panel-bg); }}
        .stats-bar {{ padding: 12px 20px; border-bottom: 1px solid var(--border-color);
                     background: #fdfdfd; font-size: 14px; display: flex; gap: 20px; }}
        .stats-item {{ font-weight: 500; }}
        .stats-item span {{ color: var(--color-protein); font-weight: bold; }}
        .stats-item.pathway span {{ color: var(--color-pathway); }}
        #cy-container {{ flex: 1; position: relative; display: flex; flex-direction: column; overflow: hidden; }}
        #cy {{ flex: 1; min-height: 0; width: 100%; }}
        .graph-toolbar {{ display: flex; flex-direction: column; gap: 0;
                         background: rgba(255,255,255,0.97); border-bottom: 1px solid var(--border-color);
                         z-index: 5; flex-shrink: 0; }}
        .toolbar-row {{ display: flex; align-items: center; gap: 8px; padding: 7px 14px; flex-wrap: wrap; }}
        .toolbar-row-legend {{ display: flex; align-items: center; gap: 14px; padding: 5px 14px 8px;
                              flex-wrap: wrap; border-top: 1px solid #f0f0f0; background: #fafbfc; }}
        .cy-hint {{ padding: 5px 14px; font-size: 11px; color: #999; text-align: center;
                   background: #fafbfc; border-top: 1px solid var(--border-color);
                   letter-spacing: 0.2px; flex-shrink: 0; }}
        .toolbar-btn {{ padding: 4px 10px; border: 1px solid #bbb; border-radius: 4px;
                       background: white; cursor: pointer; font-size: 12px; color: #444;
                       transition: all 0.15s; user-select: none; }}
        .toolbar-btn:hover {{ background: #f0f4ff; border-color: var(--color-pathway); color: var(--color-pathway); }}
        .toolbar-sep {{ width: 1px; height: 18px; background: #ddd; margin: 0 4px; flex-shrink: 0; }}
        .legend-item {{ display: flex; align-items: center; gap: 5px; font-size: 12px; color: #555; white-space: nowrap; }}
        .legend-dot {{ width: 11px; height: 11px; border-radius: 50%; display: inline-block; flex-shrink: 0; }}
        .legend-hex {{ width: 13px; height: 13px; display: inline-block; flex-shrink: 0;
                      clip-path: polygon(50% 0%,100% 25%,100% 75%,50% 100%,0% 75%,0% 25%); }}
        .legend-rect {{ width: 16px; height: 9px; border-radius: 2px; display: inline-block; flex-shrink: 0; }}
        .legend-line {{ width: 18px; height: 2px; display: inline-block; flex-shrink: 0; }}
        .legend-line-solid {{ background: #5a6a7a; }}
        .legend-line-dashed {{ background: transparent;
                              background-image: linear-gradient(to right, #90a4ae 50%, transparent 50%);
                              background-size: 6px 2px; background-repeat: repeat-x; }}
        .toggle-btn {{ background: #eef2f6; }}
        .toggle-btn.active {{ background: #1a2530; color: white; border-color: #1a2530; }}
        .toggle-btn:not(.active) {{ opacity: 0.6; }}
        #cy-tooltip {{ position: absolute; background: rgba(25,35,45,0.92); color: #f0f0f0;
                      padding: 8px 12px; border-radius: 6px; font-size: 12px; pointer-events: none;
                      max-width: 220px; z-index: 999; display: none; line-height: 1.5;
                      box-shadow: 0 3px 10px rgba(0,0,0,0.35); }}
        .right-pane {{ flex: 6; display: flex; flex-direction: column; background: var(--panel-bg); }}
        .tabs {{ display: flex; border-bottom: 1px solid var(--border-color); background: #f4f6f8; }}
        .tab-btn {{ flex: 1; padding: 12px; border: none; background: transparent;
                   font-size: 14px; font-weight: 600; color: var(--text-muted); cursor: pointer; outline: none; }}
        .tab-btn.active {{ color: var(--color-pathway); border-bottom: 2px solid var(--color-pathway);
                          background: white; }}
        .content-area {{ flex: 1; overflow-y: auto; padding: 24px; line-height: 1.6; }}
        .panel {{ display: none; }}
        .panel.active {{ display: block; }}
        h2 {{ font-size: 18px; margin-top: 0; color: #1a2530; border-bottom: 1px solid #eee; padding-bottom: 8px; }}
        h3 {{ font-size: 15px; color: var(--color-pathway); margin-top: 24px; }}
        .summary-box {{ background: #f8fcfc; border-left: 3px solid var(--color-pathway);
                       padding: 12px; border-radius: 0 4px 4px 0; margin-bottom: 16px; font-size: 13.5px; }}
        .clinical-summary {{ font-size: 13.5px; color: #3f4b56; line-height: 1.55; }}
        .clinical-summary h3 {{ margin-top: 18px; color: #1a2530; }}
        .candidate-table {{ width: 100%; border-collapse: collapse; margin: 10px 0 16px; font-size: 12px; }}
        .candidate-table th, .candidate-table td {{ border: 1px solid #e5e7eb; padding: 8px; vertical-align: top; text-align: left; }}
        .candidate-table th {{ background: #f5f7fa; color: #374151; font-weight: 700; }}
        .candidate-table td:first-child {{ width: 18%; }}
        .candidate-table td:nth-child(4) {{ width: 18%; font-weight: 600; color: #374151; }}
        .clinical-muted {{ color: #6b7280; font-size: 12px; }}
        .axis-list {{ margin: 8px 0 16px; padding-left: 20px; }}
        .axis-list li {{ margin-bottom: 10px; }}
        .clinical-caution {{ background: #fff8e1; border-left: 3px solid #f59e0b;
                            padding: 10px 12px; border-radius: 0 4px 4px 0; color: #7c4a03; }}
        details {{ margin-bottom: 20px; background: white; border: 1px solid #eee; border-radius: 4px; }}
        summary {{ padding: 10px; font-weight: 600; cursor: pointer; background: #fafafa;
                  font-size: 13px; color: var(--text-muted); }}
        .details-content {{ padding: 15px; font-size: 13px; color: #444; }}
        .local-img {{ max-width: 100%; height: auto; border: 1px solid #eee; margin: 10px 0; }}
        .entity-link {{ color: var(--color-protein); font-weight: 500; cursor: pointer;
                       text-decoration: underline; text-decoration-color: rgba(200,60,40,0.3); }}
        .tier-badge {{ display: inline-block; padding: 4px 8px; border-radius: 12px;
                      font-size: 12px; font-weight: bold; margin-left: 10px; }}
        .badge-protein {{ background: #e8f5e9; color: #2e7d32; }}
        .badge-pathway {{ background: #e3f2fd; color: var(--color-pathway); }}
        .detail-section {{ margin-top: 15px; font-size: 14px; }}
        .detail-section label {{ font-weight: 600; color: #555; display: block;
                                margin-bottom: 5px; border-bottom: 1px solid #eee; padding-bottom: 4px; }}
        .repurposing-note {{ background: #fff3e0; padding: 12px; border-radius: 4px;
                            border-left: 3px solid var(--color-protein); color: #9a3412; font-size: 13px; }}
        .stats-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px;
                      background: #f8f9fa; padding: 10px; border-radius: 4px; margin-top: 5px; }}
        .stat-box {{ font-size: 12px; color: #666; }}
        .stat-box strong {{ display: block; color: #333; font-size: 14px; margin-top: 2px; }}
        .academic-text {{ font-size: 13.5px; color: #444; line-height: 1.6; text-align: justify; }}
        .ref-list {{ font-size: 12px; color: #666; padding-left: 20px; }}
        .inline-citations {{ white-space: normal; margin-left: 4px; }}
        .inline-cite {{ display: inline-block; margin-left: 3px; color: #1565c0;
                       font-size: 11px; text-decoration: none; font-weight: 600; }}
        .inline-cite:hover {{ text-decoration: underline; }}
        .protein-chip-list {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }}
        .protein-chip {{ display: inline-block; padding: 3px 9px; border-radius: 12px;
                        font-size: 12px; font-weight: 600; cursor: pointer;
                        background: #f3f4f6; color: #374151; border: 1px solid #9ca3af; }}
        .drug-chip {{ display: inline-block; padding: 3px 9px; border-radius: 4px;
                     font-size: 12px; font-weight: 600; cursor: pointer; margin: 2px;
                     background: #fff3e0; color: #bf360c; border: 1px solid #ff7043; }}
        .drug-chip.approved-drug::after {{ content: '✓'; margin-left: 4px; color: #2e7d32; }}
        .lit-rank-list {{ padding-left: 42px; margin: 4px 0; line-height: 1.9;
                         max-height: 320px; overflow-y: auto; overflow-x: hidden;
                         counter-reset: lit-rank; list-style: none; }}
        .lit-rank-list li {{ margin-bottom: 2px; position: relative;
                            counter-increment: lit-rank; }}
        .lit-rank-list li::before {{ content: counter(lit-rank) "."; position: absolute;
                                    left: -36px; width: 30px; text-align: right;
                                    color: #999; font-size: 11px; font-weight: 600;
                                    font-variant-numeric: tabular-nums;
                                    line-height: 1.9; }}
        .lit-rank-controls {{ display: flex; align-items: center; gap: 12px;
                             flex-wrap: wrap; padding: 4px 0 10px;
                             border-bottom: 1px dashed #ffe082; margin-bottom: 8px; }}
        .lit-rank-label {{ font-size: 13px; color: #555; white-space: nowrap; }}
        .lit-rank-label strong {{ color: #bf360c; font-size: 14px; padding: 0 3px; }}
        .lit-rank-slider {{ flex: 1; min-width: 140px; max-width: 260px;
                           accent-color: #fb8c00; cursor: pointer; }}
        .lit-rank-slider:disabled {{ opacity: 0.4; cursor: not-allowed; }}
        .lit-rank-quick {{ display: inline-flex; gap: 6px; }}
        .lit-link {{ color: #1565c0; text-decoration: none; }}
        .lit-link:hover {{ text-decoration: underline; }}
    </style>
</head>
<body>

    <header>
        <div class="logo">BioInsight Multi-Agent System</div>
        <select class="demo-selector">
            <option>{html_mod.escape(disease_short)}</option>
        </select>
    </header>

    <main>
        <div class="left-pane">
            <div class="stats-bar">
                <div class="stats-item">Disease: <strong>{html_mod.escape(disease_short)}</strong></div>
                <div class="stats-item pathway">Pathways: <span>{n_pathways}</span> Enriched (Top {len(pathways)} Displayed)</div>
                <div class="stats-item">Proteins: <span>{n_proteins}</span> Significant ({n_displayed} Displayed)</div>
            </div>
            <div id="cy-container">
                <div class="graph-toolbar">
                    <div class="toolbar-row">
                        <button class="toolbar-btn" title="Zoom In" onclick="cy.animate({{zoom:cy.zoom()*1.35,center:{{eles:cy.elements()}}}},{{duration:200}})">＋</button>
                        <button class="toolbar-btn" title="Zoom Out" onclick="cy.animate({{zoom:cy.zoom()/1.35,center:{{eles:cy.elements()}}}},{{duration:200}})">－</button>
                        <button class="toolbar-btn" title="Fit all nodes" onclick="cy.animate({{fit:{{eles:cy.elements(),padding:20}}}},{{duration:300}})">⊡ Fit</button>
                        <button class="toolbar-btn" title="Re-run physics layout" onclick="resetLayout()">⟳ Reset</button>
                        <span class="toolbar-sep"></span>
                        <button class="toolbar-btn toggle-btn active" id="tg-ppi"      onclick="toggleEdgeType('ppi', this)">PPI</button>
                        <button class="toolbar-btn toggle-btn active" id="tg-pathway"  onclick="toggleEdgeType('pathway', this)">Pathway</button>
                        <button class="toolbar-btn toggle-btn active" id="tg-pharmaco" onclick="toggleEdgeType('pharmaco', this)">Pharmaco</button>
                        <button class="toolbar-btn toggle-btn" id="tg-edge-labels" onclick="toggleEdgeLabels(this)">Labels</button>
                    </div>
                    <div class="toolbar-row-legend">
                        <div class="legend-item">
                            <span class="legend-hex" style="background:var(--color-pathway)"></span>Pathway
                        </div>
                        <div class="legend-item">
                            <span class="legend-dot" style="background:var(--color-protein)"></span>Protein / Gene
                        </div>
                        <div class="legend-item">
                            <span class="legend-rect" style="border:2px solid var(--color-drug);background:#fff"></span>Drug · Category
                        </div>
                        <div class="legend-item">
                            <span class="legend-rect" style="border:1.5px solid #ff7043;background:#fff3e0"></span>Drug · Pharmaco
                        </div>
                        <div class="legend-item">
                            <span class="legend-line legend-line-solid" style="background:var(--color-pathway)"></span>belongs to
                        </div>
                        <div class="legend-item">
                            <span class="legend-line legend-line-dashed"></span>STRING PPI
                        </div>
                        <div class="legend-item">
                            <span class="legend-line legend-line-solid" style="background:#ff7043"></span>drug–target
                        </div>
                    </div>
                </div>
                <div id="cy"></div>
                <div id="cy-tooltip"></div>
            </div>
            <div class="cy-hint">Drag nodes &nbsp;·&nbsp; Scroll to zoom &nbsp;·&nbsp; Click to inspect</div>
        </div>

        <div class="right-pane">
            <div class="tabs">
                <button class="tab-btn active" onclick="switchTab('report')">Narrative Report</button>
                <button class="tab-btn" id="btn-clinical" onclick="switchTab('clinical')">Clinical Implications</button>
                <button class="tab-btn" id="btn-detail" onclick="switchTab('detail')">Node Detail</button>
            </div>

            <div class="content-area">
                <div id="panel-report" class="panel active">
                    <h2>Introduction</h2>
                    <div class="summary-box">
                        {overview_html}
                    </div>

                    <h2>Literature-Ranked Disease-Associated Proteins</h2>
                    <div class="summary-box" style="border-left-color:#fb8c00; background:#fff8e1;">
                        Proteins are ranked by the number of distinct PubMed
                        references linked to their displayed pathways in the finalized state.
                        This counts pathway-linked literature for each member protein.{literature_rank_citations} Click any protein to inspect
                        its supporting papers and drug interactions.
                        {lit_top_html}
                    </div>

                    <h2>Overview of the Enriched Pathways</h2>
                    <div class="summary-box" style="border-left-color: #607d8b; background: #eceff1;">
                        <strong>System Synthesis:</strong>
                        The enriched biological pathways highlight the core molecular mechanisms
                        of {html_mod.escape(disease_short)}.{pathway_overview_citations}
                        Top proteins by significance include {first_gene_html}.
                        Click any node in the network to explore details.
                    </div>
                    {supporting_section_html}
                    <h2>Drug Target / Clinical Implication Summary</h2>
                    <div class="summary-box" style="border-left-color:#f59e0b; background:#fffdf2;">
                        {drug_target_html}
                    </div>
                    <h2>Key Enriched Pathways (Top {len(pathways)})</h2>
                    <p style="color:#555; font-size:13px; margin:0 0 10px;">
                        <strong>Protein roles:</strong>
                        <em>Pathway members (enrichment overlap)</em> are input proteins
                        annotated to the pathway and are the direct evidence for its enrichment.
                        They are the only protein-pathway relation the network draws.
                    </p>
{pathway_html}
                </div>

                <div id="panel-clinical" class="panel">
                    {clinical_panel_html}
                </div>

                <div id="panel-detail" class="panel">
                    <div id="empty-detail" style="color: #888; text-align: center; margin-top: 50px;">
                        <em>👈 Click on a Protein or Pathway node in the network to view full details.</em>
                    </div>
                    <div id="dynamic-detail" style="display:none;"></div>
                </div>
            </div>
        </div>
    </main>

    <script>
        function switchTab(tabName) {{
            document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
            document.querySelectorAll('.panel').forEach(panel => panel.classList.remove('active'));
            if(tabName === 'report') {{
                document.querySelector('.tab-btn:nth-child(1)').classList.add('active');
                document.getElementById('panel-report').classList.add('active');
            }} else if(tabName === 'clinical') {{
                document.getElementById('btn-clinical').classList.add('active');
                document.getElementById('panel-clinical').classList.add('active');
            }} else {{
                document.getElementById('btn-detail').classList.add('active');
                document.getElementById('panel-detail').classList.add('active');
            }}
        }}

        const pathwayRefs = {{
{refs_js}
        }};

        // Pathway → proteins map (for detail panel)
        const pathwayProteins = {{
{chr(10).join(f"            '{pw['id']}': {json.dumps(pw['proteins'])}," for pw in pathways)}
        }};

        // Per-gene literature references (PubMed evidence behind each protein)
        const geneLitRefs = {gene_lit_json};

        // Full literature-ranked protein list (for the interactive slider)
        const litRankData    = {lit_rank_json};
        const litRankDefault = {lit_default_n};

        function _clampLitRank(n) {{
            const total = litRankData.length;
            if(total === 0) return 0;
            return Math.max(1, Math.min(parseInt(n, 10) || 1, total));
        }}

        function renderLitRank(n) {{
            n = _clampLitRank(n);
            if(n === 0) return;
            const numEl = document.getElementById('lit-rank-num');
            if(numEl) numEl.textContent = n;
            const list = document.getElementById('lit-rank-list');
            if(!list) return;
            const escHtml = s => String(s)
                .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
            list.innerHTML = litRankData.slice(0, n).map(item => {{
                const paper = item.lit_count === 1 ? 'paper' : 'papers';
                const path  = item.pathway_hits === 1 ? 'pathway' : 'pathways';
                const safeGene = escHtml(item.gene);
                return `<li><span class="protein-chip" `
                     + `onclick="highlightNode('${{item.gene}}')">${{safeGene}}</span>`
                     + ` <span style="color:#888;font-size:12px">`
                     + `· ${{item.lit_count}} ${{paper}}`
                     + ` · ${{item.pathway_hits}} ${{path}}`
                     + ` · HR=${{escHtml(item.hr_val)}}</span></li>`;
            }}).join('');
        }}

        // Filter the cytoscape canvas so it only shows the top-N proteins
        // (by literature rank) plus their connected pathways/drugs/edges.
        // Protein nodes outside the top-N are hidden, along with any drug
        // nodes that lose all of their visible protein neighbors.
        function applyCanvasFilter(n) {{
            if(typeof cy === 'undefined' || !cy) return;
            n = _clampLitRank(n);
            if(n === 0) return;
            cy.batch(function() {{
                cy.nodes('[type="protein"]').forEach(function(node) {{
                    const rank = node.data('litRank');
                    const visible = (typeof rank === 'number'
                                     && rank >= 1 && rank <= n);
                    node.style('display', visible ? 'element' : 'none');
                }});
                cy.nodes('[type="drug"]').forEach(function(d) {{
                    let keep = false;
                    d.connectedEdges().forEach(function(e) {{
                        const other = e.source().id() === d.id()
                                      ? e.target() : e.source();
                        if(other.data('type') === 'protein'
                           && other.style('display') !== 'none') {{
                            keep = true;
                        }}
                    }});
                    d.style('display', keep ? 'element' : 'none');
                }});
            }});
        }}

        function syncLitRank(n) {{
            renderLitRank(n);
            applyCanvasFilter(n);
        }}

        function setLitRank(n) {{
            const slider = document.getElementById('lit-rank-slider');
            if(slider) slider.value = n;
            syncLitRank(n);
        }}

        // Render the list immediately (cy may not exist yet — canvas filter
        // is applied in a separate IIFE after cytoscape is initialized).
        renderLitRank(litRankDefault);

        const elements = [
            {elements_js}
        ];

        // Register cola layout (auto-registered by the CDN script; fallback handled in runLayout)
        function getColaOpts(randomize) {{
            return {{
                name: 'cola',
                animate: true,
                refresh: 2,
                maxSimulationTime: 4000,
                nodeSpacing: 30,
                edgeLength: 100,
                avoidOverlap: true,
                infinite: false,
                handleDisconnected: true,
                convergenceThreshold: 0.005,
                randomize: !!randomize,
                padding: 20,
                fit: true
            }};
        }}
        function getCoseOpts() {{
            return {{
                name: 'cose',
                animate: true,
                animationDuration: 1000,
                nodeRepulsion: 6000,
                idealEdgeLength: 90,
                spacingFactor: {spacing},
                padding: 20,
                randomize: true,
                fit: true
            }};
        }}
        function resetLayout() {{
            var opts;
            try {{
                cy.makeLayout({{ name: 'cola' }});
                opts = getColaOpts(true);
            }} catch(e) {{
                opts = getCoseOpts();
            }}
            cy.layout(opts).run();
        }}

        const cy = cytoscape({{
            container: document.getElementById('cy'),
            elements: elements,
            userZoomingEnabled: true,
            userPanningEnabled: true,
            boxSelectionEnabled: false,
            autoungrabify: false,
            style: [
                {{
                    selector: 'node[type="pathway"]',
                    style: {{
                        'background-color': '{colors['pathway']}',
                        'label': 'data(name)',
                        'shape': 'hexagon',
                        'width': 38, 'height': 38,
                        'color': '#333',
                        'text-valign': 'bottom',
                        'text-margin-y': 4,
                        'font-size': 9
                    }}
                }},
                {{
                    selector: 'node[type="protein"]',
                    style: {{
                        'background-color': '{colors['protein']}',
                        'label': 'data(name)',
                        'shape': 'ellipse',
                        'width': 28, 'height': 28,
                        'color': '#000',
                        'text-valign': 'bottom',
                        'text-margin-y': 4,
                        'font-weight': 'bold',
                        'font-size': 10
                    }}
                }},
                {{
                    selector: 'node[type="drug"]',
                    style: {{
                        'background-color': '#fff',
                        'border-width': 2,
                        'border-color': '{colors['drug']}',
                        'label': 'data(name)',
                        'shape': 'round-rectangle',
                        'width': 68, 'height': 22,
                        'color': '{colors['drug']}',
                        'text-valign': 'center',
                        'font-size': 9
                    }}
                }},
                {{
                    selector: 'node[type="drug"][subtype="pharmaco"]',
                    style: {{
                        'background-color': '#fff3e0',
                        'border-width': 1.5,
                        'border-color': '#ff7043',
                        'border-style': 'solid',
                        'shape': 'round-rectangle',
                        'width': 78, 'height': 20,
                        'color': '#bf360c',
                        'font-size': 9,
                        'font-style': 'italic'
                    }}
                }},
                {{
                    selector: 'edge',
                    style: {{
                        'width': 1.4,
                        'line-color': '#cbd2da',
                        'target-arrow-color': '#cbd2da',
                        'target-arrow-shape': 'triangle',
                        'arrow-scale': 0.8,
                        'curve-style': 'bezier',
                        'opacity': 0.75,
                        'label': 'data(relation)',
                        'font-size': 7,
                        'color': '#5a6a7a',
                        'text-rotation': 'autorotate',
                        'text-background-color': '#ffffff',
                        'text-background-opacity': 0.85,
                        'text-background-padding': 1,
                        'text-margin-y': -2
                    }}
                }},
                {{
                    selector: 'edge[edge_type="pathway"]',
                    style: {{
                        'line-color': '{colors['pathway']}',
                        'target-arrow-color': '{colors['pathway']}',
                        'opacity': 0.55
                    }}
                }},
                {{
                    selector: 'edge[edge_type="ppi"]',
                    style: {{
                        'line-color': '#90a4ae',
                        'line-style': 'dashed',
                        'target-arrow-shape': 'none',
                        'opacity': 0.55,
                        'width': 1.2
                    }}
                }},
                {{
                    selector: 'edge[edge_type="pharmaco"]',
                    style: {{
                        'line-color': '#ff7043',
                        'target-arrow-color': '#ff7043',
                        'width': 2,
                        'opacity': 0.85
                    }}
                }},
                {{
                    selector: 'node.highlighted',
                    style: {{ 'border-width': 3, 'border-color': '#ffc107',
                             'width': 44, 'height': 44 }}
                }},
                {{
                    selector: 'edge.highlighted',
                    style: {{ 'line-color': '{colors['protein']}',
                             'target-arrow-color': '{colors['protein']}',
                             'width': 3, 'opacity': 1, 'z-index': 99 }}
                }},
                {{
                    selector: 'node.dimmed, edge.dimmed',
                    style: {{ 'opacity': 0.08 }}
                }}
            ],
            layout: {{ name: 'preset' }}   // placeholder; real layout runs below
        }});

        // Run the best available force-directed layout
        (function() {{
            var opts;
            try {{
                cy.makeLayout({{ name: 'cola' }});  // throws if cola not registered
                opts = getColaOpts(true);
            }} catch(e) {{
                opts = getCoseOpts();
            }}
            cy.layout(opts).run();
        }})();

        // ── Wire up the literature-rank slider now that cy exists ──────────
        (function initLitRankSync() {{
            const slider = document.getElementById('lit-rank-slider');
            const fitVisible = (duration) => {{
                const vis = cy.elements(':visible');
                if(vis.length > 0) {{
                    cy.animate({{ fit: {{ eles: vis, padding: 30 }} }},
                               {{ duration: duration }});
                }}
            }};
            if(slider) {{
                slider.addEventListener('input', e =>
                    syncLitRank(e.target.value));
                // On release, gently re-fit the camera to the visible nodes
                slider.addEventListener('change', () => fitVisible(350));
            }}
            applyCanvasFilter(litRankDefault);
            // After the initial force-directed layout settles, re-fit on
            // the visible subset so hidden ranks don't waste viewport space.
            cy.one('layoutstop', () => fitVisible(450));
        }})();

        // ── Edge type toggles & label toggles ──────────────────────────────
        const _hiddenEdgeTypes = new Set();
        let _showEdgeLabels = false;

        function toggleEdgeType(edgeType, btn) {{
            const sel = `edge[edge_type="${{edgeType}}"]`;
            if(_hiddenEdgeTypes.has(edgeType)) {{
                _hiddenEdgeTypes.delete(edgeType);
                cy.$(sel).style('display', 'element');
                if(btn) btn.classList.add('active');
            }} else {{
                _hiddenEdgeTypes.add(edgeType);
                cy.$(sel).style('display', 'none');
                if(btn) btn.classList.remove('active');
            }}
        }}
        function toggleEdgeLabels(btn) {{
            _showEdgeLabels = !_showEdgeLabels;
            cy.style().selector('edge')
                .style('text-opacity', _showEdgeLabels ? 1 : 0)
                .update();
            if(btn) btn.classList.toggle('active', _showEdgeLabels);
        }}
        // Hide edge labels by default to keep the graph readable
        cy.style().selector('edge').style('text-opacity', 0).update();

        cy.on('tap', 'node', function(evt) {{
            var node = evt.target;
            cy.elements().removeClass('highlighted dimmed');
            var connected = node.neighborhood().add(node);
            cy.elements().not(connected).addClass('dimmed');
            connected.addClass('highlighted');
            if(node.data('type') === 'protein') {{
                renderProteinDetail(node.data());
            }} else if(node.data('type') === 'pathway') {{
                renderPathwayDetail(node.data());
            }} else if(node.data('type') === 'drug') {{
                renderDrugDetail(node.data());
            }}
            switchTab('detail');
        }});

        cy.on('tap', function(evt) {{
            if(evt.target === cy) {{
                cy.elements().removeClass('highlighted dimmed');
            }}
        }});

        // ── Hover tooltip ──────────────────────────────────────────────────────
        const tooltip = document.getElementById('cy-tooltip');
        cy.on('mouseover', 'node', function(evt) {{
            var d = evt.target.data();
            var label = '';
            if(d.type === 'pathway') {{
                label = `<strong style="font-size:13px">${{d.name}}</strong><br>
                         <span style="color:#aaa">${{d.source}}</span><br>
                         Proteins: <b>${{d.count}}</b> &nbsp; p = ${{d.pval}}`;
            }} else if(d.type === 'protein') {{
                const litLine = (typeof d.litCount === 'number' && d.litCount > 0)
                    ? `<br><span style="color:#ffd54f">📚 Literature: ${{d.litCount}} paper${{d.litCount === 1 ? '' : 's'}}</span>`
                    : '';
                label = `<strong style="font-size:13px">${{d.name}}</strong><br>
                         <span style="color:#aaa">Protein / Gene · Rank #${{d.litRank ?? '?'}}</span><br>
                         HR: <b>${{d.hr}}</b> &nbsp; p = ${{d.pval}}${{litLine}}<br>
                         <span style="color:#ccc;font-size:11px">${{(d.desc||'').slice(0,60)}}${{d.desc && d.desc.length>60?'…':''}}</span>`;
            }} else if(d.type === 'drug') {{
                if(d.subtype === 'pharmaco') {{
                    const ap = d.approved ? ' · Approved' : '';
                    label = `<strong style="font-size:13px">${{d.name}}</strong><br>
                             <span style="color:#ffab91">Drug–target record${{ap}}</span>`;
                }} else {{
                    label = `<strong style="font-size:13px">${{d.name}}</strong><br>
                             <span style="color:#aaa">Drug Category</span>`;
                }}
            }}
            tooltip.innerHTML = label;
            tooltip.style.display = 'block';
        }});
        cy.on('mouseout', 'node', function() {{
            tooltip.style.display = 'none';
        }});
        cy.on('mousemove', function(evt) {{
            if(tooltip.style.display !== 'none') {{
                var rect = document.getElementById('cy-container').getBoundingClientRect();
                var x = evt.originalEvent.clientX - rect.left + 14;
                var y = evt.originalEvent.clientY - rect.top + 14;
                // Keep tooltip within container
                if(x + 230 > rect.width)  x = evt.originalEvent.clientX - rect.left - 230;
                if(y + 100 > rect.height) y = evt.originalEvent.clientY - rect.top  - 100;
                tooltip.style.left = x + 'px';
                tooltip.style.top  = y + 'px';
            }}
        }});
        // Hide tooltip while dragging a node
        cy.on('grab', 'node', function() {{ tooltip.style.display = 'none'; }});

        function highlightNode(name) {{
            var node = cy.getElementById(name);
            if(node.length > 0) {{
                cy.elements().removeClass('highlighted dimmed');
                var connected = node.neighborhood().add(node);
                cy.elements().not(connected).addClass('dimmed');
                connected.addClass('highlighted');
                cy.animate({{ fit: {{ eles: connected, padding: 50 }}, duration: 500 }});
                renderProteinDetail(node.data());
                switchTab('detail');
            }}
        }}

        function renderProteinDetail(data) {{
            const pathwayList = Object.entries(pathwayProteins)
                .filter(([pid, genes]) => genes.includes(data.name))
                .map(([pid]) => {{
                    const pNode = cy.getElementById(pid);
                    const pName = pNode.length ? pNode.data('name') : pid;
                    return `<li style="cursor:pointer; color:var(--color-pathway);"
                        onclick="cy.getElementById('${{pid}}').trigger('tap')">${{pName}}</li>`;
                }}).join('');

            // Drug–target records: collect drug nodes connected via 'pharmacogenetic' edges
            const node = cy.getElementById(data.name);
            const pharmaDrugs = [];
            const ppiPartners = [];
            if(node && node.length) {{
                node.connectedEdges().forEach(e => {{
                    const et = e.data('edge_type');
                    if(et === 'pharmaco') {{
                        const other = e.source().id() === data.name ? e.target() : e.source();
                        pharmaDrugs.push(other);
                    }} else if(et === 'ppi') {{
                        const other = e.source().id() === data.name ? e.target() : e.source();
                        ppiPartners.push({{node: other, score: e.data('score')}});
                    }}
                }});
            }}
            const pharmaHTML = pharmaDrugs.length
                ? pharmaDrugs.map(n => {{
                    const ap = n.data('approved') ? 'approved-drug' : '';
                    return `<span class="drug-chip ${{ap}}" onclick="cy.getElementById('${{n.id()}}').trigger('tap')">${{n.data('name')}}</span>`;
                  }}).join('')
                : '<em style="color:#999">No drug–target record displayed for this protein.</em>';
            const ppiHTML = ppiPartners.length
                ? ppiPartners.sort((a,b)=>b.score-a.score).slice(0,8).map(p =>
                    `<span class="protein-chip"
                       onclick="highlightNode('${{p.node.id()}}')">${{p.node.id()}}<span style="font-weight:400;font-size:10px;color:#888;margin-left:4px;">${{p.score.toFixed(2)}}</span></span>`
                  ).join('')
                : '<em style="color:#999">No retained PPI edge for this protein in the current filtered network view; this is not evidence that no STRING association exists.</em>';

            // Literature references for this gene
            const refs = (geneLitRefs[data.name] || []);
            const litCount = (typeof data.litCount === 'number') ? data.litCount : refs.length;
            const litHTML = refs.length
                ? '<ul class="ref-list">' + refs.map(r => {{
                    const cite = r.title
                        ? `${{r.num ? '['+r.num+'] ' : ''}}${{r.title}}${{r.journal ? '. <em>'+r.journal+'</em>' : ''}}${{r.year ? '. '+r.year : ''}}`
                        : 'PubMed:' + r.pmid;
                    return `<li>${{cite}} <a class="lit-link" target="_blank" href="https://pubmed.ncbi.nlm.nih.gov/${{r.pmid}}">[PubMed:${{r.pmid}}]</a></li>`;
                  }}).join('') + '</ul>'
                : '<em style="color:#999">No linked PubMed record in this view.</em>';
            const rankBadge = (typeof data.litRank === 'number')
                ? `<span class="tier-badge" style="background:#fff3e0;color:#bf360c;">📚 Lit Rank #${{data.litRank}}</span>` : '';

            const html = `
                <h2 style="color: var(--color-protein);">
                    ${{data.name}}
                    <span class="tier-badge badge-protein">Protein / Gene</span>
                    ${{rankBadge}}
                </h2>
                <div class="detail-section">
                    <label>Protein Definition</label>
                    <div>${{data.desc || 'Significant protein in ' + '{html_mod.escape(disease_short)}'}}</div>
                </div>
                <div class="detail-section">
                    <label>Statistical Evidence</label>
                    <div class="stats-grid">
                        <div class="stat-box">HR [95% CI]<strong>${{data.hr_ci || data.hr || 'Not recorded'}}</strong></div>
                        <div class="stat-box">P-value<strong>${{data.pval}}</strong></div>
                        <div class="stat-box">Literature<strong>${{litCount}} paper${{litCount === 1 ? '' : 's'}}</strong></div>
                    </div>
                </div>
                <div class="detail-section">
                    <label>Associated Pathways</label>
                    <ul style="margin-top:5px; padding-left:20px; color:#444;">
                        ${{pathwayList || '<li>Not mapped to displayed pathways.</li>'}}
                    </ul>
                </div>
                <div class="detail-section">
                    <label>STRING Functional Interaction Partners (PPI)</label>
                    <div class="protein-chip-list">${{ppiHTML}}</div>
                </div>
                <div class="detail-section">
                    <label>Recorded drug targets</label>
                    <div>${{pharmaHTML}}</div>
                </div>
                <div class="detail-section">
                    <label>Supporting Literature (${{litCount}} PubMed reference${{litCount === 1 ? '' : 's'}})</label>
                    ${{litHTML}}
                </div>`;

            document.getElementById('empty-detail').style.display = 'none';
            const container = document.getElementById('dynamic-detail');
            container.innerHTML = html;
            container.style.display = 'block';
        }}

        function renderDrugDetail(data) {{
            const node = cy.getElementById(data.id);
            const linkedGenes = [];
            if(node && node.length) {{
                node.connectedEdges().forEach(e => {{
                    const other = e.source().id() === data.id ? e.target() : e.source();
                    if(other.data('type') === 'protein') linkedGenes.push(other);
                }});
            }}
            const isPharmaco = data.subtype === 'pharmaco';
            const apTag = isPharmaco
                ? (data.approved
                    ? '<span class="tier-badge" style="background:#e8f5e9;color:#2e7d32;">Approved</span>'
                    : `<span class="tier-badge" style="background:#fff3e0;color:#bf360c;">${{data.stage || 'Stage not recorded'}}</span>`)
                : '';
            const subtypeTag = isPharmaco
                ? '<span class="tier-badge" style="background:#fff3e0;color:#bf360c;">Drug–target record</span>'
                : '<span class="tier-badge" style="background:#eef2f6;color:#455a64;">Drug Category</span>';
            const geneChips = linkedGenes.length
                ? linkedGenes.map(n =>
                    `<span class="protein-chip"
                       onclick="highlightNode('${{n.id()}}')">${{n.id()}}</span>`).join('')
                : '<em style="color:#999">No linked proteins in this graph.</em>';
            const html = `
                <h2 style="color: #bf360c;">${{data.name}} ${{subtypeTag}} ${{apTag}}</h2>
                <div class="detail-section">
                    <label>Linked Proteins (relation: ${{isPharmaco ? 'drug–target' : 'category'}})</label>
                    <div class="protein-chip-list">${{geneChips}}</div>
                </div>
                ${{isPharmaco ? `<div class="detail-section">
                    <label>Source</label>
                    <div>${{data.record_source || 'Source not recorded'}}</div>
                </div>` : ''}}`;
            document.getElementById('empty-detail').style.display = 'none';
            const container = document.getElementById('dynamic-detail');
            container.innerHTML = html;
            container.style.display = 'block';
        }}

        function renderPathwayDetail(data) {{
            const refs = pathwayRefs[data.id] || [];
            const refItems = refs.length > 0
                ? refs.map(r => `<li>${{r}}</li>`).join('')
                : '<li><em>No references extracted.</em></li>';

            const proteinList = (pathwayProteins[data.id] || []).map(gene => {{
                return `<span class="protein-chip"
                    onclick="highlightNode('${{gene}}')">${{gene}}</span>`;
            }}).join('');

            const html = `
                <h2 style="color: var(--color-pathway); font-size: 17px;">
                    ${{data.name}}
                    <span style="font-size:13px; color:#666; font-weight:normal; margin-left:5px;">
                        (${{data.termId}})
                    </span>
                </h2>
                <div class="detail-section">
                    <label>Pathway Enrichment Statistics (Table 1)</label>
                    <div class="stats-grid">
                        <div class="stat-box">Evidence type<br>
                            <span class="tier-badge badge-pathway" style="margin:4px 0 0 0;">
                                ${{data.source}}
                            </span>
                        </div>
                        <div class="stat-box">Proteins<strong>${{data.count}}</strong></div>
                        <div class="stat-box">Weighted Score<strong>${{data.score}}</strong></div>
                        <div class="stat-box">p-value<strong>${{data.pval}}</strong></div>
                    </div>
                </div>
                <div class="detail-section">
                    <label>Associated Proteins</label>
                    <div class="protein-chip-list">
                        ${{proteinList || '<em style="color:#999">No proteins mapped.</em>'}}
                    </div>
                </div>
                <div class="detail-section">
                    <label>Full Academic Context</label>
                    <div class="academic-text">${{data.context}}${{data.citationHtml || ''}}</div>
                </div>
                <div class="detail-section">
                    <label>Linked References</label>
                    <ul class="ref-list">${{refItems}}</ul>
                </div>`;

            document.getElementById('empty-detail').style.display = 'none';
            const container = document.getElementById('dynamic-detail');
            container.innerHTML = html;
            container.style.display = 'block';
        }}
    </script>
</body>
</html>"""


def convert(csv_path: Path, v1_path: Path, out_path: Path, state_path: Path):
    print(f"  CSV : {csv_path.name}")
    print(f"  V1  : {v1_path.name}")
    state = evidence_state.EvidenceState.load(state_path)
    print(f"  STATE: {state_path.name} (S* version {state.version})")
    views = project_state(state)
    dashboard = views["D"]
    info = dashboard["info"]
    proteins = dashboard["proteins"]
    omissions = dashboard["omissions"]
    pw_nodes, pr_nodes, dr_nodes, edges, projection = dashboard["elements"]
    rendered_interactions = projection["rendered_interactions"]
    budgeted_edges = projection["budgeted_edges"]
    rendered_drug_targets = projection["rendered_drug_targets"]
    budgeted_drugs = projection["budgeted_drugs"]
    off_view = projection["off_view"]
    budgeted_indications = projection["budgeted_indications"]
    rendered_memberships = projection["rendered_memberships"]
    membership_omissions = projection["membership_omissions"]

    output = generate_v3_html(
        disease_name   = info["disease_name"],
        n_proteins     = info["n_proteins"],
        n_pathways     = info["n_pathways"],
        intro_paragraphs = info["intro_paragraphs"],
        pathways       = info["pathways"],
        proteins       = proteins,
        pathway_nodes  = pw_nodes,
        protein_nodes  = pr_nodes,
        drug_nodes     = dr_nodes,
        edges          = edges,
        colors         = pick_colors(info["disease_name"]),
        supporting     = info["supporting_fallback"],
    )

    # Visualization stage of the evidence-continuity gate: D must carry every
    # pathway and publication the report it renders carried, and must not
    # introduce any the source does not support.
    gate_context = {
        "request": {"type": "visualization", "disease": info["disease_name"]},
        "required_publications": sorted(
            {pmid for p in info["pathways"] for pmid in p["pmids"]}),
    }
    # The validation context for D is the finalized state itself. Coverage is
    # demanded over every ranked term S* holds, not over the ones D chose to
    # render -- the latter compares the output against itself. What the
    # display budget set aside is declared, so it is reported as a budgeted
    # omission and only an unexplained absence fails the gate.
    gate_context["expected_publications"] = sorted(state.pmids())
    # Every identifier S* holds, not only its enrichment terms: the drug
    # layer brings MONDO, EFO, HP and GO identifiers into the state, and the
    # term namespace is shared with g:Profiler's GO and HP terms. Comparing
    # against the term index alone reports a held identifier as an
    # introduced one. What D is *required* to carry is unchanged below.
    gate_context["expected_terms"] = sorted(state.held_identifiers())
    gate_context["required_terms"] = sorted(
        term.attributes.get("native", term.curie)
        for term in state.terms(RANKED_GROUPS))
    if budgeted_edges or budgeted_drugs or off_view or membership_omissions:
        omissions = {name: list(items)
                     for name, items in (omissions or {}).items()}
        for name, items in membership_omissions.items():
            omissions.setdefault(name, []).extend(items)
        if budgeted_edges:
            omissions["projection_edges"] = budgeted_edges
        if budgeted_drugs:
            omissions["projection_drugs"] = budgeted_drugs
        if budgeted_indications:
            omissions["projection_indications"] = budgeted_indications
        if off_view:
            # Absent because an endpoint is not on the canvas, which the
            # protein budget decided. Naming that budget rather than the
            # relation budgets keeps the attrition cause recoverable.
            omissions.setdefault("projection_proteins", []).extend(off_view)
    gate_context["declared_budgets"] = omissions
    # Association fidelity, against the very set the edges were projected
    # from. Keyed by the symbol pair on both sides, so what D renders can be
    # compared with what S* holds without either side having to know the
    # other's identifier scheme.
    gate_context["interactions"] = dashboard["interactions"]
    gate_context["rendered_interactions"] = rendered_interactions
    # The drug layer, on the same terms: projected from S*, validated against
    # the same set it was projected from, with the direction and the stage
    # the obligation requires D to preserve.
    gate_context["drug_targets"] = dashboard["drugs"]
    gate_context["rendered_drug_targets"] = rendered_drug_targets
    # Pathway membership, the relation layer that went ungated until the C_k
    # audit read the frozen artifacts and found an edge S* did not hold.
    gate_context["memberships"] = dashboard["memberships"]
    gate_context["rendered_memberships"] = rendered_memberships
    gate_config = gate.config_for_invariants("VLC")
    gate_report = gate.evaluate(
        gate.VISUALIZATION, "v3_interface", output, gate_context, gate_config)
    print(f"  GATE: {gate_report.summary()} [arm {gate_config.arm}] "
          f"[projector deterministic]")
    for violation in gate_report.errors[:10]:
        print(f"        [{violation.check}] {violation.message}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(output, encoding="utf-8")
    if views["R2"] is not None:
        r2_path = out_path.parent / (re.sub(r"_v1$", "", v1_path.stem) + "_v2.html")
        final_report.write_html(views["R2"], r2_path)
    gate_record = gate_report.to_dict()
    # Which projector rendered D is part of what the page is. A deterministic
    # page can be reproduced from S* alone; a generated one cannot, and the
    # record has to be able to tell them apart afterwards.
    gate_record["projector"] = "deterministic"
    out_path.with_suffix(".gate.json").write_text(
        json.dumps(gate_record, indent=2, default=str), encoding="utf-8")
    print(f"  OUT : {out_path}")
    print(f"  Proteins={len(proteins)}  Pathways={len(info['pathways'])}  "
          f"Edges≈{len(edges)}  Drugs={len(dr_nodes)}"
          + (f" (+{len(budgeted_drugs)} drug, +{len(budgeted_indications)} "
             f"indication over budget)"
             if budgeted_drugs or budgeted_indications else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    convert(args.csv, args.v1, args.out, args.state)


if __name__ == "__main__":
    main()
