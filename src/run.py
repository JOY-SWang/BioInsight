import markdown
import os
import re
from agents import budgets
from agents import checkpoint
from agents import disease_names
from agents import drug_context
from agents import document as evidence_document
from agents import gate
from agents import final_report
from agents import replay as synthesis_replay
from agents import retention
from agents import state as evidence_state
from agents.utils import query_utils
from agents.utils import retrieval_cache
from agents.utils.general_utils import (
    append_citations_to_paragraphs,
    extract_pmids_from_citations,
    format_citations_inline,
    get_pubmed_link,
)
import traceback

_NON_IMG_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.gif', '.svg', '.webp', '.bmp', '.ico')

def _fix_url_images_to_links(html: str) -> str:
    """Convert <img> tags with broken or non-image srcs into links or remove them."""
    def replace(match):
        tag = match.group(0)
        src_m = re.search(r'src=["\']([^"\']+)["\']', tag)
        alt_m = re.search(r'alt=["\']([^"\']*)["\']', tag)
        if src_m:
            src = src_m.group(1)
            alt = alt_m.group(1) if alt_m else src
            # Drop broken "None" placeholders entirely
            if src.lower() == 'none':
                return ''
            # Convert web URLs in image syntax to hyperlinks
            if src.startswith('http') and not src.lower().endswith(_NON_IMG_EXTENSIONS):
                return f'<a href="{src}">{alt}</a>'
        return tag
    return re.sub(r'<img[^>]+>', replace, html)


def markdown_to_html(final_report, img_dir, result_dir, disease_file_name, version):
    html = markdown.markdown(final_report, extensions=['tables'])
    css = '''
    @page { 
        size: letter;
        margin: 1in;
    }
    body {
        font-size: 12pt;
        font-family: Arial, sans-serif;
        line-height: 1.5;
    }
    table {
        font-size: 10pt;
        width: 95%;
        border-collapse: collapse;
        margin: 20px 0;
    }
    th, td {
        border: 1px solid #ddd;
        padding: 8px;
        text-align: left;
    }
    th {
        background-color: #f5f5f5;
    }
    img {
        max-width: 400px;
        height: auto;
        display: block;
        margin: 12px 0;
    }
    '''
    css_file = f"{result_dir}/style.css"
    with open(css_file, 'w') as f:
        f.write(css)

    # Keep relative imgs/ paths so the HTML works from its own directory.
    # Non-image URLs wrapped in image syntax are converted to hyperlinks.
    html = _fix_url_images_to_links(html)
    html_full = f"""
        <html>
        <head>
        <style>
        {css}
        </style>
        </head>
        <body>
        {html}
        </body>
        </html>
        """
    html_path = f"{result_dir}/{disease_file_name}_v{version}.html"
    with open(html_path, "w") as f:
        f.write(html_full)

def _gated(agent, stage, task, configs, context, gate_log,
           records=None, on_failure="keep", max_revisions=1, subject="",
           config=None, journal=None, journal_role=None, record_context=None,
           drop_records=None):
  """Call an agent and hold its artifact to the evidence-continuity gate.

  The candidate output is evaluated against its validation context. A rejected
  artifact is returned to the producing agent for a revision, with the gate's
  corrective feedback appended to its prompt; the revision is adopted only if it
  passes or reduces the error count. ``on_failure`` decides the fate of an
  artifact that still fails: ``"keep"`` retains it and marks the failure in the
  gate log, ``"drop"`` discards it so no unvalidated content reaches the report.

  ``records`` extracts the gateable record(s) from a raw return value that is
  not itself a single record; it returns an empty mapping when there is nothing
  to validate.

  ``record_context(raw, key)`` gives one record its own validation context, for a
  call whose records answer to different evidence. ``drop_records(artifact)``
  returns the artifact without its failing records, so ``"drop"`` removes what
  failed rather than the passing, evidence-bearing records beside it; a call with
  no such function is dropped whole.

  ``subject`` names what the artifact is about -- a term identifier, a gap, a
  protein set -- and goes into the artifact identifier that ties an attempt to
  its revision in the gate log.

  ``journal`` records what this call was asked to produce, so the projector can
  later be re-run against the same input with a different model. It records the
  payload before the call, not the answer after it: a replay that could see the
  original answer would no longer be an independent projection. ``journal_role``
  says how this artifact enters the draft, which is what lets the replay
  reassemble it.

  Returns ``(artifact, report)``.
  """
  def _evaluate(raw):
    if records is None:
      return gate.evaluate(stage, task, raw, context, config)
    by_key = records(raw) or {}
    if not by_key:
      return gate.GateReport(stage=stage, task=task)
    return gate.merge_reports(
        [gate.evaluate(stage, task, record,
                       record_context(raw, key) if record_context else context,
                       config)
         for key, record in by_key.items()],
        stage=stage, task=task)

  artifact_id = gate_log.new_artifact_id(stage, task, subject)
  if journal is not None and journal_role is not None:
    journal.record_call(task, journal_role, configs,
                        subject=subject, artifact_id=artifact_id)
  artifact = agent.act(task, configs)
  report = _evaluate(artifact)
  gate_log.record(report, attempt=0, accepted=report.passed,
                  artifact_id=artifact_id)
  if not report.passed:
    print(f"     ---| {report.summary()}")

  attempt = 0
  while not report.passed and attempt < max_revisions:
    attempt += 1
    # What the repair was asked to fix, so what it introduced can be told apart
    # from what it inherited. A revision that trades one violation for another
    # is not an improvement, and a pass/fail bit cannot show that it happened.
    before = set(report.codes())
    revised = agent.act(task, dict(configs, revision_note=report.feedback()))
    revised_report = _evaluate(revised)
    accepted = (revised_report.passed
                or len(revised_report.errors) < len(report.errors))
    after = set(revised_report.codes())
    introduced = sorted(after - before)
    gate_log.record(revised_report, attempt=attempt, accepted=accepted,
                    artifact_id=artifact_id,
                    repair_outcome=("passed" if revised_report.passed
                                    else "improved" if accepted else "rejected"),
                    new_codes=introduced,
                    resolved_codes=sorted(before - after))
    note = "" if accepted else " (rejected, keeping previous)"
    if introduced:
      note += f" [introduced {', '.join(introduced)}]"
    print(f"     ---| revision {attempt}: {revised_report.summary()}{note}")
    if accepted:
      artifact, report = revised, revised_report

  if not report.passed and on_failure == "drop":
    if drop_records is not None:
      return drop_records(artifact), report
    return None, report
  return artifact, report


# How many proteins one Protein_Function_Analysis call is handed. R1 handed over
# whole residual lists and the model answered for 18 of 42 and 14 of 30, which is
# an omission no budget declared. Listed in budgets.py.
PROTEINS_PER_CALL = 12
# Input proteins outside every analysed pathway that are analysed individually,
# most significant first. On R1, 70 % of the input proteins were in no analysed
# pathway and R was never asked about them, including 4 of Alzheimer's 10.
UNASSIGNED_PROTEINS = 20
DEFAULT_EVIDENCE_REQUESTS = 40
# The Search-Reasoning loop's cap. A cap, not a target: the loop also stops on the
# first iteration that brings no publication new to S (``search_loop`` in S*
# records which). Each iteration still takes ``max_requests_per_iteration`` gaps.
# R1 and R2 ran 2, and every run reached it -- the open gaps outnumber the budget
# (AF on R2: 443 raised) -- so the cap, not the questions, ended the loop.
DEFAULT_MAX_ITERATIONS = 5
# Gate findings that more evidence can answer, routed into S.gaps. Every other
# finding is about how an artifact is written -- placement, a set_aside reason,
# an identifier outside its packet -- and new publications cannot repair that:
# those go back to the producing agent through _gated, never to retrieval.
GATE_GAP_CODES = ("L.packet_unused", "L.gap_declared")
FUNCTION_NOT_FOUND = "Function not found"
# S* knows a claim has no publication; a reader of R cannot, because anchors are
# stripped. Applied at assembly from S*, after the last model rewrite.
NO_PUBLICATION_NOTE = ("*[No publication on record for this protein: this "
                       "paragraph rests on its UniProt function annotation.]*")
# The keep policy retains an artifact the gate still rejects after its revision.
# S* records which; without this note a reader of R could not tell such a
# paragraph from one that passed.
GATE_FAILED_NOTE = ("*[This paragraph did not pass the evidence-continuity gate "
                    "({codes}); it is kept and its failure is logged.]*")


def _admitted_pmids(task, record):
  """``(admitted, listed only)``: the PMIDs a Reasoning record lists, split by
  whether a sentence of it cites them.

  Evidence used to enter S* from the ``citations`` list alone, and
  ``append_citations_to_paragraphs`` then attached the whole list to any paragraph
  that cited nothing, so a publication the agent never put beside a statement
  became that statement's evidence in S* and in R. Only what a sentence cites is
  admitted now -- the reading the gate checks (``gate.inline_pmids``) -- and what was
  only listed is recorded beside the claim (``_audit_claim``), not dropped silently.
  """
  if not isinstance(record, dict):
    return [], []
  listed = extract_pmids_from_citations(record.get("citations", []))
  inline = gate.inline_pmids(task, record)
  return ([pmid for pmid in listed if pmid in inline],
          [pmid for pmid in listed if pmid not in inline])


def _error_codes(report, where=None):
  """The error codes a gate report still carries, for one record if ``where``."""
  if report is None:
    return []
  return sorted({v.code for v in report.errors
                 if where is None or v.detail.get("where", "") == where})


def _audit_claim(state, claim_id, task, record, codes=()):
  """Record beside S* what a Reasoning claim listed but never cited, and which
  gate codes its artifact still fails under the keep policy.

  Kept in ``state.attributes`` rather than the claim's qualifiers: qualifiers
  travel in the anchor every coherence rewrite must copy verbatim.

  An artifact under the v3 accounting contract also leaves its accounting here
  -- what it set aside, on which ground, its ``question_kind`` and its
  ``edges`` -- and nowhere in its prose: a set-aside record cited in a sentence
  saying it does not address the question is a citation the reader is told to
  trust and the sentence does not use.
  """
  if claim_id not in state.claims or not isinstance(record, dict):
    return
  _admitted, listed_only = _admitted_pmids(task, record)
  entry = {}
  if listed_only:
    entry["listed_not_cited"] = listed_only
  if codes:
    entry["gate_codes"] = sorted(set(codes))
  aside = [{k: e[k] for k in ("ground", "reason", "ids") if k in e}
           for e in record.get("set_aside") or [] if isinstance(e, dict)]
  if aside:
    entry["set_aside"] = aside
  if record.get("question_kind"):
    entry["question_kind"] = str(record["question_kind"])
  edges = [{k: e[k] for k in ("id", "partner", "score", "decision") if k in e}
           for e in record.get("edges") or [] if isinstance(e, dict)]
  if edges:
    entry["edges"] = edges
  if entry:
    state.attributes.setdefault("reasoning_audit", {})[claim_id] = entry


def _claim_notes(state):
  """The reader-visible note each claim's paragraph carries in R."""
  notes = {}
  audit = state.attributes.get("reasoning_audit") or {}
  for claim in state.claims.values():
    parts = []
    if (claim.qualifiers.get("evidence_status")
        == evidence_state.EVIDENCE_NO_PUBLICATION):
      parts.append(NO_PUBLICATION_NOTE)
    codes = (audit.get(claim.id) or {}).get("gate_codes")
    if codes:
      parts.append(GATE_FAILED_NOTE.format(codes=", ".join(codes)))
    if parts:
      notes[claim.id] = " ".join(parts)
  return notes


def _batches(items, size):
  items = list(items)
  return [items[i:i + size] for i in range(0, len(items), size)]


def _has_function_record(record):
  """Whether the knowledge base holds a statement to analyse for this protein.

  A record reading "Function not found" gives the model nothing, so an entry
  written for it comes from the model's own memory: 7 of R1's protein paragraphs
  did. Such a protein is not asked about; it is searched for instead.
  """
  if not isinstance(record, dict):
    return False
  functions = str(record.get("functions") or "").strip()
  return bool(functions) and functions != FUNCTION_NOT_FOUND


def _own_publications(record):
  return [str(pmid) for pmid in (record or {}).get("publication_ids") or []]


def _protein_context(function_records, request, gap_checks=None):
  """What one protein call answers to: each protein to its own publications."""
  symbols = list(function_records)
  packets = {symbol: _own_publications(record)
             for symbol, record in function_records.items()}
  context = {"allowed_entities": symbols,
             "required_entities": symbols,
             "entity_packets": packets,
             "packet": sorted({pmid for own in packets.values() for pmid in own}),
             "request": request}
  if gap_checks is not None:
    context["gap_checks"] = gap_checks
  return context


_SYMBOL_VOCABULARY = {}


def _symbol_vocabulary(query_agent):
  """Every symbol the knowledge base files a function record under.

  What a gap or a rewrite is read against for protein names: wide enough that a
  gap naming a protein the state does not hold is seen as one, and drawn from
  the knowledge base the pipeline already loaded rather than from a model.
  """
  key = id(query_agent)
  if key not in _SYMBOL_VOCABULARY:
    functions = getattr(query_agent, "protein_functions", None) or {}
    _SYMBOL_VOCABULARY[key] = frozenset(str(k) for k in functions)
  return _SYMBOL_VOCABULARY[key]


def _state_symbols(state):
  """The gene symbols S holds: what a Synthesis source sentence is read for when
  placing its citations. From S, so a replay reading the finalized state reads
  the source the same way."""
  return frozenset(e.label for e in state.entities.values()
                   if e.category == evidence_state.CATEGORY_GENE and e.label)


def _gap_checks(state, subject_names, vocabulary, exclude=()):
  """``gap_checks`` for a Reasoning call: what its gaps are held to.

  The subject its gaps must name to declare evidence open, the state's open gaps
  (less the one being answered) for the certainty check, and the vocabulary and
  held entities a gap's proteins are read against. All read from S at the time
  of the call, so the gate stays a function of what it is handed.
  """
  skip = set(exclude)
  return {
      "subject_names": [str(n) for n in subject_names if str(n).strip()],
      "open_gaps": [{"id": g.id, "description": g.description}
                    for g in state.open_gaps() if g.id not in skip],
      "entity_vocabulary": vocabulary,
      "state_entities": sorted({e.label for e in state.entities.values()
                                if e.label}),
  }


def _passing_entity_records(task, context, config):
  """``drop_records`` for an entity-keyed artifact: keep the records that pass."""
  alone = dict(context, required_entities=())

  def _keep(artifact):
    if not isinstance(artifact, dict):
      return None
    kept = {key: value for key, value in artifact.items()
            if gate.evaluate(gate.REASONING, task, {key: value}, alone, config).passed}
    return kept or None
  return _keep


def _analyse_proteins(reasoning_agent, function_records, disease_name, query_agent,
                      request, gate_log, gate_config, on_gate_failure, subject,
                      codes_out=None, gap_checks=None, findings_out=None):
  """Gated protein analysis, split so that no call's list outruns its answer.

  Returns one ``{symbol: record}`` mapping, so a claim's index stays unique within
  its request however many calls produced it. ``codes_out`` collects, per symbol,
  the error codes its record still fails.
  """
  merged = {}
  for batch in _batches(function_records, PROTEINS_PER_CALL):
    records = {symbol: function_records[symbol] for symbol in batch}
    context = _protein_context(records, request, gap_checks)
    artifact, report = _gated(
        reasoning_agent, gate.REASONING, "Protein_Function_Analysis",
        {"proteins_list": batch, "disease_name": disease_name,
         "query_agent": query_agent, "function_records": records},
        context, gate_log, config=gate_config, on_failure=on_gate_failure,
        subject=subject,
        drop_records=_passing_entity_records(
            "Protein_Function_Analysis", context, gate_config or gate.DEFAULT_CONFIG))
    if isinstance(artifact, dict):
      merged.update(artifact)
      if codes_out is not None:
        for symbol in artifact:
          codes = _error_codes(report, where=str(symbol))
          if codes:
            codes_out[str(symbol)] = codes
    # From the report, not the artifact: under drop a failing protein is gone
    # from the artifact, and its evidence is still unanswered.
    if findings_out is not None:
      for code, detail in _gap_findings(report):
        if detail.get("where"):
          findings_out.setdefault(str(detail["where"]), []).append((code, detail))
  return merged


def _significance(protein_records, symbol):
  """Sort key: the input table's P value, unknown last."""
  try:
    return float((protein_records or {}).get(symbol, {}).get("pval_str", ""))
  except (TypeError, ValueError):
    return float("inf")


def _select_unassigned(input_proteins, analysed, protein_records,
                       budget=UNASSIGNED_PROTEINS):
  """Input proteins in no analysed pathway: ``(selected, not selected)``.

  Ranked by significance rather than left to a model, and the cut is returned, so
  what R does not discuss is a declared omission rather than an absence.
  """
  analysed = {str(p).strip() for p in analysed}
  seen, outside = set(), []
  for protein in input_proteins:
    symbol = str(protein).strip()
    if symbol and symbol not in analysed and symbol not in seen:
      seen.add(symbol)
      outside.append(symbol)
  ranked = sorted(outside, key=lambda s: _significance(protein_records, s))
  return ranked[:budget], ranked[budget:]


def _anchored(state, claim_id, text):
  """Wrap rendered prose in the anchor of the claim it renders.

  The declared certainty and qualifiers are read from S*, not from the artifact
  that produced the prose, so the anchor states what the state holds. Any later
  divergence is then a divergence of the projection rather than a disagreement
  between two copies of the same fact.
  """
  claim = state.claims.get(claim_id)
  if claim is None or not str(text or "").strip():
    return text or ""
  return evidence_document.render([evidence_document.Span(
      kind=evidence_document.CLAIM, text=str(text), claim_id=claim.id,
      certainty=claim.certainty, qualifiers=dict(claim.qualifiers))])


def _pathway_overview_context(pathway_rows, protein_symbols, disease_name):
  """What the pathway overview may rest on: the enrichment table, and nothing more.

  The overview is handed term names, identifiers, p-values, scores, counts and
  descriptions -- no publication and no gene list. Asked for "supporting
  evidence from the literature" anyway, every one of the five frozen overviews
  supplied some from the model's own knowledge, and the seed revision that
  follows was then held to keeping it. So the overview is checked against the
  table: no publication, no term the table lacks, no statement rested on
  literature it was never given, and no protein the table does not name.
  """
  table_text = " ".join(f"{row.get('name', '')} {row.get('description', '')}"
                        for row in pathway_rows)
  vocabulary = sorted({str(s).strip() for s in protein_symbols if str(s).strip()})
  return {
      "request": {"disease": disease_name},
      "expected_publications": [],
      "expected_terms": sorted({str(row.get("native")) for row in pathway_rows
                                if row.get("native")}),
      "literature_supplied": False,
      "entity_vocabulary": vocabulary,
      "allowed_entities": sorted(gate.vocabulary_mentions(table_text, vocabulary)),
  }


def _network_overview_context(ppi_summary, pathway_proteins, protein_symbols,
                              term_native, disease_name):
  """What the network overview may rest on: the summary it was given.

  The summary is computed from the STRING associations retained in the local
  knowledge base. A trusted source does not make a rewrite of it faithful, and
  the rewrite becomes the text the section's coherence pass is held to. So: no
  publication, no term but this pathway's, no statement rested on literature,
  no protein outside this pathway's set, and no scored association restated as
  physical binding unless the edge evidence says so.
  """
  context = {
      "request": {"disease": disease_name, "term_id": term_native},
      "expected_publications": [],
      "expected_terms": [str(term_native)] if term_native else [],
      "literature_supplied": False,
      "entity_vocabulary": sorted({str(s).strip() for s in protein_symbols
                                   if str(s).strip()}),
      "allowed_entities": sorted({str(p).strip() for p in pathway_proteins
                                  if str(p).strip()}),
  }
  # An empty summary means none was produced, not that no edge survived; only a
  # real one may demand that the prose state a limitation.
  if isinstance(ppi_summary, dict) and ppi_summary:
    context["ppi_summary"] = ppi_summary
  return context


def _claims_context(state):
  """The claim records a narrative projection is checked against."""
  return {claim.id: {"certainty": claim.certainty,
                     "qualifiers": dict(claim.qualifiers)}
          for claim in state.claims.values()}


def _ingest_candidates(delta, source_request_id, candidates):
  """Every scored publication for one request, retained or not.

  A candidate the threshold rejected, or one a display budget ranked below the
  cut, is recorded rather than dropped: the components of f(q,a) that decided its
  fate are exactly what a check of the threshold's effect needs, and once the
  scalar is discarded no later stage can recover them.
  """
  for item, retained, rejected_by in candidates or ():
    delta.add(evidence_state.scored_candidate(
        item, source_request_id, retained, rejected_by))
  return delta


def _ingest_enrichment(state, top_pathways, gene_curies):
  """Enrichment terms and their gene associations, as a state delta.

  Each ranked term becomes a normalized entity and each overlapping gene gets a
  typed association to it, with the predicate chosen from the term's evidence
  group so a phenotype hit is never recorded as pathway participation.
  """
  delta = evidence_state.StateDelta(note="g:Profiler enrichment")
  for _, row in top_pathways.iterrows():
    term = evidence_state.term_entity(
        row["native"], row["name"], row["source"],
        description=row.get("description", ""),
        attributes={"p_value": row.get("p_value"),
                    "term_size": row.get("term_size"),
                    "intersection_size": row.get("intersection_size"),
                    "score": row.get("score"),
                    "pubmed_relevance": row.get("pubmed_relevance"),
                    "num_publications": row.get("num_publications"),
                    # Terms absorbed into this one during construction, with the
                    # rule and the measure that decided it. Without them a merged
                    # term is simply gone and no check can tell that the surviving
                    # term stands for several findings rather than one.
                    "merged_terms": list(row.get("merged_terms") or [])})
    request = evidence_state.Request(
        id=evidence_state.request_id(evidence_state.REQUEST_PATHWAY, row["native"]),
        type=evidence_state.REQUEST_PATHWAY,
        disease=state.disease,
        payload={"term_id": row["native"], "pathway": row["name"],
                 # What was actually asked of each database for this term, so a
                 # later pass can re-ask exactly it rather than rebuild the
                 # string and miss the corpus entry it meant to fill.
                 "queries": list(row.get("retrieval_queries") or [])})
    delta.add(term, request)
    _ingest_candidates(delta, request.id, row.get("retrieval_candidates"))
    for symbol in row["intersections"]:
      curie = gene_curies.get(str(symbol).strip())
      gene = state.entity(curie) if curie else None
      if gene is None:
        continue
      delta.add(evidence_state.enrichment_association(
          gene, term, row["source"], p_value=row.get("p_value"),
          source_request=request.id))
  return delta


def _ingest_reasoning(state, source_request_id, packet, artifact, term_curie):
  """Accepted evidence and the claim it supports, as a state delta.

  Only publications the artifact actually cites are admitted, and only when they
  resolve against the packet the Search Agent supplied -- which the gate has
  already checked. Retrieved publications that were never cited stay outside S.
  """
  delta = evidence_state.StateDelta(note=f"reasoning for {term_curie}")
  if not isinstance(artifact, dict):
    return delta

  by_pmid = {}
  for publication in (packet if isinstance(packet, (list, tuple)) else []):
    if isinstance(publication, dict):
      by_pmid[str(publication.get("PMID", "")).strip()] = publication

  # The stance the Reasoning Agent assigned to each cited publication. A
  # contradicting or qualifying item is retained with its stance rather than
  # being dropped or averaged into a single "supports".
  stance_by_pmid = {}
  for entry in artifact.get("evidence_assessment") or []:
    if not isinstance(entry, dict):
      continue
    for pmid in extract_pmids_from_citations([entry.get("pmid", "")]):
      stance = str(entry.get("stance", "")).strip().lower()
      if stance in evidence_state.STANCES:
        stance_by_pmid[pmid] = stance

  cited, _listed_only = _admitted_pmids("Pathway_Analysis", artifact)
  evidence_ids = []
  for pmid in cited:
    publication = by_pmid.get(pmid)
    if publication is None:
      continue  # unresolvable: the gate reports it; it must not enter S
    record = evidence_state.accepted_evidence(
        publication, source_request_id,
        stance=stance_by_pmid.get(pmid, evidence_state.STANCE_SUPPORTS),
        retrieved_from=publication.get("Source", ""))
    if record is not None:
      delta.add(record)
      evidence_ids.append(record.id)

  # Unresolved questions become first-class records, so the next retrieval round
  # has something concrete to target.
  for index, description in enumerate(artifact.get("gaps") or []):
    if not isinstance(description, str) or not description.strip():
      continue
    delta.add(evidence_state.Gap(
        id=evidence_state.gap_id(source_request_id, index),
        description=description.strip(),
        request_type=evidence_state.REQUEST_PATHWAY,
        payload={"term": term_curie},
        raised_at_version=state.version))

  # Kept as separate paragraphs: a projection renders each one on its own, and
  # collapsing them would fuse two claims into a single block of prose.
  text = "\n\n".join(part.strip() for part in (artifact.get("description", ""),
                                               artifact.get("explanation", ""))
                     if part and part.strip())
  if text.strip():
    certainty = str(artifact.get("certainty", "")).strip().lower()
    if certainty not in evidence_state.CERTAINTY_LEVELS:
      certainty = "moderate" if evidence_ids else "low"
    delta.add(evidence_state.Claim(
        id=evidence_state.claim_id(source_request_id, 0),
        text=text,
        certainty=certainty,
        association_ids=[a.id for a in state.associations.values()
                         if a.object == term_curie],
        evidence_ids=evidence_ids,
        request_id=source_request_id,
        qualifiers={"term": term_curie,
                    "has_contradiction": any(
                        s == evidence_state.STANCE_CONTRADICTS
                        for s in stance_by_pmid.values())}))
  return delta


DEFAULT_FUNCTIONS_SOURCE = "knowledge_base/protein_functions.json"


def _ingest_protein_reasoning(state, source_request_id, function_records,
                              artifact, gene_curies, source=DEFAULT_FUNCTIONS_SOURCE):
  """Per-protein claims, their accepted evidence and their gaps.

  The protein analysis is keyed by symbol, so each entry becomes a claim about
  one gene entity. Its citations resolve against that protein's own function
  record, the packet the gate checked it against: a paper a sibling holds is not
  evidence about this protein. A protein whose record holds no publication is
  declared so on its claim, which is what R's note and the evidence requests read.
  """
  delta = evidence_state.StateDelta(note="protein-level reasoning")
  if not isinstance(artifact, dict):
    return delta

  for index, (symbol, record) in enumerate(artifact.items()):
    curie = gene_curies.get(str(symbol).strip())
    if not curie or not isinstance(record, dict):
      continue
    allowed_pmids = set(_own_publications(
        (function_records or {}).get(str(symbol).strip())))

    stance_by_pmid = {}
    for entry in record.get("evidence_assessment") or []:
      if not isinstance(entry, dict):
        continue
      for pmid in extract_pmids_from_citations([entry.get("pmid", "")]):
        stance = str(entry.get("stance", "")).strip().lower()
        if stance in evidence_state.STANCES:
          stance_by_pmid[pmid] = stance

    evidence_ids = []
    for pmid in _admitted_pmids("Protein_Function_Analysis", record)[0]:
      if pmid not in allowed_pmids:
        continue  # unresolvable against the supplied records
      accepted = evidence_state.accepted_evidence(
          {"PMID": pmid}, source_request_id,
          stance=stance_by_pmid.get(pmid, evidence_state.STANCE_SUPPORTS),
          retrieved_from=source)
      if accepted is not None:
        delta.add(accepted)
        evidence_ids.append(accepted.id)

    text = "\n\n".join(part.strip() for part in (record.get("function", ""),
                                                 record.get("explanation", ""))
                       if part and part.strip())
    if text.strip():
      certainty = str(record.get("certainty", "")).strip().lower()
      if certainty not in evidence_state.CERTAINTY_LEVELS:
        certainty = "moderate" if evidence_ids else "low"
      qualifiers = {"protein": curie,
                    "has_contradiction": any(
                        s == evidence_state.STANCE_CONTRADICTS
                        for s in stance_by_pmid.values())}
      if not allowed_pmids:
        certainty = "low"
        qualifiers["evidence_status"] = evidence_state.EVIDENCE_NO_PUBLICATION
      delta.add(evidence_state.Claim(
          id=evidence_state.claim_id(source_request_id, f"protein-{index}"),
          text=text,
          certainty=certainty,
          evidence_ids=evidence_ids,
          request_id=source_request_id,
          qualifiers=qualifiers))

    for gap_index, description in enumerate(record.get("gaps") or []):
      if not isinstance(description, str) or not description.strip():
        continue
      delta.add(evidence_state.Gap(
          id=evidence_state.gap_id(source_request_id, f"protein-{index}-{gap_index}"),
          description=description.strip(),
          request_type=evidence_state.REQUEST_TARGET_DRUG,
          payload={"protein": curie},
          raised_at_version=state.version))
  return delta


def _cluster_publications(function_records, members):
  return sorted({pmid for member in members
                 for pmid in _own_publications((function_records or {}).get(member))})


def _ingest_cluster_reasoning(state, source_request_id, function_records, clusters,
                              cluster_functions, gene_curies, term_curie, source=DEFAULT_FUNCTIONS_SOURCE):
  """Cluster claims, their accepted evidence and their gaps.

  Cluster prose used to reach R with no claim in S* and its citations outside the
  evidence collection: 47 artifacts on R1, whose papers D could never show and
  whose citations the gate had no packet to resolve. A citation is admitted only
  if it resolves against the publications of the cluster's own members.
  """
  delta = evidence_state.StateDelta(note=f"cluster reasoning for {term_curie}")
  members_by_name = {"-".join(group): group for group in (clusters or [])}
  for index, (name, record) in enumerate((cluster_functions or {}).items()):
    if not isinstance(record, dict):
      continue
    members = members_by_name.get(name, [])
    allowed = set(_cluster_publications(function_records, members))

    stance_by_pmid = {}
    for entry in record.get("evidence_assessment") or []:
      if not isinstance(entry, dict):
        continue
      for pmid in extract_pmids_from_citations([entry.get("pmid", "")]):
        stance = str(entry.get("stance", "")).strip().lower()
        if stance in evidence_state.STANCES:
          stance_by_pmid[pmid] = stance

    evidence_ids = []
    for pmid in _admitted_pmids("Cluster_Function_Analysis", record)[0]:
      if pmid not in allowed:
        continue
      accepted = evidence_state.accepted_evidence(
          {"PMID": pmid}, source_request_id,
          stance=stance_by_pmid.get(pmid, evidence_state.STANCE_SUPPORTS),
          retrieved_from=source)
      if accepted is not None:
        delta.add(accepted)
        evidence_ids.append(accepted.id)

    text = "\n\n".join(str(part).strip()
                       for part in (record.get("cluster_function", ""),
                                    record.get("explanation", ""))
                       if part and str(part).strip())
    if text.strip():
      certainty = str(record.get("certainty", "")).strip().lower()
      if certainty not in evidence_state.CERTAINTY_LEVELS:
        certainty = "moderate" if evidence_ids else "low"
      # Members go through associations, not qualifiers. Qualifiers travel in the
      # anchor the writer must copy verbatim, and a cluster can have a hundred.
      member_curies = {gene_curies[m] for m in members if m in gene_curies}
      delta.add(evidence_state.Claim(
          id=evidence_state.claim_id(source_request_id, f"cluster-{index}"),
          text=text,
          certainty=certainty,
          association_ids=[a.id for a in state.associations.values()
                           if a.object == term_curie and a.subject in member_curies],
          evidence_ids=evidence_ids,
          request_id=source_request_id,
          qualifiers={"term": term_curie,
                      "has_contradiction": any(
                          s == evidence_state.STANCE_CONTRADICTS
                          for s in stance_by_pmid.values())}))

    for gap_index, description in enumerate(record.get("gaps") or []):
      if not isinstance(description, str) or not description.strip():
        continue
      delta.add(evidence_state.Gap(
          id=evidence_state.gap_id(source_request_id, f"cluster-{index}-{gap_index}"),
          description=description.strip(),
          request_type=evidence_state.REQUEST_INTERACTION,
          payload={"term": term_curie},
          raised_at_version=state.version))
  return delta


def _ingest_gap_resolution(state, source_request_id, gap, packet, artifact):
  """Evidence, claim and follow-up gaps from one gap-resolution round.

  The gap is always marked as targeted so a question retrieval could not answer
  is not pursued again, and is marked resolved only when the artifact says the
  supplied publications settle it.
  """
  delta = evidence_state.StateDelta(note=f"gap resolution for {gap.id}")
  by_pmid = {}
  for publication in (packet if isinstance(packet, (list, tuple)) else []):
    if isinstance(publication, dict):
      by_pmid[str(publication.get("PMID", "")).strip()] = publication
  # Resolved only on a supplied publication cited in a sentence: an answer that
  # says "resolved" and cites nothing (C.resolved_without_evidence, kept under
  # the keep policy) would otherwise close the question in S.
  resolved = (isinstance(artifact, dict) and bool(artifact.get("resolved"))
              and any(pmid in by_pmid
                      for pmid in _admitted_pmids("Gap_Resolution", artifact)[0]))
  delta.add(evidence_state.revised_gap(
      gap, targeted_at_iteration=state.iteration, resolved=resolved))

  if not isinstance(artifact, dict):
    return delta

  stance_by_pmid = {}
  for entry in artifact.get("evidence_assessment") or []:
    if not isinstance(entry, dict):
      continue
    for pmid in extract_pmids_from_citations([entry.get("pmid", "")]):
      stance = str(entry.get("stance", "")).strip().lower()
      if stance in evidence_state.STANCES:
        stance_by_pmid[pmid] = stance

  evidence_ids = []
  for pmid in _admitted_pmids("Gap_Resolution", artifact)[0]:
    publication = by_pmid.get(pmid)
    if publication is None:
      continue
    record = evidence_state.accepted_evidence(
        publication, source_request_id,
        stance=stance_by_pmid.get(pmid, evidence_state.STANCE_SUPPORTS),
        retrieved_from=publication.get("Source", ""))
    if record is not None:
      delta.add(record)
      evidence_ids.append(record.id)

  text = str(artifact.get("resolution", "")).strip()
  if text:
    certainty = str(artifact.get("certainty", "")).strip().lower()
    if certainty not in evidence_state.CERTAINTY_LEVELS:
      certainty = "moderate" if evidence_ids else "low"
    delta.add(evidence_state.Claim(
        id=evidence_state.claim_id(source_request_id, 0),
        text=text,
        certainty=certainty,
        evidence_ids=evidence_ids,
        request_id=source_request_id,
        qualifiers={"resolves_gap": gap.id, "resolved": resolved,
                    **{k: v for k, v in gap.payload.items()
                       if k in ("term", "protein", "evidence_request")},
                    "has_contradiction": any(
                        s == evidence_state.STANCE_CONTRADICTS
                        for s in stance_by_pmid.values())}))

  # A partial answer raises its own follow-up questions.
  for index, description in enumerate(artifact.get("gaps") or []):
    if not isinstance(description, str) or not description.strip():
      continue
    delta.add(evidence_state.Gap(
        id=evidence_state.gap_id(source_request_id, index),
        description=description.strip(),
        request_type=gap.request_type,
        payload=dict(gap.payload),
        raised_at_version=state.version))
  return delta


def _request_anchors(state, gap):
  """What the state knows about the entity a request was raised against.

  A gap description is prose, but the gap itself carries the term or protein it
  came from, and S holds that entity's label and the genes typed as associated
  with it. Those are the anchors the query ladder falls back on when the
  literature does not phrase the question the way the agent phrased it.
  """
  curie = gap.payload.get("term") or gap.payload.get("protein") or ""
  if not curie:
    return "", []

  anchor = state.entity(curie)
  label = anchor.label if anchor is not None else ""
  symbols = []
  # A protein request is anchored on the protein itself first, then on whatever
  # the state types as associated with it.
  if anchor is not None and anchor.category == evidence_state.CATEGORY_GENE:
    symbols.append(anchor.label)
  symbols.extend(entity.label for entity in state.genes_for_term(curie))

  seen, unique = set(), []
  for symbol in symbols:
    if symbol and symbol not in seen:
      seen.add(symbol)
      unique.append(symbol)
  return label, unique


def _search_gap(state, gap, disease_name, query_agent, reasoning_agent, gate_log,
                on_gate_failure, gate_config, skip_empty=False):
  """One Search-Reasoning round on one gap. Returns its report section, or "".

  ``skip_empty`` spends no model call on an empty packet: an evidence request
  exists to find publications, so with none there is nothing to interpret, and the
  gap is recorded as searched rather than answered from the model's memory.
  """
  from agents.utils.planning_utils import (
      retrieve_evidence_packet, PACKET_RELEVANCE_THRESHOLD, PACKET_SCORE_CAP)

  print(f"   --| {gap.description[:90]}")
  source_request_id = evidence_state.request_id(gap.request_type, gap.id)
  anchor_label, gene_symbols = _request_anchors(state, gap)
  packet, retained, sources, retrieval, candidates = retrieve_evidence_packet(
      gap.description, disease_name, query_agent,
      gene_symbols=gene_symbols, anchor_label=anchor_label)
  if retrieval.get("tier"):
    print(f"      retrieved at rung {retrieval['rungs_probed']}"
          f"/{retrieval['ladder_depth']} [{retrieval['tier']}]: "
          f"{retrieval['query'][:100]}")
  else:
    print(f"      no rung of the {retrieval['ladder_depth']}-step query "
          f"ladder returned a candidate")

  request = {"type": gap.request_type, "disease": disease_name,
             "question": gap.description, "iteration": state.iteration}
  packet_report = gate.evaluate(
      gate.SEARCH, "Gap_Retrieval", packet,
      {"request": request, "tau": PACKET_RELEVANCE_THRESHOLD,
       "f_max": PACKET_SCORE_CAP, "retained_count": retained,
       "sources": sources, "retrieval": retrieval,
       "attrition": retrieval.get("attrition")},
      gate_config)
  gate_log.record(packet_report, attempt=0, accepted=packet_report.passed,
                  artifact_id=gate_log.new_artifact_id(
                      gate.SEARCH, "Gap_Retrieval", gap.id),
                  gap_id=gap.id, iteration=state.iteration, sources=sources,
                  retrieval=retrieval,
                  attrition=retrieval.get("attrition"))
  if not packet_report.passed:
    print(f"      {packet_report.summary()}")

  request_delta = evidence_state.StateDelta(note="gap request").add(
      evidence_state.Request(
          id=source_request_id, type=gap.request_type, disease=disease_name,
          payload={"question": gap.description, **gap.payload,
                   "queries": list(retrieval.get("issued") or [])},
          iteration=state.iteration))
  state.apply(_ingest_candidates(request_delta, source_request_id, candidates))

  if skip_empty and not packet:
    state.apply(evidence_state.StateDelta(note="evidence request found nothing").add(
        evidence_state.revised_gap(
            gap, targeted_at_iteration=state.iteration, resolved=False)))
    return ""

  artifact, gap_report = _gated(
      reasoning_agent, gate.REASONING, "Gap_Resolution",
      {"disease_name": disease_name, "gap_description": gap.description,
       "gap_context": gap.payload.get("term") or gap.payload.get("protein", ""),
       "publications": packet},
      {"packet": packet, "request": request,
       "gap_checks": _gap_checks(state, [anchor_label] if anchor_label else [],
                                 _symbol_vocabulary(query_agent), exclude=[gap.id])},
      gate_log, config=gate_config, on_failure=on_gate_failure, subject=gap.id)

  state.apply(_ingest_gap_resolution(
      state, source_request_id, gap, packet, artifact))
  _audit_claim(state, evidence_state.claim_id(source_request_id, 0),
               "Gap_Resolution", artifact, _error_codes(gap_report))

  if isinstance(artifact, dict) and str(artifact.get("resolution", "")).strip():
    # As written: the gate checked this text, so R carries the citations it
    # placed and no others.
    body = str(artifact["resolution"]).strip()
    held = state.gaps.get(gap.id)
    status = ("Resolved" if held is not None and held.resolved
              else "Partially addressed" if artifact.get("citations")
              else "Not addressed by the retrieved literature")
    return (f"### {gap.description}\n\n*{status}.* "
            + _anchored(state, evidence_state.claim_id(source_request_id, 0),
                        body) + "\n")
  return ""


def _evidence_request_gaps(state, disease_name, budget, unanalysed=()):
  """Open a search for each protein the state holds no publication for.

  A protein with no publication is a finding no writer can repair, since all it
  could do is misattribute a paper or leave the protein out. What can answer it is
  retrieval, so linkage's finding becomes a request rather than a rejection. Most
  significant first, within a declared budget, and the count that did not fit is
  recorded in S*. R1 raised 199 gaps on these proteins and searched none.
  """
  eligible = {}
  for claim in state.claims.values():
    if claim.qualifiers.get("evidence_status") == evidence_state.EVIDENCE_NO_PUBLICATION:
      curie = claim.qualifiers.get("protein")
      if curie:
        eligible[curie] = True
  for curie in unanalysed:
    eligible[curie] = True

  def _rank(curie):
    entity = state.entity(curie)
    try:
      return float((entity.attributes or {}).get("pval_str", "")) if entity else float("inf")
    except (TypeError, ValueError):
      return float("inf")

  ranked = sorted(eligible, key=_rank)
  chosen = ranked[:budget]
  state.attributes["evidence_requests"] = {
      "eligible": len(ranked), "issued": len(chosen), "budget": budget}
  gaps, delta = [], evidence_state.StateDelta(note="evidence requests")
  for curie in chosen:
    entity = state.entity(curie)
    label = entity.label if entity is not None else curie
    gap = evidence_state.Gap(
        id=evidence_state.gap_id(
            evidence_state.request_id(evidence_state.REQUEST_TARGET_DRUG,
                                      f"evidence-{curie}"), 0),
        description=f"What do publications establish about {label} in {disease_name}?",
        request_type=evidence_state.REQUEST_TARGET_DRUG,
        payload={"protein": curie, "evidence_request": True},
        raised_at_version=state.version)
    delta.add(gap)
    gaps.append(gap)
  state.apply(delta)
  return gaps


def _gap_findings(report, where=None):
  """``[(code, detail)]`` for the findings of a report that retrieval can answer,
  for one record if ``where``. Read from every violation, warnings included: a
  gap the gate read as declaring evidence open (``L.gap_declared``) is one."""
  if report is None:
    return []
  return [(v.code, dict(v.detail)) for v in report.violations
          if v.code in GATE_GAP_CODES
          and (where is None or v.detail.get("where", "") == where)]


def _from_gate(gap):
  return str((gap.payload or {}).get("source", "")).startswith("gate:")


def _raise_gate_gaps(state, disease_name, findings):
  """Turn the gate's evidence findings into gaps the loop searches first.

  ``findings`` are dicts with ``kind`` (protein, term or cluster), ``curie``,
  ``label``, ``code``, ``detail`` and, for a cluster, ``members``.

  * ``L.packet_unused``: the subject was handed publications and cited none of
    them, after its revision. A new request is opened about the subject itself
    (the template the evidence requests use), because the publications it had do
    not bear on it.
  * ``L.gap_declared``: the artifact itself declared what its publications leave
    open, in a gap naming the subject. That gap is already in S; it is marked as
    the gate's, which puts it ahead in the queue, rather than asked twice.

  One gate request per subject, ever: a subject the gate has already sent to
  retrieval, or that an evidence request covers, is not sent again. Returns the
  gaps opened or promoted.
  """
  delta = evidence_state.StateDelta(note="gate findings routed to retrieval")
  touched = []
  sent = {(g.payload.get("gate_subject"))
          for g in state.gaps.values() if _from_gate(g)}
  requested = {g.payload.get("protein") for g in state.gaps.values()
               if g.payload.get("evidence_request")}
  for finding in findings:
    kind, curie = finding.get("kind"), finding.get("curie")
    code, detail = finding.get("code"), finding.get("detail") or {}
    if not curie:
      continue
    subject = f"{kind}:{curie}" + (
        ":" + "-".join(finding.get("members") or ()) if kind == "cluster" else "")
    if subject in sent or (kind == "protein" and curie in requested):
      continue
    if code == "L.gap_declared":
      declared = str(detail.get("gap", "")).strip()
      match = next((g for g in state.gaps.values()
                    if not g.resolved and not _from_gate(g)
                    and g.description.strip()[:200] == declared), None)
      if match is None:
        continue
      gap = evidence_state.Gap(
          id=match.id, description=match.description,
          request_type=match.request_type,
          payload=dict(match.payload, source=f"gate:{code}", gate_subject=subject),
          raised_at_version=match.raised_at_version, resolved=match.resolved,
          targeted_at_iteration=match.targeted_at_iteration)
    else:
      label = finding.get("label") or curie
      if kind == "cluster":
        members = list(finding.get("members") or ())
        label = "the cluster of " + (", ".join(members[:-1]) + " and " + members[-1]
                                     if len(members) > 1 else "".join(members))
      request_type = {"protein": evidence_state.REQUEST_TARGET_DRUG,
                      "term": evidence_state.REQUEST_PATHWAY,
                      "cluster": evidence_state.REQUEST_INTERACTION}[kind]
      payload = {"protein": curie} if kind == "protein" else {"term": curie}
      if kind == "cluster":
        payload["proteins"] = list(finding.get("members") or ())
      payload.update(source=f"gate:{code}", gate_subject=subject,
                     evidence_request=True)
      gap = evidence_state.Gap(
          id=evidence_state.gap_id(
              evidence_state.request_id(request_type, f"gate-{subject}"), 0),
          description=f"What do publications establish about {label} in {disease_name}?",
          request_type=request_type, payload=payload,
          raised_at_version=state.version)
    delta.add(gap)
    touched.append(gap)
    sent.add(subject)
  if touched:
    state.apply(delta)
  return touched


def _prioritised(gaps):
  """The gate's requests first, then the model's, each in the order raised."""
  return sorted(gaps, key=lambda g: 0 if _from_gate(g) else 1)


def _packet_publications(state):
  """Distinct publications already available to Reasoning, including uncited packet items."""
  return ({c.publication_id for c in state.candidates.values() if c.retained and c.publication_id}
          | {e.publication_id for e in state.evidence.values() if e.publication_id})


def _run_search_reasoning_iterations(state, disease_name, query_agent,
                                     reasoning_agent, gate_log,
                                     max_iterations=DEFAULT_MAX_ITERATIONS,
                                     max_requests_per_iteration=4,
                                     on_gate_failure="keep",
                                     gate_config=None,
                                     evidence_requests=0,
                                     unanalysed=()):
  """The iterative Search-Reasoning loop.

  At iteration t the open gaps no round has been spent on become the structured
  requests Q^(t). Each is searched with the same relevance function the pathway
  ranking uses, its packet is gated, interpreted against S^(t), and merged as
  dS^(t). The loop ends when no critical request remains, when an iteration
  brings no publication new to S, or when the iteration budget is exhausted --
  whichever comes first; ``state.attributes["search_loop"]`` records which, and
  what each iteration searched and added. The gate's requests
  (``_raise_gate_gaps``) are taken before the model's, and like the evidence
  requests spend no model call on an empty packet.

  ``evidence_requests`` runs first, only where the arm enforces linkage: a run
  that does not enforce L does not act on what L finds. It has its own budget so
  that it takes no slot from the questions the model raised.

  Returns the markdown for a follow-up report section, or "" when no round ran.
  """
  sections = []
  enforced = (gate_config or gate.DEFAULT_CONFIG).enforced
  if evidence_requests and "L" in enforced:
    requests = _evidence_request_gaps(state, disease_name, evidence_requests,
                                      unanalysed=unanalysed)
    print(f"-| Evidence requests: {len(requests)} protein(s) with no publication")
    for gap in requests:
      section = _search_gap(state, gap, disease_name, query_agent, reasoning_agent,
                            gate_log, on_gate_failure, gate_config, skip_empty=True)
      if section:
        sections.append(section)

  rounds, stopped = [], "iteration_budget"
  while state.iteration < max_iterations:
    critical = _prioritised(state.critical_gaps())[:max_requests_per_iteration]
    if not critical:
      stopped = "no_critical_request"
      print(f"-| Search-Reasoning loop terminated after iteration "
            f"{state.iteration}: no critical request remains")
      break

    state.iteration += 1
    from_gate = sum(1 for gap in critical if _from_gate(gap))
    print(f"-| Search-Reasoning iteration {state.iteration}: "
          f"{len(critical)} unresolved question(s), {from_gate} from the gate")

    prior_publications = _packet_publications(state)
    for gap in critical:
      section = _search_gap(state, gap, disease_name, query_agent, reasoning_agent,
                            gate_log, on_gate_failure, gate_config,
                            skip_empty=bool(gap.payload.get("evidence_request")))
      if section:
        sections.append(section)
    added = len(_packet_publications(state) - prior_publications)
    rounds.append({"iteration": state.iteration, "requests": len(critical),
                   "from_gate": from_gate, "publications_added": added})
    if not added:
      stopped = "no_new_evidence"
      print(f"-| Search-Reasoning loop terminated after iteration "
            f"{state.iteration}: it brought no publication new to S")
      break
  state.attributes["search_loop"] = {
      "max_iterations": max_iterations,
      "max_requests_per_iteration": max_requests_per_iteration,
      "iterations_run": state.iteration, "stopped": stopped, "rounds": rounds,
      "open_gaps": len(state.open_gaps()),
      "gate_requests": sum(1 for g in state.gaps.values() if _from_gate(g))}

  if not sections:
    return ""
  return ("\n\n## Follow-up on Unresolved Questions\n\n"
          "The questions below were raised during the analysis above and were "
          "investigated in a further round of targeted literature retrieval.\n\n"
          + "\n".join(sections))


def _ingest_interactions(state, ppi_data, gene_curies):
  """Protein association records, typed functional or physical."""
  delta = evidence_state.StateDelta(note="protein association evidence")
  if ppi_data is None or getattr(ppi_data, "empty", True):
    return delta
  for row in ppi_data.itertuples(index=False):
    subject = gene_curies.get(str(row.protein1).strip())
    obj = gene_curies.get(str(row.protein2).strip())
    if not subject or not obj:
      continue
    record = evidence_state.interaction_record(
        subject, obj, row.score, getattr(row, "ppi", ""))
    delta.add(record, evidence_state.interaction_association(record))
  return delta


def _ingest_drug_targets(state, max_workers=4):
  """Clinical drug candidates for every gene the enrichment kept.

  Deterministic retrieval, like the interaction layer: nothing an agent decides
  enters here, so this is evidence ingestion rather than a gated artifact. What
  it adds to S is a drug layer with a direction and a clinical stage on every
  edge, plus the indications each drug is studied or approved for -- which are
  usually other diseases, and therefore the material a repurposing question is
  made of.

  Before this, the interface rendered drug nodes that S did not hold: the
  category label came from a keyword match over the protein's description and
  the specific drugs came from a live API call inside the renderer. Neither had
  a provenance the gate could check, and neither survived into S at all.

  The queries are recorded on a Request so a later pass can re-ask exactly
  them rather than rebuild the list and miss the corpus entries it meant.
  """
  from concurrent.futures import ThreadPoolExecutor

  delta = evidence_state.StateDelta(note="Open Targets drug candidates")
  ensembl_by_curie = {}
  for entity in state.genes():
    prefix, _, local = entity.curie.partition(":")
    if prefix == "ENSEMBL" and local.startswith("ENSG"):
      ensembl_by_curie[entity.curie] = local
  if not ensembl_by_curie:
    return delta

  ordered = sorted(ensembl_by_curie.items())
  # Concurrent because these are independent lookups against one endpoint and a
  # thousand-gene state would otherwise spend twenty minutes waiting. Modest,
  # because a top-up that gets itself rate-limited leaves holes the cache
  # deliberately does not fill.
  with ThreadPoolExecutor(max_workers=max_workers) as pool:
    answers = list(pool.map(
        lambda item: query_utils.query_target_drug_candidates(item[1]), ordered))

  with_candidates = 0
  for (curie, _), rows in zip(ordered, answers):
    if not rows:
      continue
    with_candidates += 1
    delta.add(*evidence_state.drug_target_records(rows, curie))

  request = evidence_state.Request(
      id=evidence_state.request_id(evidence_state.REQUEST_TARGET_DRUG,
                                   state.disease_curie or state.disease),
      type=evidence_state.REQUEST_TARGET_DRUG,
      disease=state.disease,
      payload={"source": "OpenTargets/drugAndClinicalCandidates",
               "queries": [ensembl for _, ensembl in ordered],
               "genes_queried": len(ordered),
               "genes_with_candidates": with_candidates})
  delta.add(request)
  print(f"  --| Drug layer: {with_candidates}/{len(ordered)} genes have clinical "
        f"candidates, {len(delta.drug_targets)} drug-target edges")
  return delta


def _ingest_protein_functions(state, function_records, gene_curies, source=DEFAULT_FUNCTIONS_SOURCE):
  """Per-protein function records, keeping species and citations attached."""
  delta = evidence_state.StateDelta(note="protein function records")
  for symbol, record in (function_records or {}).items():
    curie = gene_curies.get(str(symbol).strip())
    if not curie or not isinstance(record, dict):
      continue
    delta.add(evidence_state.ProteinFunctionRecord(
        id=evidence_state.function_record_id(curie),
        entity_curie=curie,
        description=record.get("functions", ""),
        organism=record.get("organism", ""),
        condition=record.get("condition", ""),
        publication_ids=[evidence_state.publication_curie(p)
                         for p in record.get("publication_ids", [])],
        source=source))
  return delta


def _prepare_generation(cache_dir, resume, identity, gate_log, journal):
  """Decide whether this run continues an earlier one, and leave the directory saying so.

  Returns ``(checkpoint, note)``; the checkpoint is None when the run starts
  from the beginning, and the note is folded into ``gate_stats.json`` so the
  artifact records which generation produced it.

  A resume is refused, loudly, whenever it would not reproduce one run: a
  different pipeline source, different inputs, a different plan, or logs that no
  longer reach the point the checkpoint was taken at. Refusing costs the hours
  the earlier run had spent. Not refusing costs a S* assembled out of two runs,
  which nothing downstream can detect and every number afterwards inherits.

  When a run does start over, the previous generation is moved aside rather than
  written over: the three JSONL logs are append-only, so left in place they
  would take a second run's entries with nothing marking the seam between them.
  """
  entry = checkpoint.load(cache_dir)
  note = {"resumed_at": None, "rewound_log_lines": {}, "discarded_calls": 0,
          "superseded": None}

  def _start_over(reason):
    moved = checkpoint.rotate(cache_dir)
    if moved is not None:
      note["superseded"] = moved.name
      print(f"-| starting a new generation ({reason}); the previous one is in "
            f"{moved.name}/ rather than overwritten")
    return None, note

  if not resume:
    if entry is not None and not entry.get("complete"):
      stage = (entry.get("done") or ["the start"])[-1]
      print(f"-| this directory holds an unfinished run (stopped after "
            f"{stage}); --resume would continue it")
    return _start_over("--resume not given")

  ok, reason = checkpoint.usable(entry, identity)
  if not ok:
    return _start_over(reason)

  stage = (entry.get("done") or ["the start"])[-1]
  # The artifact logs are cut back to the checkpoint first, so what they hold
  # and what S holds describe the same sections. Anything the dead run gated or
  # journalled after its last checkpoint is dropped here rather than being
  # counted twice once this run redoes it.
  dropped = checkpoint.rewind_logs(cache_dir, entry.get("logs"))
  discarded = checkpoint.mark_resume(cache_dir, stage, entry.get("logs"))
  # Both append-only artifact records are read back, so anything computed from
  # them covers the whole run rather than the part after the resume.
  restored = gate_log.restore()
  journalled = journal.restore()
  note.update(resumed_at=stage, rewound_log_lines=dropped,
              discarded_calls=discarded)
  print(f"-| resuming after {stage}: {restored} gate verdict(s) and "
        f"{journalled} journal entr(ies) restored")
  if dropped:
    print(f"   --| dropped past the checkpoint: "
          + ", ".join(f"{n} line(s) of {f}" for f, n in sorted(dropped.items())))
  if discarded:
    print(f"   --| {discarded} model call(s) were made after the checkpoint and "
          f"are discarded; they stay in the usage log, marked, because they "
          f"were paid for")
  return entry, note


# The pathway sections R writes: run() analyses the first PATHWAY_SECTIONS rows of
# top_pathways, and the curation reads their membership from the same rows.
PATHWAY_SECTIONS = 12


def _curate_workspace(workspace_agent, result_dir, cache_dir, csv_file, disease_name,
                      input_protein_list, protein_records, top_pathways):
  """Step 9: the mechanism layer of the workspace, read from R by WorkspaceAgent.

  Runs after S* and R are written and the checkpoint is marked complete, so a
  curation that fails its gate, or a model that is unavailable, never costs the run
  what it already made. Writes ``<stem>.curation.json`` beside R, which
  ``workspace/build_data.py`` applies to the workspace of this run folder when the
  gate passed and R's SHA-256 still matches, and ``cache/curation_status.json``.

  The curation has its own gate (``workspace/curate_v1.py``), not ``agents/gate``:
  it checks a reading of R against R's own sentences, and its verdicts are kept in
  the curation itself. Prompts and answers are cached in
  ``cache/workspace_curation/``, so running this again on the same R makes no
  model call.
  """
  from agents.WorkspaceAgent import curate_run

  print("-| Workspace curation (WorkspaceAgent): the mechanism layer, read from R")
  analysed = top_pathways.head(PATHWAY_SECTIONS).to_dict(orient="records")
  return curate_run(
      workspace_agent, result_dir, disease_names.stem(csv_file), cache_dir=cache_dir,
      disease_id=disease_names.folder(csv_file), disease_name=disease_name,
      protein_records=protein_records, proteins=input_protein_list,
      pathway_rows=[{"native": row.get("native"), "intersections": row.get("intersections")}
                    for row in analysed],
      log=lambda message: print(f"   --| {message}"))


def _polish_final_report(state, draft, writer, gate_log, references=None,
                         cache_dir=None, notes=None, supporting_evidence=None):
  """Admit the polished document before freezing S*, keeping R's replay separate."""
  import json
  journal = synthesis_replay.SynthesisJournal()
  # Table 2 is deterministic enrichment evidence too. Admit it with its original
  # type, so R2 can preserve it without calling a supporting term a ranked pathway.
  if supporting_evidence is not None and not supporting_evidence.empty:
    genes = {g.attributes.get("symbol") or g.label: g.curie for g in state.genes()}
    state.apply(_ingest_enrichment(state, supporting_evidence, genes))

  def produce(source, context, index):
    snapshot = {"disease": state.disease, "version": state.version,
                "claims": [{"id": cid, "text": state.claims[cid].text,
                            "publications": [state.evidence[eid].pmid
                                             for eid in state.claims[cid].evidence_ids
                                             if eid in state.evidence], **metadata}
                           for cid, metadata in context["claims"].items()],
                "publications": [{"pmid": e.pmid, "title": e.title, "stance": e.stance}
                                 for e in state.evidence.values()
                                 if e.pmid in context["required_publications"]],
                "allowed_publications": context["expected_publications"],
                "allowed_terms": context["expected_terms"]}
    return _gated(
        writer, gate.SYNTHESIS, "Finalize_Report",
        {"report_draft": source, "citation_placement": True,
         "final_state_context": snapshot}, context, gate_log,
        config=gate.DEFAULT_CONFIG, on_failure="drop", subject=f"r2:{index}",
        records=lambda raw: {"r2": final_report.gate_text(raw)},
        journal=journal, journal_role=synthesis_replay.APPEND)[0]

  try:
    return final_report.polish(state, draft, produce, references=references,
                               model=writer.model_name, notes=notes)
  finally:
    if cache_dir:
      # A per-attempt input snapshot, not an append-only log or the legacy R journal.
      with open(f"{cache_dir}/report_r2_inputs.json", "w") as handle:
        json.dump(journal.entries, handle, indent=2, default=str)


def run(input_protein_list, disease_name, N_control, N_case, level, result_dir, cache_dir, img_dir, planning_agent, reasoning_agent, query_agent, writting_agent, on_gate_failure="keep", protein_records=None, max_iterations=DEFAULT_MAX_ITERATIONS, max_requests_per_iteration=4, invariants="VLC", drug_context_mode=drug_context.MODE_REQUIRED, resume=False, csv_file=None, evidence_requests=DEFAULT_EVIDENCE_REQUESTS, workspace_agent=None):
  total_protein_count = len(input_protein_list)
  if not csv_file:
    # The v1 report and S*'s phenotype are named after the input CSV. That name
    # used to be read from a global only this file's own __main__ sets, so any
    # other caller (scalability_analysis.py) got through every paid model call
    # and then died on the report filename, one line before S* is saved.
    raise ValueError("run() needs csv_file: the input CSV this run is about")
  # Before anything is moved aside: starting over rotates the S* and logs of a
  # run already in this folder, which in a designated generation is its record.
  checkpoint.refuse_designated(os.path.dirname(os.path.abspath(result_dir)))

  report_draft = ""
  # G1: which of V_k, L_k, C_k this run enforces. The unenforced ones still run
  # and are still logged as warnings, so the log of any arm remains readable as
  # the detection outcome of every arm.
  gate_config = gate.config_for_invariants(invariants)
  gate_log = gate.GateLog(f"{cache_dir}/gate_log.jsonl", arm=gate_config.arm)
  # Every model call this run makes appends its token counts here (counts only,
  # no text), so the run's cost is measured rather than estimated.
  os.environ["BIOINSIGHT_USAGE_LOG"] = f"{cache_dir}/llm_usage.jsonl"
  # What the narrative projector was handed, so R can be re-projected from a
  # frozen input with a different model (the projector-capability arm) without
  # re-running retrieval, ranking or reasoning.
  journal = synthesis_replay.SynthesisJournal(
      f"{cache_dir}/synthesis_journal.jsonl")

  ranked_significant_pubmed_df, top_pathways, supporting_evidence = planning_agent.act(input_protein_list, disease_name, query_agent=query_agent)
  
  top_pathways.to_csv(f"{cache_dir}/top_pathways.csv", index=False)
  ranked_significant_pubmed_df.to_csv(f"{cache_dir}/ranked_significant_pubmed_df.csv", index=False)
  if supporting_evidence is not None and not supporting_evidence.empty:
    supporting_evidence.to_csv(f"{cache_dir}/supporting_evidence.csv", index=False)

  # S^(0): the disease and its candidate proteins, then the enrichment terms and
  # typed gene-term associations. Genes carry the Ensembl identifier g:Profiler
  # resolved rather than a bare symbol.
  ensembl_by_symbol = getattr(planning_agent, "ensembl_by_symbol", {}) or {}
  gene_curies = {str(symbol).strip():
                 evidence_state.gene_curie(symbol, ensembl_by_symbol.get(str(symbol).strip()))
                 for symbol in input_protein_list}

  # Which generation this is. A checkpoint may only be resumed onto by a run
  # with the same inputs, the same pipeline source, and the same plan -- the
  # ranking together with the literature its packets carry. A resume that
  # differs in any of the three would build one S* out of two runs.
  identity = {
      "inputs": checkpoint.inputs_fingerprint(
          disease_name, input_protein_list, gate_config.arm, drug_context_mode,
          max_iterations, max_requests_per_iteration, level, N_control, N_case,
          model=planning_agent.model_name, evidence_requests=evidence_requests),
      "pipeline": checkpoint.pipeline_fingerprint(),
      "plan": checkpoint.plan_fingerprint(top_pathways),
  }
  functions_source = getattr(query_agent, "functions_source", DEFAULT_FUNCTIONS_SOURCE)
  if getattr(query_agent, "functions_sha256", None):
    identity["protein_functions"] = query_agent.functions_sha256
  resumed, generation_note = _prepare_generation(
      cache_dir, resume, identity, gate_log, journal)
  if resumed is not None and resumed.get("complete"):
    print(f"-| {disease_name}: already finished by an identical run; nothing "
          f"to redo. Run without --resume to rebuild it.")
    # S* and R are done; the curation is not part of the checkpoint, so a run
    # stopped during it, or one made with --curation off, gets it here.
    if workspace_agent is not None:
      _curate_workspace(workspace_agent, result_dir, cache_dir, csv_file, disease_name,
                        input_protein_list, protein_records, top_pathways)
    return
  done = list((resumed or {}).get("done") or [])
  resume_stage = done[-1] if done else "the start"

  def _save_checkpoint(marker, complete=False, extras=None):
    """One atomic write holding S, the draft, and how far this run got.

    Taken after the work it covers is in S *and* in the logs, so the line
    counts it records are the ones a resume must rewind to.
    """
    if marker not in done:
      done.append(marker)
    checkpoint.save(cache_dir, state, report_draft, done, identity,
                    extras=extras, complete=complete)

  if resumed:
    # S and the draft come back from the checkpoint, and the block below is
    # skipped whole. Its search-stage verdicts are already in the gate log and
    # its seed revision is already in the journal; redoing any of it would put
    # that work in the record twice.
    state = evidence_state.EvidenceState.from_dict(resumed["state"])
    report_draft = resumed.get("draft") or ""
    # The seam is recorded in S itself, so a state that was resumed onto says
    # so rather than leaving it to be read off file timestamps.
    state.history.append({"version": state.version,
                          "iteration": state.iteration, "counts": {},
                          "note": f"resumed after {resume_stage}"})
    print(f"  --| Evidence state S restored at version {state.version}: "
          f"{state.summary()}")
  else:
    state = evidence_state.initial_state(
        disease_name, input_protein_list, ensembl_by_symbol,
        protein_records=protein_records,
        attributes={"phenotype": disease_names.phenotype(csv_file),
                  "input_csv": os.path.basename(str(csv_file)),
                  "n_control": N_control, "n_case": N_case,
                    "significance_level": level,
                    "n_proteins": total_protein_count,
                    "n_enriched_terms": len(ranked_significant_pubmed_df),
                    "max_iterations": max_iterations,
                    "max_requests_per_iteration": max_requests_per_iteration})
    state.apply(_ingest_enrichment(state, top_pathways, gene_curies))
    # The drug layer enters S before any projection runs, so both projections read
    # it from the same place and the gate can tell a rendered drug edge from an
    # invented one.
    state.apply(_ingest_drug_targets(state))
    print(f"  --| Evidence state S^(0): {state.summary()}")

    # Search stage: every evidence packet B_q must be well formed, thresholded and
    # ordered before the Reasoning Agent is allowed to interpret it. The gate
    # checks the packet against the same bounds the scorer applied.
    from agents.utils.planning_utils import (
        PACKET_RELEVANCE_THRESHOLD, PACKET_SCORE_CAP)
    for _, pathway_row in top_pathways.iterrows():
      packet_report = gate.evaluate(
          gate.SEARCH, "Literature_Retrieval",
          pathway_row["validated_publications"],
          {"request": {"type": "pathway", "disease": disease_name,
                       "pathway": pathway_row["name"], "term_id": pathway_row["native"]},
           "tau": PACKET_RELEVANCE_THRESHOLD, "f_max": PACKET_SCORE_CAP,
           "retained_count": pathway_row.get("num_publications"),
           "sources": pathway_row.get("retrieval_sources"),
           "attrition": pathway_row.get("retrieval_attrition")},
          gate_config)
      gate_log.record(packet_report, attempt=0, accepted=packet_report.passed,
                      artifact_id=gate_log.new_artifact_id(
                          gate.SEARCH, "Literature_Retrieval",
                          pathway_row["native"]),
                      term_id=pathway_row["native"],
                      sources=pathway_row.get("retrieval_sources"),
                      attrition=pathway_row.get("retrieval_attrition"))
      if not packet_report.passed:
        print(f"  --| {packet_report.summary()} for {pathway_row['native']}")

    #########################
    # Pathway Section Overview
    #########################

    print("-| Pathway Overview")
    # Gated like every other model-written section. Its text becomes the source
    # the seed revision is held to, so anything it added unchecked would not
    # merely pass -- the revision would be required to keep it.
    overview_rows = top_pathways.to_dict(orient="records")
    pathway_overview, _ = _gated(
        reasoning_agent, gate.SYNTHESIS, "Pathway_Section_Overview",
        {"pathway_infos": overview_rows, "disease_name": disease_name},
        _pathway_overview_context(overview_rows, input_protein_list, disease_name),
        gate_log, config=gate_config, on_failure=on_gate_failure,
        subject="pathway_overview")
    report_draft += "## Overview of the Enriched Pathways\n\n"
    report_draft += pathway_overview or ""
    with open(f"{cache_dir}/pathway_overview.md", "w") as f:
      f.write(report_draft)
  
    pathway_overview_tbl = reasoning_agent.act("Pathway_Overview_Tbl", {"pathway_infos": top_pathways})
    report_draft += "\n\nTable 1: Top Enriched Pathways and Biological Processes (ranked)\n\n"
    report_draft += pathway_overview_tbl
    report_draft += "\n\n"

    # Supporting (non-pathway) evidence is reported separately, grouped by type,
    # rather than mixed into the pathway ranking.
    if supporting_evidence is not None and not supporting_evidence.empty:
      supporting_evidence_tbl = reasoning_agent.act("Supporting_Evidence_Tbl", {"evidence_infos": supporting_evidence})
      if supporting_evidence_tbl:
        report_draft += "Table 2: Supporting Molecular Evidence by Type (phenotype, expression, disease, regulatory, and Gene Ontology function/component associations)\n\n"
        report_draft += supporting_evidence_tbl
        report_draft += "\n\n"

    with open(f"{cache_dir}/pathway_overview_tbl.md", "w") as f:
      f.write(report_draft)
  
    report_draft += "\n\n## Enriched Pathways Analysis\n\n"
    report_draft += "In the following sections, we provide a detailed discussion of the top enriched pathways."

    report_draft, _ = _gated(
        writting_agent, gate.SYNTHESIS, "RevisionCoherence",
        {"report_draft": report_draft, "citation_placement": True},
        {"source_text": report_draft, "request": {"disease": disease_name},
         "placement_vocabulary": _state_symbols(state)},
        gate_log, config=gate_config, on_failure=on_gate_failure,
        subject="pathway_overview",
        journal=journal, journal_role=synthesis_replay.SEED)
    report_draft += "\n"

  # Everything up to here is one unit of work: the packet verdicts, the three
  # overview sections and the seed revision. Checkpointed together because a
  # resume cannot start inside them -- the gate log and the journal would then
  # hold half of a block the state does not have.
  if checkpoint.OVERVIEW not in done:
    _save_checkpoint(checkpoint.OVERVIEW)
  
  #########################
  #  Pathway Analysis
  #########################

  import itertools
  # Proteins whose function record holds no statement, so no writer is asked about
  # them. Kept across a resume in S, which is where the evidence requests read it.
  unanalysed_symbols = set(state.attributes.get("no_function_statement") or [])
  for index, row in itertools.islice(top_pathways.iterrows(), 0, min(PATHWAY_SECTIONS, len(top_pathways))):
    # A section already in S is not redone: its verdicts are in the gate
    # log and its prose is in the draft the checkpoint restored.
    section_marker = checkpoint.pathway_marker(row["native"])
    if section_marker in done:
      print(f"-| Pathway Analysis: {row['name']} -- already in S, resumed past")
      continue
    print(f"-| Pathway Analysis: {row['name']}")
    
    content = f"\n\n### {row['name']} ({row['native']}) \n\n"
    
    pathway_info = row["name"] + ": " + row["description"]
    pathway_publications = row["validated_publications"]
    
    pathway_request = {"type": "pathway", "disease": disease_name,
                       "pathway": row["name"], "term_id": row["native"]}
    pathway_request_id = evidence_state.request_id(
        evidence_state.REQUEST_PATHWAY, row["native"])
    term_curie = evidence_state.term_curie(row["native"])
    pathway_analysis, pathway_report = _gated(
        reasoning_agent, gate.REASONING, "Pathway_Analysis",
        {"disease_name": disease_name, "pathway_info": pathway_info, "publication_info": pathway_publications},
        {"packet": pathway_publications, "request": pathway_request,
         "gap_checks": _gap_checks(state, [row["name"], row["native"]],
                                   _symbol_vocabulary(query_agent))},
        gate_log, config=gate_config, on_failure=on_gate_failure, subject=row["native"])

    # Only what the artifact cites, and only what resolves against the packet,
    # is admitted to S. Uncited retrieved publications stay outside the state.
    state.apply(_ingest_reasoning(
        state, pathway_request_id, pathway_publications, pathway_analysis, term_curie))
    _audit_claim(state, evidence_state.claim_id(pathway_request_id, 0),
                 "Pathway_Analysis", pathway_analysis, _error_codes(pathway_report))
    _raise_gate_gaps(state, disease_name, [
        {"kind": "term", "curie": term_curie, "label": row["name"],
         "code": code, "detail": detail}
        for code, detail in _gap_findings(pathway_report)])

    if pathway_analysis is None:
        print(f"Warning: Pathway_Analysis returned None for pathway {row['name']}, skipping")
        # It reached the state and the gate log even though it produced no
        # prose, so it is marked done: redoing it would log it twice.
        _save_checkpoint(section_marker)
        continue
    if not isinstance(pathway_analysis, dict):
        print(f"Warning: Pathway_Analysis returned non-dict for pathway {row['name']}; wrapping raw text")
        pathway_analysis = {
            "description": str(pathway_analysis)[:500],
            "explanation": str(pathway_analysis),
            "citations": [],
        }
        
    pathway_analysis_content = (
      pathway_analysis.get("description", "")
      + "\n"
      + pathway_analysis.get("explanation", "")
    )
    # No citation is appended to it: R carries the text the gate checked, with
    # the citations the agent placed in it.
    # Anchored to the claim it renders, so R stays traceable to S* through the
    # coherence rewrite rather than becoming an unattributed block of prose.
    pathway_analysis_content = _anchored(
        state, evidence_state.claim_id(pathway_request_id, 0),
        pathway_analysis_content)
    pathway_analysis_content += "\n\n"
    
    content += pathway_analysis_content

    protein_list = row["intersections"]
    protein_list = [protein.strip() for protein in protein_list]
    print("   --| Protein Function Enrichment Analysis")
    print("     ---| PPI Analysis")
    protein_count, extracted_ppi_data, filename, web_url, ppi_summary = reasoning_agent.act("PPI_Analysis", {"proteins_list": protein_list, "disease_name": disease_name, "query_agent": query_agent, "img_dir": img_dir})
    # Interaction records enter S typed by their evidence channels, so a
    # functional association is never stored as a physical interaction. The
    # generated network figure is recorded on the term so the interface can
    # render it from the state.
    ppi_delta = _ingest_interactions(state, extracted_ppi_data, gene_curies)
    ppi_delta.add(evidence_state.revised_entity(
        state, term_curie, ppi_image=filename, ppi_web_url=web_url,
        ppi_protein_count=protein_count))
    state.apply(ppi_delta)

    # Every protein's function record enters S whether or not the Reasoning Agent
    # is asked about it. What the knowledge base holds is state; a protein the
    # cluster analysis already accounted for should not disappear from the
    # evidence base merely because it was not the subject of its own request.
    all_function_records = query_agent.act(
        "Function_Records", {"target_proteins": protein_list}) or {}
    state.apply(_ingest_protein_functions(state, all_function_records, gene_curies, functions_source))

    print("     ---| Cluster Function Analysis")
    cluster_base_context = {"ppi_summary": ppi_summary, "allowed_entities": protein_list,
                            "request": dict(pathway_request, type="interaction")}

    def _cluster_context(raw, name, records=all_function_records,
                         base=cluster_base_context):
      # Each cluster answers to its own members' publications, the same records its
      # prompt rendered. With no packet at all, L could not resolve a citation.
      groups = raw[0] if isinstance(raw, tuple) and raw and raw[0] else []
      members = {"-".join(group): group for group in groups}.get(name, [])
      return dict(base, packet=_cluster_publications(records, members),
                  gap_checks=_gap_checks(state, members, _symbol_vocabulary(query_agent)))

    def _cluster_records(raw):
      # Cluster_Function_Analysis returns (clusters, {cluster_name: record}).
      return (raw[1] if isinstance(raw, tuple) and len(raw) > 1
              and isinstance(raw[1], dict) else {})

    def _passing_clusters(raw, context_for=_cluster_context,
                          config=gate_config or gate.DEFAULT_CONFIG):
      kept = {name: record for name, record in _cluster_records(raw).items()
              if gate.evaluate(gate.REASONING, "Cluster_Function_Analysis", record,
                               context_for(raw, name), config).passed}
      if not kept:
        return None
      return ([group for group in raw[0] if "-".join(group) in kept], kept)

    cluster_result, _ = _gated(
        reasoning_agent, gate.REASONING, "Cluster_Function_Analysis",
        {"extracted_ppi_data": extracted_ppi_data, "ppi_summary": ppi_summary, "disease_name": disease_name, "query_agent": query_agent},
        cluster_base_context,
        gate_log,
        records=_cluster_records,
        record_context=_cluster_context,
        drop_records=_passing_clusters,
        config=gate_config, on_failure=on_gate_failure, subject=row["native"])
    cluster, cluster_functions = cluster_result if cluster_result else (None, None)
    cluster_request_id = evidence_state.request_id(
        evidence_state.REQUEST_INTERACTION, row["native"])
    state.apply(_ingest_cluster_reasoning(
        state, cluster_request_id, all_function_records, cluster,
        cluster_functions, gene_curies, term_curie, functions_source))
    cluster_members = {"-".join(group): list(group) for group in (cluster or [])}
    for cluster_index, (cluster_name, cluster_record) in enumerate(
        (cluster_functions or {}).items()):
      cluster_report = (gate.evaluate(
          gate.REASONING, "Cluster_Function_Analysis", cluster_record,
          _cluster_context(cluster_result, cluster_name),
          gate_config or gate.DEFAULT_CONFIG) if isinstance(cluster_record, dict) else None)
      cluster_codes = _error_codes(cluster_report)
      _audit_claim(state, evidence_state.claim_id(cluster_request_id,
                                                  f"cluster-{cluster_index}"),
                   "Cluster_Function_Analysis", cluster_record, cluster_codes)
      _raise_gate_gaps(state, disease_name, [
          {"kind": "cluster", "curie": term_curie,
           "members": cluster_members.get(cluster_name, []),
           "code": code, "detail": detail}
          for code, detail in _gap_findings(cluster_report)])
    print("     ---| Protein Function Analysis")
    if cluster is None or len(cluster) == 0:
        print("      no cluster was retained; every protein is analysed individually")
        rest_proteins = protein_list
        cluster_functions = {}
    else:
      clustered = {protein for group in cluster for protein in group}
      rest_proteins = [protein for protein in protein_list
                       if protein not in clustered]

    # The request covers only the proteins no cluster accounted for and that hold
    # a function statement. Each is held to the publications of its own record, the
    # same record the prompt renders, so the identifiers the model is told to cite
    # for a protein are exactly the ones that protein's citations are checked
    # against. A protein with no statement is searched for later, not asked about.
    residual = set(rest_proteins)
    function_records = {symbol: record
                        for symbol, record in all_function_records.items()
                        if symbol in residual and _has_function_record(record)}
    unanalysed_symbols.update(residual - set(function_records))
    state.attributes["no_function_statement"] = sorted(unanalysed_symbols)
    function_packet = sorted({pmid for record in function_records.values()
                              for pmid in _own_publications(record)})

    protein_codes, protein_findings = {}, {}
    if function_records:
      protein_functions = _analyse_proteins(
          reasoning_agent, function_records, disease_name, query_agent,
          dict(pathway_request, type="protein"), gate_log, gate_config,
          on_gate_failure, row["native"], codes_out=protein_codes,
          gap_checks=_gap_checks(state, [], _symbol_vocabulary(query_agent)),
          findings_out=protein_findings)
    else:
      # Every protein belongs to a cluster, so there is no residual request. It
      # used to be made anyway, and the empty answer it necessarily returned was
      # then rejected by the gate as a malformed artifact and sent for revision.
      print(f"      no individual-protein request to make among "
            f"{len(protein_list)} protein(s)")
      protein_functions = {}
      not_asked = gate.evaluate(
          gate.REASONING, "Protein_Function_Analysis", protein_functions,
          {"allowed_entities": [], "packet": function_packet,
           "request": dict(pathway_request, type="protein")},
          gate_config)
      gate_log.record(not_asked, attempt=0, accepted=True,
                      artifact_id=gate_log.new_artifact_id(
                          gate.REASONING, "Protein_Function_Analysis",
                          row["native"]),
                      term_id=row["native"], request_made=False)
      print(f"     ---| {not_asked.summary()}")
    protein_request_id = evidence_state.request_id(
        evidence_state.REQUEST_TARGET_DRUG, row["native"])
    state.apply(_ingest_protein_reasoning(
        state, protein_request_id, function_records, protein_functions,
        gene_curies, functions_source))
    for entry_index, (symbol, record) in enumerate((protein_functions or {}).items()):
      _audit_claim(state, evidence_state.claim_id(protein_request_id,
                                                  f"protein-{entry_index}"),
                   "Protein_Function_Analysis", record,
                   protein_codes.get(str(symbol), ()))
    _raise_gate_gaps(state, disease_name, [
        {"kind": "protein", "curie": gene_curies.get(symbol), "label": symbol,
         "code": code, "detail": detail}
        for symbol, found in protein_findings.items() for code, detail in found])
    print("     ---| Summarize Function Enrichment Analysis")
    protein_function_enrichment = reasoning_agent.act("Function_Enrichment_Analysis", {"protein_count": protein_count, "ppi_filename": filename, "ppi_web_url": web_url, "ppi_summary": ppi_summary, "protein_functions": protein_functions, "cluster_functions": cluster_functions})
    
    if protein_function_enrichment is None:
        print("Warning: Function_Enrichment_Analysis returned None, skipping this pathway")
        continue
        
    print("     ---| Function Enrichment Overview")
    network_summary = protein_function_enrichment.get("ppi_summary", {})
    function_enrichment_overview, _ = _gated(
        writting_agent, gate.SYNTHESIS, "Function_Enrichment_Overview",
        {"disease_name": disease_name, "pathway_name": pathway_analysis.get("description", ""), "protein_count": protein_function_enrichment.get("protein_count", 0), "ppi_filename": protein_function_enrichment.get("ppi_filename", ""), "ppi_web_url": protein_function_enrichment.get("ppi_web_url", ""), "ppi_summary": network_summary},
        _network_overview_context(network_summary, protein_list,
                                  input_protein_list, row["native"], disease_name),
        gate_log, config=gate_config, on_failure=on_gate_failure,
        subject=row["native"])
    
    # Add safety check for function_enrichment_overview
    if function_enrichment_overview is None:
        print("Warning: Function_Enrichment_Overview returned None")
        function_enrichment_overview = ""

    print("   --| Protein Function Enrichment Writting")
    content += function_enrichment_overview

    print("     ---| Protein Function Writting")
    protein_function_analysis = ""
    protein_function = protein_function_enrichment.get("protein_function", {})
    if not protein_function:
        print("Warning: No protein_function data available")
        protein_function = {"chunks": [], "citations": []}
    protein_citations = protein_function.get("citations", [])
    protein_indices = protein_function.get("indices", [])
    protein_keys = protein_function.get("keys", [])
    if len(protein_function.get("chunks", [])) > 0:
      content += "\n\nDuring the function enrichment analysis, we identified serveral significant proteins. We will introduce them in-details in the following.\n"
      for index, chunk in enumerate(protein_function.get("chunks", [])):
        entry_index = (protein_indices[index]
                       if index < len(protein_indices) else index)
        # R renders an entry's explanation, the gate read its function and
        # explanation together: the citations it placed in its function statement
        # are attached here, and nothing it only listed.
        chunk_record = (protein_functions or {}).get(
            protein_keys[index] if index < len(protein_keys) else None)
        protein_function_analysis += _anchored(
          state,
          evidence_state.claim_id(protein_request_id, f"protein-{entry_index}"),
          append_citations_to_paragraphs(
              chunk, _admitted_pmids("Protein_Function_Analysis", chunk_record)[0]),
        )
        protein_function_analysis += "\n"
      content += protein_function_analysis
      content += "\n"

    print("     ---| Cluster Function Writting")
    cluster_function_analysis = ""
    cluster_function = protein_function_enrichment.get("cluster_function", {})
    if not cluster_function:
        print("Warning: No cluster_function data available")
        cluster_function = {"chunks": [], "citations": []}
    cluster_keys = cluster_function.get("keys", [])
    if len(cluster_function.get("chunks", [])) > 0:
      for index, chunk in enumerate(cluster_function.get("chunks", [])):
        chunk_record = (cluster_functions or {}).get(
            cluster_keys[index] if index < len(cluster_keys) else None)
        # Anchored like every other claim, so the coherence pass is held to it.
        # Only citations the cluster record made in a sentence are attached.
        cluster_function_analysis += _anchored(
          state,
          evidence_state.claim_id(cluster_request_id, f"cluster-{index}"),
          append_citations_to_paragraphs(
              chunk, _admitted_pmids("Cluster_Function_Analysis", chunk_record)[0]),
        )
        cluster_function_analysis += "\n"
      content += "There are also small set of proteins function together to form a cluster."
      content += cluster_function_analysis  
    
    # The section is handed the drug layer on its member proteins, beside the
    # draft. Recorded by the journal with the rest of the payload, so what the
    # writer received -- or that it received nothing -- is on file, and the
    # expressiveness analysis measures R against exactly that.
    section_configs = {"report_draft": content, "citation_placement": True}
    section_configs.update(
        drug_context.configs_for(state, row["native"], drug_context_mode))
    revised_content, _ = _gated(
        writting_agent, gate.SYNTHESIS, "RevisionCoherence",
        section_configs,
        {"source_text": content, "request": pathway_request,
         "claims": _claims_context(state),
         "placement_vocabulary": _state_symbols(state)},
        gate_log, config=gate_config, on_failure=on_gate_failure,
        subject=row["native"],
        journal=journal, journal_role=synthesis_replay.APPEND)
    if revised_content is None:
        print("Warning: RevisionCoherence returned None")
        revised_content = content
    if not revised_content.startswith("\n"):
      revised_content = "\n\n" + revised_content
    report_draft += revised_content

    with open(f"{cache_dir}/report_draft_{index}.md", "w") as f:
      f.write(report_draft)
    _save_checkpoint(section_marker)

  #########################
  #  Iterative Search-Reasoning
  #########################
  # Significant proteins outside every analysed pathway. R is otherwise never asked
  # about them, and nothing in it says so. The most significant are analysed under
  # the same gate as the rest; the others are declared, here and in S*.
  if checkpoint.UNASSIGNED in done:
    print("-| Unassigned proteins: already in S, resumed past")
  else:
    analysed_proteins = set()
    for _, analysed_row in itertools.islice(
        top_pathways.iterrows(), 0, min(PATHWAY_SECTIONS, len(top_pathways))):
      analysed_proteins.update(str(p).strip() for p in analysed_row["intersections"])
    outside = [symbol for symbol in input_protein_list
               if str(symbol).strip() not in analysed_proteins]
    outside_records = query_agent.act(
        "Function_Records", {"target_proteins": outside}) or {} if outside else {}
    with_statement = [symbol for symbol in outside
                      if _has_function_record(outside_records.get(symbol))]
    selected, not_selected = _select_unassigned(
        with_statement, analysed_proteins, protein_records)
    without_statement = len(outside) - len(with_statement)
    state.attributes["not_analysed"] = {
        "proteins": sorted(set(not_selected)
                           | (set(outside) - set(with_statement))),
        "budget": UNASSIGNED_PROTEINS,
    }
    print(f"-| Unassigned proteins: {len(outside)} outside the analysed pathways, "
          f"{len(selected)} analysed")
    section = ""
    if selected:
      chosen_records = {symbol: outside_records[symbol] for symbol in selected}
      state.apply(_ingest_protein_functions(state, chosen_records, gene_curies, functions_source))
      unassigned_request_id = evidence_state.request_id(
          evidence_state.REQUEST_TARGET_DRUG, "unassigned")
      unassigned_codes, unassigned_findings = {}, {}
      unassigned = _analyse_proteins(
          reasoning_agent, chosen_records, disease_name, query_agent,
          {"type": "protein", "disease": disease_name, "pathway": "unassigned"},
          gate_log, gate_config, on_gate_failure, "unassigned",
          codes_out=unassigned_codes,
          gap_checks=_gap_checks(state, [], _symbol_vocabulary(query_agent)),
          findings_out=unassigned_findings)
      state.apply(_ingest_protein_reasoning(
          state, unassigned_request_id, chosen_records, unassigned, gene_curies, functions_source))
      _raise_gate_gaps(state, disease_name, [
          {"kind": "protein", "curie": gene_curies.get(symbol), "label": symbol,
           "code": code, "detail": detail}
          for symbol, found in unassigned_findings.items() for code, detail in found])
      for entry_index, (symbol, record) in enumerate(unassigned.items()):
        _audit_claim(state, evidence_state.claim_id(unassigned_request_id,
                                                    f"protein-{entry_index}"),
                     "Protein_Function_Analysis", record,
                     unassigned_codes.get(str(symbol), ()))
      paragraphs = []
      for entry_index, (symbol, record) in enumerate(unassigned.items()):
        if isinstance(record, dict) and str(record.get("explanation", "")).strip():
          paragraphs.append(_anchored(
              state,
              evidence_state.claim_id(unassigned_request_id, f"protein-{entry_index}"),
              append_citations_to_paragraphs(
                  str(record["explanation"]),
                  _admitted_pmids("Protein_Function_Analysis", record)[0])))
      section = ("\n\n## Significant Proteins Outside the Analysed Pathways\n\n"
                 f"Of the {total_protein_count} significant proteins, {len(outside)} "
                 f"belong to no analysed pathway. The {len(selected)} most significant "
                 "of these that hold a function statement are analysed below; "
                 f"{len(not_selected) + without_statement} are not analysed in this "
                 "report.\n\n" + "\n\n".join(paragraphs) + "\n")
    elif outside:
      section = ("\n\n## Significant Proteins Outside the Analysed Pathways\n\n"
                 f"Of the {total_protein_count} significant proteins, {len(outside)} "
                 "belong to no analysed pathway and are not analysed in this report.\n")
    # Reasoning output, so a replay carries it across unchanged.
    journal.record_carried("unassigned_proteins", section)
    report_draft += section
    _save_checkpoint(checkpoint.UNASSIGNED)

  # The pathway pass above is iteration 0. Every unresolved question it raised
  # now drives a further round of targeted retrieval and reasoning, until no
  # critical request remains or the iteration budget runs out.
  if checkpoint.FOLLOWUP in done:
    print("-| Iterative Search-Reasoning: already in S, resumed past")
  else:
    follow_up = _run_search_reasoning_iterations(
        state, disease_name, query_agent, reasoning_agent, gate_log,
        max_iterations=max_iterations,
        max_requests_per_iteration=max_requests_per_iteration,
        on_gate_failure=on_gate_failure, gate_config=gate_config,
        evidence_requests=evidence_requests,
        unanalysed=[gene_curies[symbol]
                    for symbol in (state.attributes.get("no_function_statement") or [])
                    if symbol in gene_curies])
    # Follow-up sections are Reasoning output. They belong to the state, not to
    # the narrative projector, so a replay carries them across untouched.
    journal.record_carried("follow_up", follow_up or "")
    if follow_up:
      report_draft += follow_up
      with open(f"{cache_dir}/report_draft_follow_up.md", "w") as f:
        f.write(report_draft)
    _save_checkpoint(checkpoint.FOLLOWUP)

  total_pathways_count = len(ranked_significant_pubmed_df)
  if checkpoint.INTRODUCTION in done:
    # The introduction is the one projected section that is not part of the
    # draft it was written from, so the checkpoint carries it separately.
    introduction = ((resumed or {}).get("extras") or {}).get("introduction", "")
    print("-| Introduction: already in S, resumed past")
  else:
    introduction, _ = _gated(
        writting_agent, gate.SYNTHESIS, "Introduction",
        {"report_draft": report_draft, "disease_name": disease_name, "level": level, "N_control": N_control, "N_case": N_case, "total_pathways_count": total_pathways_count, "total_protein_count": total_protein_count},
        {"source_text": report_draft, "request": {"disease": disease_name},
         "claims": _claims_context(state)},
        gate_log, config=gate_config, on_failure=on_gate_failure,
        subject=disease_name,
        journal=journal, journal_role=synthesis_replay.FINAL)

    if introduction is None:
        print("Warning: Introduction returned None")
        introduction = ""
    _save_checkpoint(checkpoint.INTRODUCTION,
                     extras={"introduction": introduction})

  # The anchors have done their work by here: R has been checked against S*, so
  # the reader gets the prose without the machinery.
  anchored_final_draft = "## Introduction\n\n" + introduction + "\n\n" + report_draft
  draft_with_introduction = evidence_document.strip(evidence_document.mark(
      anchored_final_draft, _claim_notes(state)))
  with open(f"{cache_dir}/draft_with_introduction.md", "w") as f:
    f.write(draft_with_introduction)

  formatted_citation_draft, ordered_pmids = format_citations_inline(draft_with_introduction)
  references = []
  reference_records = {}
  if len(ordered_pmids) > 0:
    for i, pmid in enumerate(ordered_pmids):
      try:
        pub = query_agent.act("PubMed_by_ID", {"pmid": pmid})
        if pub:
            authors = ', '.join(pub.get("Authors", []))
            title = pub.get("Title", "N/A")
            journal_name = pub.get("Journal", "N/A")
            pub_date = pub.get("Publication Date", "N/A")
            ref_line = f"[{i+1}]({get_pubmed_link(pmid)}) {authors}. {title}. *{journal_name}*. {pub_date}."
            references.append(ref_line)
            reference_records[pmid] = f"{authors}. {title}. *{journal_name}*. {pub_date}."
        else:
          print(f"No publication found for PMID: {pmid}")
      except Exception as e:
        print(f"Error fetching reference for PMID {pmid}: {e}")
    
  formatted_citation_draft += "\n\n## References\n\n" + "\n\n".join(references)
  with open(f"{cache_dir}/formatted_citation_draft.md", "w") as f:
    f.write(formatted_citation_draft)
  markdown_to_html(formatted_citation_draft, img_dir, result_dir,
                   disease_names.stem(csv_file), 1)

  # R remains the incremental v1 report. R2 is polished once before finalization,
  # then stored as a document in S*, not generated again during projection.
  r2_path = f"{result_dir}/{disease_names.stem(csv_file)}_v2.html"
  if os.path.exists(r2_path):
    os.remove(r2_path)  # a failed new generation must not expose the previous R2
  try:
    _polish_final_report(state, anchored_final_draft, writting_agent, gate_log,
                         references=reference_records, cache_dir=cache_dir,
                         notes=_claim_notes(state), supporting_evidence=supporting_evidence)
  except Exception:
    state.save(f"{cache_dir}/state.json")  # retain the established evidence on a polishing failure
    raise

  # Both final outputs use project_state(S*); projection itself makes no model calls.
  state.save(f"{cache_dir}/state.json")
  from generate_v3 import project_state
  final_report.write_html(project_state(state)["R2"], r2_path)
  # Marked complete only once S* is written, so a run killed between the
  # two is resumed rather than mistaken for a finished one.
  _save_checkpoint(checkpoint.INTRODUCTION, complete=True,
                   extras={"introduction": introduction})
  print(f"-| Finalized evidence state S*: {state.summary()}")
  print(f"   --| iterations run: {state.iteration}/{max_iterations} | "
        f"gaps: {len(state.gaps)} total, {len(state.open_gaps())} still open, "
        f"{len(state.critical_gaps())} never pursued")
  dangling = state.unresolved_references()
  if dangling:
    print(f"   --| {len(dangling)} unresolved reference(s) in S*, e.g. {dangling[:3]}")

  # Evidence-continuity summary for this disease: per-stage pass rates and the
  # violation codes that fired, alongside the per-artifact gate_log.jsonl.
  import json
  gate_stats = {"arm": gate_log.arm,
                # Which generation this artifact is, and whether it was
                # assembled across a resume. Without it a gate_stats read
                # later cannot tell a whole run from a continued one.
                "generation": dict(identity, **generation_note),
                "stages": gate_log.stats(),
                "violations": gate_log.violation_counts(),
                "repairs": gate_log.repair_summary(),
                "attrition": gate_log.attrition_summary(),
                "sources": gate_log.source_summary(),
                "declared": budgets.declared_report(),
                "retention": retention.retention_report(),
                "invariant_counterfactual": gate_log.invariant_counterfactual(),
                # Which literature corpus this run saw. Reported from the cache
                # entries' own timestamps, so the corpus date is a fact read out
                # of the data rather than one remembered by whoever writes it up.
                "retrieval_snapshot": retrieval_cache.snapshot(),
                # Counted per process, so after a resume this covers only the
                # part of the run that was redone. generation.resumed_at says
                # whether that happened; the snapshot above is corpus-wide and
                # is unaffected either way.
                "retrieval_cache": retrieval_cache.stats()}
  with open(f"{cache_dir}/gate_stats.json", "w") as f:
    json.dump(gate_stats, f, indent=2)
  print("-| Evidence-continuity gate:")
  for stage_name, stage_stats in gate_stats["stages"].items():
    # Parse failures are reported beside the V/L/C counts rather than inside
    # them: an artifact the evaluator could not read is a limit of the producing
    # model, not a check the gate applied.
    unreadable = (f", {stage_stats['parse_failed']} unreadable"
                  if stage_stats["parse_failed"] else "")
    print(f"   --| {stage_name}: {stage_stats['passed']}/{stage_stats['artifacts']} "
          f"artifacts passed (V/L/C failures: {stage_stats['V_failed']}/"
          f"{stage_stats['L_failed']}/{stage_stats['C_failed']}{unreadable})")

  repairs = gate_stats["repairs"]
  if repairs["revised"]:
    outcome = repairs["outcome"]
    print(f"   --| repairs: {repairs['revised']} artifact(s) revised -> "
          f"{outcome['passed']} passed, {outcome['improved']} improved, "
          f"{outcome['rejected']} not improved")
    for code, count in repairs["codes_introduced"].items():
      print(f"       introduced by a repair: {code} x{count}")

  snap = gate_stats["retrieval_snapshot"]
  reuse = gate_stats["retrieval_cache"]
  if snap.get("enabled"):
    window = (f"{str(snap.get('earliest'))[:10]}..{str(snap.get('latest'))[:10]}"
              if snap.get("earliest") else "empty")
    print(f"   --| literature corpus: {snap.get('entries', 0)} cached quer(ies), "
          f"fetched {window}")
    if reuse.get("requests"):
      print(f"       reuse: {reuse['hits']}/{reuse['requests']} served from the "
            f"corpus ({reuse['hit_rate']:.0%}), {reuse['misses']} newly retrieved")
  else:
    print("   --| literature corpus: cache disabled, every query went to the network")

  for source, row in gate_stats["sources"].items():
    flag = "  <-- UNAVAILABLE FOR THE WHOLE RUN" if row["unavailable"] else ""
    print(f"   --| source {source}: answered {row['answered']}/{row['requests']} "
          f"requests, {row['candidates']} candidates{flag}")

  # Stage 0 of the survival curve. Without it the curve's first point is a
  # survivor count presented as a total, and the three reasons a publication
  # never reached a stage are indistinguishable.
  drop = gate_stats["attrition"]
  if drop["retrieved"]:
    print(f"   --| stage-0 attrition over {drop['requests']} request(s): "
          f"{drop['retrieved']} retrieved -> {drop['kept']} kept "
          f"({drop['survival_rate']:.0%})")
    print(f"       lost to deduplication {drop['cut_by_deduplication']}, "
          f"to the relevance threshold {drop['cut_by_threshold']}, "
          f"to the declared packet budget {drop['cut_by_budget']}")
    # A result with no PubMed identifier is reported on its own line: nothing in
    # this system can reference it, so it is not a judgement about the paper but
    # a limit of what the pipeline can represent.
    if drop.get("cut_by_unidentifiable"):
      by_source = ", ".join(f"{src} {n}" for src, n
                            in sorted(drop.get("unidentifiable_by_source", {}).items()))
      print(f"       dropped for carrying no PubMed identifier "
            f"{drop['cut_by_unidentifiable']}"
            f"{f' ({by_source})' if by_source else ''}")

  # 9. The mechanism layer of the workspace, read from R. Not part of S*, so it
  # comes after S*, R and their gate record are written; --curation off skips it.
  if workspace_agent is not None:
    _curate_workspace(workspace_agent, result_dir, cache_dir, csv_file, disease_name,
                      input_protein_list, protein_records, top_pathways)


if __name__ == "__main__":
  import os
  import argparse
  
  import pandas as pd
  from agents.PlanningAgent import PlanningAgent
  from agents.ReasoningAgent import ReasoningAgent
  from agents.QueryAgent import QueryAgent
  from agents.WrittingAgent import WrittingAgent
  from agents.WorkspaceAgent import WorkspaceAgent

  parser = argparse.ArgumentParser(
    description="Run the BioInsight pipeline: S*, the narrative report R (v1 HTML) and, "
                "unless --curation off, the mechanism layer read from R (<stem>.curation.json).")
  parser.add_argument(
    "--disease", nargs="*", default=None,
    help="Only run the given disease(s). Matches CSV file stems loosely, e.g. "
         "`--disease alzheimer` -> Alzheimer_disease.csv. Repeatable / space-separated.")
  parser.add_argument(
    "--range", nargs=2, type=int, metavar=("START", "END"), default=[0, 11],
    help="Slice of the discovered CSV list to run when --disease is not given (default: 0 11).")
  parser.add_argument(
    "--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS,
    help="Search-Reasoning iteration budget. Iteration 0 is the pathway pass; "
         "each further round investigates the questions the previous one left "
         "open (default: %(default)s).")
  parser.add_argument(
    "--max-requests-per-iteration", type=int, default=4,
    help="Most open questions pursued in one iteration (default: 4).")
  parser.add_argument(
    "--evidence-requests", type=int, default=DEFAULT_EVIDENCE_REQUESTS,
    help="Most proteins with no publication of their own searched for evidence, "
         "most significant first. Runs only where the arm enforces L; 0 disables "
         "it (default: %(default)s).")
  parser.add_argument(
    "--on-gate-failure", choices=["keep", "drop"], default="keep",
    help="What to do with an artifact that still fails the evidence-continuity "
         "gate after a revision: keep it and mark the failure, or drop it "
         "(default: keep).")
  parser.add_argument(
    "--invariants", choices=sorted(gate.INVARIANT_SETS), default="VLC",
    help="Which of the evidence-continuity invariants V/L/C this run enforces "
         "(G1 ablation). An unenforced invariant is still evaluated and still "
         "logged, but cannot reject an artifact or trigger a revision "
         "(default: VLC, the full gate).")
  parser.add_argument(
    "--drug-context", choices=list(drug_context.MODES),
    default=drug_context.MODE_REQUIRED,
    help="Whether each pathway section's writer is handed the drug-target "
         "relations S* holds on that pathway's proteins: off (not handed), "
         "given (handed, may use), required (handed, asked to state them). "
         "Only 'required' tests whether a narrative can carry multi-hop drug "
         "paths; 'off' reproduces the earlier pipeline (default: required).")
  parser.add_argument(
    "--resume", action="store_true",
    help="Continue each disease from its last checkpoint instead of starting "
         "over, skipping the sections already in S. Refused, per disease, if "
         "the inputs, the pipeline source or the pathway ranking have changed "
         "since the checkpoint was taken, because continuing across any of "
         "those would build one evidence state out of two runs. Without this "
         "flag a directory that already holds a run is not appended to: the "
         "previous generation is moved to cache/superseded-NNN/.")
  parser.add_argument(
    "--model", default="gpt-5.4",
    help="The one model every agent uses. A per-agent split would confound "
         "every per-stage result, so Planning, Reasoning, Query, Writing and "
         "Workspace all take this value (default: gpt-5.4). A resume onto a "
         "checkpoint built with a different model is refused.")
  parser.add_argument(
    "--curation", choices=["on", "off"], default="off",
    help="After S* and R, have WorkspaceAgent read R into the mechanism layer of "
         "the disease workspace (<stem>.curation.json beside R, applied by "
         "workspace/build_data.py). Gate-checked by workspace/curate_v1.py, not "
         "part of S*, and never fails the run. 'off' makes exactly the model "
         "calls of the S*/R pipeline (default: off).")
  parser.add_argument(
    "--result-dir", type=str, required=True,
    help="Directory to write per-disease results into, one per generation "
         "(e.g. results_r1). Each run writes <result-dir>/<disease>/ with "
         "cache/, imgs/ and the v1 report. Required: the old default was an "
         "earlier generation's directory, so a forgotten flag mixed two runs. "
         "A directory holding GENERATION.json is refused.")
  # The reported runs read both from one machine's absolute paths; the defaults
  # point to the repository's AD example.
  default_test_data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "test_data")
  parser.add_argument(
    "--test-data-dir", default=default_test_data,
    help="Folder holding the disease CSVs (default: %(default)s).")
  parser.add_argument(
    "--metadata", default=None,
    help="Cohort-size table with Disease, N_control and 'N_case_After baseline' columns "
         "(default: DiseaseDefinition&Summary_incident.csv in --test-data-dir).")
  args = parser.parse_args()

  model = args.model
  planning_agent = PlanningAgent(model=model)
  reasoning_agent = ReasoningAgent(model=model)
  query_agent = QueryAgent(model=model)
  writting_agent = WrittingAgent(model=model)
  workspace_agent = WorkspaceAgent(model=model) if args.curation == "on" else None
  
  level = "0.000000001"
  test_data_dir = args.test_data_dir
  meta_data_path = args.metadata or os.path.join(test_data_dir, "DiseaseDefinition&Summary_incident.csv")
  meta_data = pd.read_csv(meta_data_path)

  result_dir_path = args.result_dir
  try:
    checkpoint.refuse_designated(result_dir_path)
  except checkpoint.Designated as refusal:
    raise SystemExit(str(refusal))
  os.makedirs(result_dir_path, exist_ok=True)
  print(f"Writing results to {result_dir_path}")

  files = [f for f in os.listdir(test_data_dir) if f.endswith(".csv") and f != "DiseaseDefinition&Summary_incident.csv"
           and os.path.abspath(os.path.join(test_data_dir, f)) != os.path.abspath(meta_data_path)]
  # Checked across every CSV, not just this run's subset: a later run of other
  # diseases must not land in a folder this one already uses.
  disease_names.check_distinct_folders(files)

  if args.disease:
    def _norm(s):
      return os.path.splitext(s)[0].lower().replace("_", "").replace(" ", "")
    wanted = [_norm(d) for d in args.disease]
    subset = [f for f in files if any(w in _norm(f) or _norm(f) in w for w in wanted)]
    missing = [d for d, w in zip(args.disease, wanted)
               if not any(w in _norm(f) or _norm(f) in w for f in files)]
    for d in missing:
      print(f"Warning: no CSV matched --disease '{d}'")
    if not subset:
      print(f"No CSV files matched --disease {args.disease}. Available: {sorted(files)}")
      raise SystemExit(1)
  else:
    test_data_range = args.range
    subset = files[test_data_range[0]:test_data_range[1]]

  print(f"Running {len(subset)} disease(s): {subset}")

  failed = []
  for idx, test_file in enumerate(subset):
    try:
      print("================================================")
      print(f"Processing [{idx+1}/{len(subset)}] {test_file}")
      print("================================================")
      df = pd.read_csv(os.path.join(test_data_dir, test_file))
      
      temp_meta_data = meta_data[meta_data["Disease"] == disease_names.phenotype(test_file)]
      if len(temp_meta_data) != 1:
        raise ValueError(f"{meta_data_path} must contain one row with Disease={disease_names.phenotype(test_file)!r}; found {len(temp_meta_data)}")
      N_control = temp_meta_data["N_control"].values[0]
      N_case = temp_meta_data["N_case_After baseline"].values[0]
      
      # Both names are derived from the CSV, never generated: a model-written
      # name moved between runs and, as "kidneydisease", emptied 91 % of the
      # kidney PubMed queries. See agents/disease_names.py.
      disease_name = disease_names.name(test_file)
      result_dir = os.path.join(result_dir_path, disease_names.folder(test_file))
      cache_dir = os.path.join(result_dir, 'cache')
      img_dir = os.path.join(result_dir, 'imgs')
      os.makedirs(result_dir, exist_ok=True)
      os.makedirs(cache_dir, exist_ok=True)
      os.makedirs(img_dir, exist_ok=True)
      
      input_protein_list = df["Protein"].tolist()
      # The observed association signal z per protein, carried into the state so
      # the interface renders it from S rather than re-reading the input file.
      protein_records = {}
      for row in df.to_dict(orient="records"):
        symbol = str(row.get("Protein", "")).strip()
        if not symbol:
          continue
        hr_raw = str(row.get("HR[95%CI]", "")).strip()
        try:
          hr_float = float(hr_raw.split("[")[0].strip())
        except ValueError:
          hr_float = 1.0
        try:
          pval_str = f"{float(str(row.get('P_value', '')).strip()):.2e}"
        except ValueError:
          pval_str = str(row.get("P_value", "")).strip()
        protein_records[symbol] = {
          "desc": str(row.get("Protein_definition", "")).strip(),
          "hr_str": hr_raw,
          "hr_val": hr_raw.split("[")[0].strip(),
          "hr_float": hr_float,
          "pval_str": pval_str,
        }
      run(input_protein_list, disease_name, N_control, N_case, level, result_dir, cache_dir, img_dir, planning_agent, reasoning_agent, query_agent, writting_agent, protein_records=protein_records, on_gate_failure=args.on_gate_failure, max_iterations=args.max_iterations, max_requests_per_iteration=args.max_requests_per_iteration, invariants=args.invariants, drug_context_mode=args.drug_context, resume=args.resume, csv_file=test_file, evidence_requests=args.evidence_requests, workspace_agent=workspace_agent)
    except Exception as e:
      print(f"### Error processing {test_file}: {str(e)}")
      print(traceback.format_exc())
      failed.append(test_file)
  if failed:
    raise SystemExit("Failed disease runs: " + ", ".join(failed))
