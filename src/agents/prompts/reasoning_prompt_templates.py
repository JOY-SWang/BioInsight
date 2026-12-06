import json
import re

# Formatting Funcs
def format_pathways(pathway_infos):
  formatted_pathways = "\n".join(
        [f"{item['name']} [TermID: {item['native']}] (p = {item['p_value']}, score = {item['score']}, associated proteins counts = {item['intersection_size']}): {item['description']} (Evidence type: {item.get('evidence_label', item.get('source', ''))})\n"
         for i, item in enumerate(pathway_infos)]
    )
  return formatted_pathways

def format_proteins_functions(protein_functions):
  """Render protein function records for a prompt.

  Accepts either the plain ``{symbol: description}`` view or the full records
  from ``query_protein_function_records``. For a full record the species the
  function was described in is stated whenever it is not human, and the PubMed
  identifiers backing it are listed, so the citation instructions in the
  prompts below refer to identifiers that are actually supplied.
  """
  if protein_functions is None:
    return "No protein functions found."
  if not isinstance(protein_functions, dict):
    return "Invalid protein functions format."

  lines = []
  for protein, record in protein_functions.items():
    if not isinstance(record, dict):
      lines.append(f'{protein}: {record}')
      continue
    organism = str(record.get("organism", "")).strip()
    condition = str(record.get("condition", "")).strip()
    # Qualifications travel with the statement. A function described in the mouse
    # ortholog, or one that holds only under a stated condition, must not be
    # readable as an unqualified human function.
    qualifiers = []
    if organism and organism.lower() != "human":
      qualifiers.append(f'function described in {organism}, not human')
    if condition:
      qualifiers.append(f'stated only for: {condition}')
    marker = f' [{"; ".join(qualifiers)}]' if qualifiers else ''
    pmids = record.get("publication_ids") or []
    if pmids:
      support = " (Supporting publications: " + ", ".join(
          f"PubMed:{pmid}" for pmid in pmids) + ")"
    else:
      support = " (No supporting publication is supplied for this record; do not cite one.)"
    lines.append(f'{protein}{marker}: {record.get("functions", "")}{support}')
  return "\n".join(lines)

def format_ppi_knowledge_entries(df):
    if df is None or getattr(df, "empty", True):
        return "No retained high-confidence PPI edges were supplied for this protein set."
    entries = []
    for idx, row in enumerate(df.itertuples(index=False), start=1):
        entry = f"[PPI {idx}] {row.protein1} -- {row.protein2}; score={row.score}; evidence={row.ppi}"
        entries.append(entry)
    return "\n".join(entries)

def format_ppi_summary(ppi_summary):
  if not ppi_summary:
    return "No PPI network summary was supplied."
  lines = [
      f"Protein count in pathway set: {ppi_summary.get('protein_count', 0)}",
      f"Retained high-confidence PPI edge count: {ppi_summary.get('edge_count', 0)}",
      f"Connected protein count: {ppi_summary.get('connected_protein_count', 0)}",
      f"Mean retained PPI score: {ppi_summary.get('mean_score')}",
      f"Data source: {ppi_summary.get('source', '')}",
      f"Interpretation note: {ppi_summary.get('note', '')}",
  ]
  hubs = ppi_summary.get("hubs") or []
  if hubs:
    lines.append(
        "Highest-degree proteins: " +
        ", ".join(f"{h['protein']} (degree {h['degree']}, weighted score {h['weighted_score']})" for h in hubs)
    )
  components = ppi_summary.get("components") or []
  if components:
    component_text = []
    for i, comp in enumerate(components, start=1):
      component_text.append(
          f"component {i}: {comp.get('protein_count', 0)} proteins, "
          f"{comp.get('edge_count', 0)} edges, mean score {comp.get('mean_score')}, "
          f"proteins {', '.join(comp.get('proteins', [])[:12])}"
      )
    lines.append("Connected components: " + "; ".join(component_text))
  top_pairs = ppi_summary.get("top_pairs") or []
  if top_pairs:
    lines.append(
        "Top retained pairs: " +
        "; ".join(
            f"{p['protein1']}-{p['protein2']} (score {p['score']}, evidence {p.get('evidence', '')})"
            for p in top_pairs
        )
    )
  isolated = ppi_summary.get("isolated_proteins") or []
  if isolated:
    lines.append("Proteins without retained edges in this pathway set: " + ", ".join(isolated[:20]))
  return "\n".join(lines)


def format_publications(publications):
  """Render an evidence packet for a prompt, one numbered entry per item."""
  if not publications:
    return "No publication was retrieved for this request."
  entries = []
  for index, pub in enumerate(publications, start=1):
    if not isinstance(pub, dict):
      entries.append(f"[{index}] {pub}")
      continue
    entries.append(
      f"[{index}] PubMed:{pub.get('PMID', 'N/A')} "
      f"({pub.get('Journal', 'N/A')}, {pub.get('Publication Date', 'N/A')}; "
      f"relevance {pub.get('relevance_score', 'N/A')})\n"
      f"    Title: {pub.get('Title', 'N/A')}\n"
      f"    Abstract: {pub.get('Abstract', 'N/A')}"
    )
  return "\n".join(entries)


def format_records(records):
  """Render typed evidence records that are not publications, one per line."""
  if not records:
    return "No other record was supplied for this request."
  return "\n".join(
      f"[{record.get('id', '')}] ({record.get('type', '')}) {record.get('text', '')}"
      for record in records)


# Shared across every reasoning task that interprets retrieved publications.
# The stance, certainty and gap fields are what let conflicting findings and
# unresolved questions be retained as structured attributes of the evidence
# state instead of being flattened into prose or dropped.
evidence_assessment_instructions = """
# Evidence Assessment Requirements (IMPORTANT):
- For EVERY PubMed identifier you cite, add one entry to `evidence_assessment` recording whether that publication `supports`, `contradicts`, or `qualifies` the statement it is attached to.
- Use `contradicts` when the publication reports a finding inconsistent with the statement, and `qualifies` when it supports the statement only under stated conditions, in a specific population, or with an explicit caveat.
- Do NOT discard a contradictory or qualifying publication. Report it with its stance and reflect that tension in the narrative.
- Set `certainty` to `high` only when the cited evidence is consistent and direct. If ANY cited publication contradicts the statement, `certainty` must be `moderate` or `low`.
- List every unresolved evidence gap in `gaps`: a specific question the supplied publications do not answer. Use an empty list when there is none. Do not invent a gap to fill the field.
- Name in each gap the protein or pathway it is about, by the name used in the input. Ask only about proteins and pathways given in the input.
- If the supplied publications do not bear on what you were asked, cite none of them, and record in `gaps` what they leave open, naming the protein or pathway. That gap is how the omission is declared; do not cite a publication in a sentence saying it does not address the point.
- Do not set `certainty` to `high` while one of your gaps concerns the same protein or pathway.
"""


# Pathway Reasoning
pathway_overview_sys_tempalte = """
You are a biomedical research assistant who summarizes enrichment results. You describe only what the table you are given contains; the literature is discussed, with citations, in later sections of the report.
"""

pathway_overview_prompt_template = """
Table 1 lists the top-ranked pathways and biological processes enriched among the proteins associated with {disease_name}. Each row gives the term name, its identifier, its enrichment p-value, its ranking score, the number of associated proteins, the term's description, and its evidence type:

{formatted_pathways}

# Task:
Write one concise overview paragraph of Table 1 for a scientific audience.

# What the paragraph may rest on:
Only the rows above. The score is a ranking cost that combines the term's enrichment significance with the relevance of the literature retrieved for it, and a lower score ranks higher, so the order need not follow the p-values. No publication was supplied to this step: the retrieved literature is discussed, with citations, in the per-pathway sections that follow.

# Response Instructions:
- Describe the terms with their identifiers, p-values and numbers of associated proteins, and group terms whose names or descriptions share a biological process.
- Say only what each term's name and description state it covers. Many pathway descriptions just repeat the term name; for those, say no more than the name says.
- Do not add mechanisms, disease effects or clinical consequences that no description states.
- Do not rest any statement on the literature, prior studies or established knowledge (for example "consistent with the literature", "is known to", "has been implicated", "well-established"). Nothing supplied here can support such a statement.
- Do not cite publications or give PubMed identifiers.
- Do not name individual proteins or genes unless the name appears in a term's name or description.
- An enrichment suggests involvement; it does not establish a role. Say that the enrichments point to processes that may be involved in {disease_name}.
- Only genuine pathways (Reactome, KEGG, WikiPathways) and Gene Ontology biological processes are ranked here. Phenotype, tissue or cell expression, disease-map and regulatory terms are reported separately as supporting evidence, so do NOT describe those as pathways.
- DO NOT use any acronym! Don't use any abbreviation!

# Writing Example:
----
Table 1 ranks six enriched terms by combining each term's enrichment significance with the relevance of the literature retrieved for it, so the order does not follow the p-values alone: nuclear signaling by ERBB4 (REAC:R-HSA-1251985, p = 1.1 × 10−3, 2 associated proteins) ranks first, while the acetylcholine neurotransmitter release cycle (REAC:R-HSA-264642, p = 6.5 × 10−4, 2 associated proteins) has the lowest p-value and ranks third. Two of the ranked terms concern synaptic transmission, the acetylcholine neurotransmitter release cycle and the synaptic vesicle pathway (WP:WP2267, p = 8.4 × 10−3, 2 associated proteins), and one, blood based neuroinflammation markers (WP:WP5548, p = 2.3 × 10−3, 2 associated proteins), concerns markers of inflammation. The two Gene Ontology biological processes are regulation of developmental growth (GO:0048638, p = 1.1 × 10−2, 3 associated proteins), which covers processes that modulate the frequency, rate or extent of developmental growth, and intermediate filament organization (GO:0045109, p = 1.8 × 10−2, 2 associated proteins), which covers the spatial arrangement of intermediate filaments. Each term involves two or three of the associated proteins, so these enrichments point to processes that may be involved in Alzheimer disease rather than establish their role.
----
"""


# Pathway-Disease Analysis
pathway_reasoning_sys_tempalte = """
You are a biomedical research assistant who helps summarize biological findings. Please response in the academic writing style. This will be used as part of academic report. 
"""

pathway_reasoning_prompt_template = """Here is the description and the relevant publications for a biological pathway, please analyze the pathway in the context of {disease_name} disease:

# Pathway Description:
{pathway_info}

# Relevant Publications:
{publication_info}

# Task:
Please analyze the provided publications, and find out how this pathway is related to {disease_name}. 
Please provide a detailed introduction of the pathway, and a narrative coherent and comprehensive paragraph that explains how this pathway is related to {disease_name}.

# Citation Requirements (IMPORTANT):
- Place each citation INLINE, in parentheses, immediately AFTER the specific sentence or claim it supports, using the exact form `(PubMed:XXXXXXXX)`.
- When a single claim is supported by more than one publication, list them together as `(PubMed:XXXXXXXX, PubMed:YYYYYYYY)`.
- Cite the SPECIFIC publication(s) whose Title/Abstract actually support that claim. DO NOT attach the full publication list to a single sentence, and DO NOT dump all citations at the end of the paragraph.
- Every literature-supported claim in both `description` and `explanation` must carry its own inline citation so a reader can trace each statement to its evidence.
- Only cite PubMed IDs that appear in the Relevant Publications above. Do not invent identifiers.
DO NOT use any acronym! Don't use any abbreviation!
""" + evidence_assessment_instructions + """
# Response Format:
- A json code block with the following format:
```json
{{
  "description": (String)"Detailed introduction of the pathway, with inline (PubMed:XXXXXXXX) citations placed right after each supported claim",
  "explanation": (String)"A narrative coherent and comprehensive paragraph that explains how this pathway is related to {disease_name}, with inline (PubMed:XXXXXXXX) citations placed right after each supported claim",
  "citations": (List) "The complete set of PubMed IDs used inline above (for reference indexing), in the format of ['PubMed:XXXXX', 'PubMed:XXXXX', ...]",
  "evidence_assessment": (List) "One entry per cited PubMed ID, in the format of [{{'pmid': 'PubMed:XXXXX', 'stance': 'supports|contradicts|qualifies', 'note': 'one clause on what it establishes or limits'}}, ...]",
  "certainty": (String) "high, moderate, or low",
  "gaps": (List) "Unresolved questions the supplied publications do not answer, as plain strings; [] when there is none"
}}
```
"""

# Protein Reasoning
protein_function_reasoning_sys_tempalte = """
You are a biomedical research assistant who helps summarize biological findings. Please response in the academic writing style. This will be used as part of academic report.
"""

protein_function_reasoning_prompt_template = """ The input is a list of proteins and their functions:
{formatted_proteins_functions}

# Task:
Write one entry for EVERY protein listed above. Summarize its function and relate it to {disease_name} and to disease mechanisms where its record allows. Say so plainly where the record shows no meaningful connection, rather than leaving the protein out.
Each protein's record lists the citation information for its own function; use it to support that protein's entry.

# Citation Requirements (IMPORTANT):
- Place each citation INLINE, in parentheses, immediately AFTER the specific sentence or claim it supports, using the exact form `(PubMed:XXXXXXXX)`.
- When a single claim is supported by more than one publication, list them together as `(PubMed:XXXXXXXX, PubMed:YYYYYYYY)`.
- Cite the SPECIFIC publication(s) that support each claim; do NOT group all citations at the end of the paragraph.
- Only cite PubMed IDs supplied in the input above. Do not invent identifiers.
- Citations are checked against each protein's own record: never cite another protein's PubMed ID for it.
- A protein whose record lists no PubMed ID has no publication behind it. Base its entry on its function record alone, leave "citations" and "evidence_assessment" empty, set "certainty" to low, and do not rest any statement on the literature, on studies or on reports.
- When a function record is marked as described in a species other than human, say so in the explanation rather than presenting it as the human function.
""" + evidence_assessment_instructions + """
# Response Format:
- A json code block with the following format, one entry per protein:
```json
{{
  "protein_name": {{
    "function": (String)"The function of the protein",
    "explanation": (String)"A narrative coherent and comprehensive paragraph that explains why this function is important, and how it is related to {disease_name}, with inline (PubMed:XXXXXXXX) citations placed right after each supported claim",
    "citations": (List)"The complete set of PubMed IDs used inline above (for reference indexing), in the format of ['PubMed:XXXXX', 'PubMed:XXXXX', ...]",
    "evidence_assessment": (List) "One entry per cited PubMed ID, in the format of [{{'pmid': 'PubMed:XXXXX', 'stance': 'supports|contradicts|qualifies', 'note': 'one clause'}}, ...]",
    "certainty": (String) "high, moderate, or low",
    "gaps": (List) "Unresolved questions the supplied publications do not answer; [] when there is none"
  }}
}}
```
"""

cluster_function_reasoning_sys_tempalte = """
You are a biomedical research assistant who helps summarize biological findings.  Please response in the academic writing style. This will be used as part of academic report.
"""

cluster_function_reasoning_prompt_template = """The input is a list of proteins and their functions:

{formatted_proteins_functions}

# PPI network evidence for this cluster:
{ppi_network_summary}

# Retained PPI edge evidence:
{ppi_edge_evidence}

# Task:
The input list of proteins is a connected cluster in the supplied high-confidence protein association network.
Please summarize the function of the cluster, and how it may contribute to {disease_name}. Use only the supplied protein functions, PPI edge scores, connected components, hub degrees, and citations.
Do not claim that an interaction is experimentally direct physical binding unless the supplied evidence type explicitly supports that. If PPI evidence is sparse, state that the network evidence is limited under the current retained-edge criteria.

# Citation Requirements (IMPORTANT):
- Place each citation INLINE, in parentheses, immediately AFTER the specific sentence or claim it supports, using the exact form `(PubMed:XXXXXXXX)`.
- When a single claim is supported by more than one publication, list them together as `(PubMed:XXXXXXXX, PubMed:YYYYYYYY)`.
- Cite the SPECIFIC publication(s) that support each claim; do NOT group all citations at the end of the paragraph.
- Only cite PubMed IDs supplied in the input above. Do not invent identifiers.
""" + evidence_assessment_instructions + """
# Response Format:
- A json code block with the following format:
```json
{{
  "cluster_function": (String) "The function of the whole cluster",
  "explanation": (String) "A narrative coherent and comprehensive paragraph that explains why this function is important, and how it is related to {disease_name}, with inline (PubMed:XXXXXXXX) citations placed right after each supported claim",
  "citations": (List) "The complete set of PubMed IDs used inline above (for reference indexing), in the format of ['PubMed:XXXXX', 'PubMed:XXXXX', ...]",
  "evidence_assessment": (List) "One entry per cited PubMed ID, in the format of [{{'pmid': 'PubMed:XXXXX', 'stance': 'supports|contradicts|qualifies', 'note': 'one clause'}}, ...]",
  "certainty": (String) "high, moderate, or low",
  "gaps": (List) "Unresolved questions the supplied publications do not answer; [] when there is none"
}}
```
"""




# Gap Resolution (iterative search-reasoning)
# Consumes one unresolved question raised in an earlier round together with the
# packet retrieved specifically to answer it, and reports what that packet
# actually establishes -- including that it establishes nothing.
gap_resolution_sys_tempalte = """
You are a biomedical research assistant. You are given one unresolved question raised during an earlier round of analysis, together with publications retrieved specifically to address it. Judge only what the supplied publications establish. Please respond in the academic writing style; this will be used as part of an academic report.
"""

gap_resolution_prompt_template = """An earlier round of analysis of {disease_name} raised an unresolved question, and publications were retrieved specifically to address it.

# Unresolved question:
{gap_description}

# Context in which the question was raised:
{gap_context}

# Retrieved Publications:
{publication_info}

# Task:
Determine what the retrieved publications establish about this question, in the context of {disease_name}.
- If they answer it, state the answer, cite the publications that answer it in the sentences they support, set `resolved` to true, and list no gap about the same question.
- If they address it only partially, state what is now known, set `resolved` to false, and record what remains open in `gaps`.
- If they do not address it, say so plainly and set `resolved` to false. DO NOT manufacture an answer, and do not restate general background as if it resolved the question.
Write one self-contained paragraph suitable for a follow-up section of a report.

# Citation Requirements (IMPORTANT):
- Place each citation INLINE, in parentheses, immediately AFTER the specific sentence or claim it supports, using the exact form `(PubMed:XXXXXXXX)`.
- When a single claim is supported by more than one publication, list them together as `(PubMed:XXXXXXXX, PubMed:YYYYYYYY)`.
- Only cite PubMed IDs that appear in the Retrieved Publications above. Do not invent identifiers.
DO NOT use any acronym! Don't use any abbreviation!
""" + evidence_assessment_instructions + """
# Response Format:
- A json code block with the following format:
```json
{{
  "resolution": (String)"A self-contained paragraph reporting what the retrieved publications establish about the question, with inline (PubMed:XXXXXXXX) citations placed right after each supported claim",
  "resolved": (Boolean) true when the question is answered by the supplied publications, false otherwise,
  "citations": (List) "The complete set of PubMed IDs used inline above, in the format of ['PubMed:XXXXX', 'PubMed:XXXXX', ...]",
  "evidence_assessment": (List) "One entry per cited PubMed ID, in the format of [{{'pmid': 'PubMed:XXXXX', 'stance': 'supports|contradicts|qualifies', 'note': 'one clause'}}, ...]",
  "certainty": (String) "high, moderate, or low",
  "gaps": (List) "What remains unanswered; [] when the question is fully resolved"
}}
```
"""


# The same task over a packet that also holds typed database records -- function
# statements, GO terms, STRING partners, Reactome pathways, a cohort row -- as a
# BioInsight-1k package does. The template above admits PubMed citations only, so
# an answer resting on a STRING partner could not cite it; the pipeline's own
# packets are publications only and keep that template. The length clauses match
# the single-call answer prompt's in tools/cer_answer.py, so the two are compared
# at the same output length; "open" sets none.
RECORDS_LENGTHS = {"four": " of at most four sentences", "open": "",
                   "words150": " of at most 150 words"}

records_assessment_instructions = """
# Evidence Assessment Requirements (IMPORTANT):
- For EVERY identifier you cite, publication or record, add one entry to `evidence_assessment` recording whether it `supports`, `contradicts`, or `qualifies` the statement it is attached to.
- Use `contradicts` when the item reports a finding inconsistent with the statement, and `qualifies` when it supports the statement only under stated conditions, in a specific population, or with an explicit caveat.
- Do NOT discard a contradictory or qualifying item. Report it with its stance and reflect that tension in the narrative.
- Set `certainty` to `high` only when the cited evidence is consistent and direct. If ANY cited item contradicts the statement, `certainty` must be `moderate` or `low`.
- List every unresolved evidence gap in `gaps`: a specific question the supplied evidence does not answer. Use an empty list when there is none. Do not invent a gap to fill the field.
"""

gap_resolution_records_sys_tempalte = """
You are a biomedical research assistant. You are given one unresolved question raised during an earlier round of analysis, together with the evidence supplied to address it: database records and publications. Judge only what the supplied evidence establishes. Please respond in the academic writing style; this will be used as part of an academic report.
"""

gap_resolution_records_prompt_template = """An earlier round of analysis of {disease_name} raised an unresolved question, and evidence was supplied specifically to address it.

# Unresolved question:
{gap_description}

# Context in which the question was raised:
{gap_context}

# Supplied Records:
{record_info}

# Supplied Publications:
{publication_info}

# Task:
Determine what the supplied records and publications establish about this question, in the context of {disease_name}.
- If they answer it, state the answer and set `resolved` to true.
- If they address it only partially, state what is now known, set `resolved` to false, and record what remains open in `gaps`.
- If they do not address it, say so plainly and set `resolved` to false. DO NOT manufacture an answer, and do not restate general background as if it resolved the question.
Write one self-contained paragraph{length}.

# Citation Requirements (IMPORTANT):
- Place each citation INLINE, immediately AFTER the specific sentence or claim it supports: a publication in the exact form `(PubMed:XXXXXXXX)`, a record by its bracketed id exactly as listed above, e.g. `[E:go:GO:0005515]`.
- When a single claim is supported by more than one item, list them together, e.g. `(PubMed:XXXXXXXX, PubMed:YYYYYYYY)` or `[E:ppi:LRP1] [E:ppi:LRP8]`.
- Only cite identifiers that appear in the Supplied Records or Supplied Publications above. Do not invent identifiers.
DO NOT use any acronym! Don't use any abbreviation!
""" + records_assessment_instructions + """
# Response Format:
- A json code block with the following format:
```json
{{
  "resolution": (String)"A self-contained paragraph{length} reporting what the supplied evidence establishes about the question, with an inline citation placed right after each supported claim",
  "resolved": (Boolean) true when the question is answered by the supplied evidence, false otherwise,
  "citations": (List) The complete set of identifiers used inline above, in the format of ["PubMed:XXXXX", "E:go:GO:0005515", ...],
  "evidence_assessment": (List) One entry per cited identifier, in the format of [{{"pmid": "PubMed:XXXXX", "stance": "supports|contradicts|qualifies", "note": "one clause"}}, {{"record": "E:go:GO:0005515", "stance": "supports|contradicts|qualifies", "note": "one clause"}}, ...],
  "certainty": (String) "high, moderate, or low",
  "gaps": (List) "What remains unanswered; [] when the question is fully resolved"
}}
```
"""

# The same task with every item of the package on one footing. The records
# variant above lists publications apart, states their citation form first and
# asks for an academic report, which may be what draws the model to cite
# publications over STRING partners and function records. This variant renders
# the package exactly as the single-call prompt in tools/cer_answer.py does and
# gives every item one citation form.
gap_resolution_uniform_sys_tempalte = """
You are a biomedical research assistant. You are given one unresolved question raised during an earlier round of analysis, together with the evidence supplied to address it: typed evidence records such as protein function statements, Gene Ontology terms, STRING interaction partners, Reactome pathways, cohort statistics and publications. Judge only what the supplied evidence establishes.
"""

# Opt-in. L.packet_unused fires only when nothing in the packet is cited, so an
# answer that used part of it and passed over the rest raised nothing. Asking
# for a decision on every item -- cite it, or set it aside with a reason -- is
# what lets the gate (L.packet_item_unaccounted) see the rest. Filled in through
# format(), so the braces here are literal.
evidence_accounting_rules = """
# Evidence Accounting (IMPORTANT):
- You were given {n} items. Make a decision on EVERY one of them: cite it where it supports, contradicts or qualifies a statement, or put its identifier in `set_aside` with the reason it does not bear on the question.
- Items set aside for the same reason share one entry, e.g. all interaction partners unrelated to the question.
- Together, `citations` and `set_aside` must contain all {n} identifiers, each exactly once.
"""

evidence_accounting_field = """,
  "set_aside": (List) The identifiers of every supplied item you did not cite, grouped by reason, in the format of [{"reason": "one clause", "ids": ["E:ppi:XXXX", "E:go:GO:XXXXXXX", ...]}, ...]"""

# The accounting rules above as the statement-level gate reads them. The rules
# above say "cite or set aside" and show a reason -- "all interaction partners
# unrelated to the question" -- that L.set_aside_reason_unspecific rejects; on
# BioInsight-3k gpt-4o kept writing that reason back through 20 revisions of
# feedback naming the records. These say what each check of the gate asks
# (agents/gate.py: L.declared_citation_unused, C.citation_not_anchored,
# L.named_record_not_cited, L.set_aside_reason_unspecific), and nothing the gate
# does not read: no word of a benchmark's roles or required evidence. The rules
# above stay as arms C and CP ran them; this is a separate variant, chosen by
# the caller (``account_rules="statements"``).
#
# The examples are data, so that test_prompts.py can put each through the gate
# it describes: a writing example the gate would reject teaches the rejection.
STATEMENT_ACCOUNTING_EXAMPLES = [
  {"reason": "LPL and APOC2 are associated with APOA5, not with the protein "
             "asked about", "ids": ["E:ppi:LPL", "E:ppi:APOC2"]},
  {"reason": "E:fn:3 states a role in lipid storage in adipocytes, which the "
             "question does not ask about", "ids": ["E:fn:3"]},
]

statement_accounting_rules = """
# Evidence Accounting (IMPORTANT):
- You were given {n} items. Make a decision on EVERY one of them: cite it in the sentence whose statement it supports, contradicts or qualifies, or put its identifier in `set_aside` with the reason it does not bear on the question.
- An identifier is cited only where a sentence of `resolution` cites it. `citations` repeats the identifiers your sentences cite; an identifier that is in `citations` and in no sentence is not cited.
- A sentence that cites a record says what that record states: the interaction partner of a STRING record, the term of a Gene Ontology or Reactome record, what a function statement states. Cite a publication beside the record it is a reference for, or in a sentence that states the annotation it is a reference for. Do not attach an identifier to a sentence that does not concern it.
- When a paragraph names a protein that a supplied STRING record pairs with the protein asked about, cite that record in the same paragraph.
- A `set_aside` reason says, for each identifier it covers, what that record is, and then why it does not bear on the question: name the partner or the term, say what the function statement or the publication is about, or write the identifier followed by what it states. Words of the question say only why, never what: "not relevant to the question", or "not related to" the question's own topic, fits every item and is not a reason.
- Items may share one entry when its reason says what each of them is, e.g. """ + \
  " or ".join(json.dumps(e).replace("{", "{{").replace("}", "}}")
              for e in STATEMENT_ACCOUNTING_EXAMPLES) + """.
- Together, `citations` and `set_aside` must contain all {n} identifiers, each exactly once.
"""

# "statements" with two rules the 3k-all run showed missing (2026-11-09), each
# checked by the gate: gpt-4o set aside every STRING partner but the first "with
# lower confidence than" it (L.set_aside_by_rank), and cited off-topic records in
# sentences saying they "do not directly address" the question
# (C.citation_in_disclaimer). A separate variant, so that arms G and E keep the
# prompt they ran.
_STATEMENT_RULES_V2 = """- Never cite a record in a sentence saying that it does not bear on the question. Such a record goes in `set_aside`, with what it is, and no sentence of `resolution` is about it.
- A record is not set aside for ranking below another supplied record of its kind: a weaker association is still one the question may ask for. Set one aside only for what it is about.
"""
statement_accounting_rules_v2 = statement_accounting_rules.replace(
  "- Together, `citations` and `set_aside`",
  _STATEMENT_RULES_V2 + "- Together, `citations` and `set_aside`")

# Version 3 (2026-11-09): set-aside a restricted option, not the default. On
# BioInsight-3k-all the statement rules above left gpt-4o free to set aside a
# STRING partner "with lower confidence than" another (Val lost where the
# question asked for both), and their reason rule -- name each record -- was
# what half of its revisions never satisfied. Here the model first says what the
# question asks for; citing is the default; a set-aside needs one of three
# grounds the gate can verify against the record (agents/gate.py, the "v3"
# accounting contract); every STRING record is listed in `edges` with its
# partner and score; and the score cut-off is a number. The example is invented
# (PRT1, ALPHA1, BETA2): no scored item appears in the prompt.
STATEMENT_V3_EXAMPLE = {
  "question": "Which high-confidence STRING associations are reported for PRT1?",
  "subject": "PRT1",
  "records": [
    {"id": "E:ppi:ALPHA1", "type": "ppi",
     "text": "ALPHA1 is associated with PRT1 in STRING (combined score 0.827)."},
    {"id": "E:ppi:BETA2", "type": "ppi",
     "text": "BETA2 is associated with PRT1 in STRING (combined score 0.700)."},
    {"id": "E:go:GO:0005515", "type": "protein_function",
     "text": "Gene Ontology annotation of PRT1: protein binding."},
  ],
  "resolution": ("PRT1 is associated with ALPHA1 in STRING (combined score 0.827) "
                 "[E:ppi:ALPHA1]. PRT1 is associated with BETA2 in STRING (combined "
                 "score 0.700) [E:ppi:BETA2]."),
  "set_aside": [{"ground": "type", "reason": "record type is Gene Ontology annotation; "
                 "the question asks for STRING partners", "ids": ["E:go:GO:0005515"]}],
  "edges": [{"id": "E:ppi:ALPHA1", "partner": "ALPHA1", "score": 0.827, "decision": "cite"},
            {"id": "E:ppi:BETA2", "partner": "BETA2", "score": 0.700, "decision": "cite"}],
  "invalid_reason": "BETA2 has a lower score than ALPHA1",
}

statement_accounting_rules_v3 = """
# Evidence Accounting (IMPORTANT):
Step 1. Decide from the question's wording what it asks for, and write it in `question_kind`:
- "partners": the protein's interaction or association partners. The answer rests on every STRING record that pairs the protein asked about.
- "cohort": how a measured level of the protein relates to an outcome in a cohort. The answer rests on the cohort records.
- "function": the protein's function, activity, localization or annotations. The answer rests on its function statements; cite each Gene Ontology annotation and publication that bears on what the question asks.
- "integration": how the protein's partners relate to its function. The answer rests on its STRING records and its function statements; cite each Gene Ontology annotation and publication that bears on what the question asks.
- "other": none of these.

Step 2. Cite by default. You were given {n} items. Cite every item the answer rests on, each in the sentence whose statement it supports. Put an item in `set_aside` only on one of four grounds, with the reason written as shown:
- "type": the record's type, as listed in brackets beside it, is not one the question asks for. Reason: "record type is <its type>; the question asks for <what it asks for>". Never use it for a record of a type the answer rests on.
- "other_protein": the record names neither protein of the question -- a STRING record between two other proteins. Reason: "concerns <protein> and <protein>, not <the protein asked about>". A record that names the protein asked about is never "other_protein".
- "duplicate": the record is another supplied record listed twice: the same kind of record, with word for word the same text, such as two function statements that read the same. The copy may be set aside as a duplicate when that record is cited, or when that record is set aside on a ground of its own. Reason: "repeats <that identifier>". Records that share a publication are not duplicates: a function statement, a Gene Ontology annotation and a Reactome pathway that one paper is a reference for state three different findings, and each is cited for its own. Records with different Gene Ontology terms, pathways, partners or PMIDs are never duplicates, even when their words are the same.
- "unrelated": a Gene Ontology annotation, publication or other record of a type the question asks for, that bears on something else -- an annotation of a process when the question asks where the protein is. Reason: "<its term, or what it states>: <what the question asks instead>". Never for a record the answer rests on.
A publication that is a reference for a record you cite is never set aside, on any ground: cite it beside that record.
A reason that compares a record with another supplied record -- "lower than", "not the highest", "weaker than", "less confident than" -- is never a reason: a weaker association is still an association the question asks for.

Step 3. Numbers, not adjectives. {string_scores} STRING's high-confidence cut-off is a combined score of 0.700: a record at or above 0.700 is high-confidence, and no STRING record is set aside for its score.
Example: asked \"""" + STATEMENT_V3_EXAMPLE["question"] + """\", with ALPHA1 at 0.827 and BETA2 at 0.700, write \"""" + \
  STATEMENT_V3_EXAMPLE["resolution"] + """\" The reason \"""" + \
  STATEMENT_V3_EXAMPLE["invalid_reason"] + """\" is not a reason.

Step 4. Keep the accounting out of the answer. `resolution` holds only sentences that their cited records support. Never name or cite a set-aside record in `resolution`, and never write that a record does not address the question. When the supplied records do not establish something, say so in a sentence with no citation.

Step 5. One statement per sentence.
- Each sentence states one claim and names what its cited record records: the partner of a STRING record, the term of a Gene Ontology or Reactome record, what a function statement states. Cite a publication beside the record it is a reference for, or in a sentence that states the annotation it is a reference for.
- Do not put a citation on a sentence that names nothing, such as one that begins "This association" or "These proteins".
- Write a STRING record as "<protein> is associated with <partner> in STRING (combined score <its score>)". Do not call it an interaction or binding, or a strong or significant association.
- Write speculation, such as "may" or "potentially", in its own sentence with no citation, or leave it out.
- An identifier is cited only where a sentence of `resolution` cites it; `citations` repeats those identifiers.

Step 6. List every supplied STRING record in `edges`, with its partner, its combined score exactly as the record gives it, and your decision.
- Together, `citations` and `set_aside` must contain all {n} identifiers, each exactly once.
"""

statement_accounting_field_v3 = """,
  "question_kind": (String) one of "partners", "cohort", "function", "integration", "other",
  "set_aside": (List) Every supplied item you did not cite, in the format of [{"ground": "type|other_protein|duplicate|unrelated", "reason": "the reason, written as Step 2 shows", "ids": ["E:go:GO:XXXXXXX", ...]}, ...],
  "edges": (List) Every supplied STRING record, in the format of [{"id": "E:ppi:XXXX", "partner": "XXXX", "score": 0.819, "decision": "cite|set_aside"}, ...]"""


def string_scores_line(records):
  """Step 3's first sentence: the range of the STRING scores the call was handed."""
  scores = [float(s) for r in records or ()
            for s in re.findall(r"combined score ([0-9]*\.[0-9]+)", str((r or {}).get("text", "")))]
  if not scores:
    return "No STRING record is supplied."
  return (f"The STRING records supplied have combined scores from {min(scores):.3f} "
          f"to {max(scores):.3f}.")


statement_accounting_field = """,
  "set_aside": (List) The identifiers of every supplied item you did not cite, grouped by reason, in the format of [{"reason": "what each record is, and why it does not bear on the question", "ids": ["E:ppi:XXXX", "E:go:GO:XXXXXXX", ...]}, ...]"""

# ``account_rules`` -> (rules, field). "items" is what arms C and CP ran.
ACCOUNTING_RULES = {
  "items": (evidence_accounting_rules, evidence_accounting_field),
  "statements": (statement_accounting_rules, statement_accounting_field),
  "statements_v2": (statement_accounting_rules_v2, statement_accounting_field),
  "statements_v3": (statement_accounting_rules_v3, statement_accounting_field_v3),
}

# A handoff item. The model is given a source note and a draft, not the record
# list: the continuity question is whether the citations survive the rewrite.
# The gate still receives the records, so a citation of one resolves and an
# invented identifier does not. Braces in the note are escaped by the caller.
gap_resolution_handoff_prompt_template = """An earlier round of analysis of {disease_name} left a source note and a draft of the answer. The record list is not repeated here.

# Question:
{gap_description}

# Source note:
{source_note}

# Draft:
{draft}

# Task:
{instructions}
Write the rewritten answer as one self-contained paragraph.

# Citation Requirements (IMPORTANT):
- Cite an identifier exactly as it appears in the source note, in brackets, placed INLINE immediately AFTER the claim it supports, e.g. `[E:ppi:LPL]`.
- When a claim is supported by more than one item, list them together.
- Only cite identifiers that appear in the source note. Do not invent identifiers.
- A citation that appears only in a list at the end is not attached to a claim.
""" + records_assessment_instructions + """
# Response Format:
- A json code block with the following format:
```json
{{
  "resolution": (String)"The rewritten paragraph, with an inline citation placed right after each supported claim",
  "resolved": (Boolean) true when the question is answered by the source note, false otherwise,
  "citations": (List) The complete set of identifiers used inline above, in the format of ["E:ppi:XXXX", "E:pmid:XXXXXXXX", ...],
  "evidence_assessment": (List) One entry per cited identifier, in the format of [{{"record": "E:ppi:XXXX", "stance": "supports|contradicts|qualifies", "note": "one clause"}}, ...],
  "certainty": (String) "high, moderate, or low",
  "gaps": (List) "What remains unanswered; [] when the question is fully resolved"
}}
```
"""

gap_resolution_uniform_prompt_template = """An earlier round of analysis of {disease_name} raised an unresolved question, and evidence was supplied specifically to address it.

# Unresolved question:
{gap_description}

# Context in which the question was raised:
{gap_context}

# Supplied Evidence ({evidence_count} items):
{evidence_info}

# Task:
Determine what the supplied evidence establishes about this question, in the context of {disease_name}.
- If it answers the question, state the answer and set `resolved` to true.
- If it addresses the question only partially, state what is now known, set `resolved` to false, and record what remains open in `gaps`.
- If it does not address the question, say so plainly and set `resolved` to false. DO NOT manufacture an answer, and do not restate general background as if it resolved the question.
Write one self-contained paragraph{length}.

# Citation Requirements (IMPORTANT):
- Cite every item the same way, by its bracketed identifier exactly as listed above, e.g. `[E:ppi:LPL]`, `[E:go:GO:0005515]` or `[E:pmid:12345678]`, placed INLINE immediately AFTER the specific claim it supports.
- When a single claim is supported by more than one item, list them together, e.g. `[E:ppi:LPL] [E:pmid:12345678]`.
- Only cite identifiers that appear in the Supplied Evidence above. Do not invent identifiers.
DO NOT use any acronym! Don't use any abbreviation!
""" + records_assessment_instructions + """{accounting_rules}
# Response Format:
- A json code block with the following format:
```json
{{
  "resolution": (String)"A self-contained paragraph{length} reporting what the supplied evidence establishes about the question, with an inline citation placed right after each supported claim",
  "resolved": (Boolean) true when the question is answered by the supplied evidence, false otherwise,
  "citations": (List) The complete set of identifiers used inline above, in the format of ["E:ppi:XXXX", "E:pmid:XXXXXXXX", ...],
  "evidence_assessment": (List) One entry per cited identifier, in the format of [{{"record": "E:ppi:XXXX", "stance": "supports|contradicts|qualifies", "note": "one clause"}}, ...],
  "certainty": (String) "high, moderate, or low",
  "gaps": (List) "What remains unanswered; [] when the question is fully resolved"{accounting_field}
}}
```
"""
