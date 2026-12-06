"""Prompts for turning a BioRELAY v1 report into the mechanism layer of a workspace.

Two stages, each checked by the evidence gate in curate_v1.py before it is used:

  Stage A  one call per report section: annotate every cited (or limitation) sentence with its
           conditions: design, human or model, species, compartment, stage, intervention, rescue,
           reported directions, hedging, contrast, limitation. The model never restates a sentence;
           the program keeps the report text verbatim and derives the PMIDs itself.
  Stage B  one call per disease: group the annotated units into mechanisms and axes, draw the
           evidence links, implications and gaps, and list every conflict. Evidence types, study
           counts, references and rescue flags are computed by the program from the units cited.

Templates use string.Template ($name) so the JSON in them needs no escaping.
"""
from string import Template

PROMPT_VERSION = 'biorelay-curation-1'

SYSTEM = """You are an evidence curator for BioRELAY disease workspaces. You convert a narrative, citation-bearing report into structured evidence for an interactive mechanism map.

Ground rules (they override any wish for a tidy story):
1. Use only the report sentences you are given. Do not add studies, genes, numbers, directions, mechanisms or interpretations from your own knowledge.
2. Keep every finding's conditions: what was studied (human cohort, human tissue or biofluid, animal, cell or organoid model), where it was measured (brain region, CSF, plasma, serum, cells), at what disease stage, and whether an intervention was applied.
3. Same protein or process, different findings: keep them apart. Never merge findings that disagree in direction, or that hold only under different conditions, into one statement, and never resolve a disagreement by picking a side. Label it as a conflict or caveat and say which condition differs.
4. Do not complete a mechanism chain the report does not support. A link that rests only on hedged or review statements is a proposal and stays labelled as one.
5. Keep unresolved questions as gaps; do not drop them.
6. Keep the report's hedging ("may", "suggests", "in models", "associated with"). Human observational findings are associations, not causes.
7. Answer with one JSON object and nothing else."""

STAGE_A = Template("""# Task
Annotate the sentences below. They come from the section "$section" of a BioRELAY report on $disease. Each sentence has an id (sid), the PubMed ids it cites and the titles of those papers.

Disease-associated plasma proteins assigned to this section by the analysis: $members

# Return one unit per sentence
- "sids": the sentence ids. Normally one; join two consecutive sids only when the second sentence continues the same study ("In the same mice, ..."), or when a sentence marked "no citation of its own" states the finding that the next sentence's citation supports ("This pattern ...", "Together, these findings ...").
- "design": "primary" (original data), "review" (review, perspective, meta-analysis or narrative synthesis), "mixed" (cites both kinds; list the review PMIDs in "reviewPmids") or "none" (no citation).
- "reviewPmids": cited PMIDs that are reviews or meta-analyses, judged from the paper titles and the sentence.
- "evidence": where the primary data come from: "human" (patients, cohorts, human post-mortem tissue, human biofluids, clinical trials), "model" (animals, cell lines, iPSC-derived cells, organoids, in vitro systems), "both" or "none".
- "species": e.g. "human", "mouse", "rat", "human iPSC", "cell line"; null if not stated.
- "compartment": where it was measured, in the sentence's words ("plasma", "CSF", "hippocampus", "astrocytes"); null if not stated.
- "stage": disease stage if stated ("preclinical", "MCI", "dementia", "cognitively unimpaired"); else null.
- "intervention": what was done to the system, in the sentence's words ("kinase inhibition", "gene knockdown"); null if the study only observed.
- "rescue": true only if the sentence says the intervention reduced, reversed or prevented a disease phenotype.
- "entities": molecules or processes whose change the sentence reports: {"name", "change": "up" | "down" | "none", "where", "effectOf": "disease" | "intervention"}. "change" is "up" or "down" only when the sentence states the direction. "effectOf" is "intervention" when the change is the effect of the intervention, "disease" when it is the change seen with the disease or its risk.
- "process": the biological process, 2-6 words ("axonal transport", "astrocyte reactivity").
- "hedged": true if the sentence uses may, might, could, suggests, possibly, proposed or similar.
- "contrast": true if the sentence itself reports findings that differ by stage, region, compartment, species or direction, or that disagree.
- "limitation": true if the sentence states a limitation or uncertainty of the evidence or of the analysis.

Every sid below must appear in exactly one unit. Do not restate the sentences: the program keeps them verbatim.

# Sentences
$sentences

# Output format (illustration only, not from this report)
{"units": [{"sids": ["S2.5"], "design": "primary", "reviewPmids": [], "evidence": "model", "species": "mouse", "compartment": "hippocampus", "stage": null, "intervention": "kinase inhibition", "rescue": true, "entities": [{"name": "protein X", "change": "down", "where": "hippocampus", "effectOf": "intervention"}], "process": "synaptic plasticity", "hedged": false, "contrast": false, "limitation": false}]}""")

# Keep v1 prompts and their saved response hashes stable.
STAGE_A_V3 = Template(STAGE_A.template.replace('# Sentences',
    'For mixed human and model evidence, add "primaryEvidence" when the individual settings are known. '
    'Map each primary PMID to "human", "model" or "both".\n\n# Sentences'))

STAGE_B = Template("""# Task
Build the mechanism map for $disease from the evidence units below. Each unit is one report sentence, verbatim, with the conditions annotated in the previous step. The program computes evidence types (experimental, human, mixed, hypothesis), primary-study counts, references and rescue flags from the units you cite. Do not write counts.

# Report sections and the disease-associated proteins assigned to each
$sections

# Disease-associated proteins (↑ higher level with higher risk, ↓ higher level with lower risk)
$proteins

# Evidence units
$units

# What to build
1. "mechanisms" (3-8): disease processes that the units support. Each: id ("A1", "A2", "B1"; the letter is its axis), axisId, title (at most 6 words), keywords (2-3 short terms), summary (at most 70 words), sections (only sections that contribute units), proteinIds (only proteins listed for those sections), unitIds (at least one), flag (null or {"kind": "conflict" | "gap" | "caveat", "label": at most 4 words and 28 characters}).
   Put units about different processes in different mechanisms. Do not join processes to make a longer chain.
2. "axes" (2-4): groups of related mechanisms. Each: id ("A", "B"), title (at most 5 words), key (at most 40 words: what the evidence shows and how strong it is), limitation (at most 40 words: the main weakness or open conflict), mechanismIds.
3. "contextNodes": upstream drivers (ids "D1", role "driver") and downstream outcomes (ids "O1", role "outcome") that the units name, such as a pathology acting on a mechanism or cognitive decline. Each: id, role, title (at most 5 words), subtitle (at most 8 words).
4. "evidence": the links of the map, from a driver to a mechanism, from a mechanism to an outcome, or between two mechanisms. Each: id ("E1"), from, to, unitIds (only units of the mechanism the link touches), label (at most 8 words), claim (at most 40 words, built only from the cited units), mark (null or {"kind": "Conflict" | "Gap" | "Caveat", "note": at most 30 words naming what differs or what is missing}), rescueNote (at most 20 words when a cited unit is a rescue, else null).
   - Units that disagree in direction, or that hold under different conditions (species, compartment, stage, region): put them in separate links, or in one link with a Conflict or Caveat mark whose note names the difference. Never write a claim that hides the disagreement.
   - A link whose units are all hedged or reviews is a proposal: write "proposed" in the claim and give it a Gap mark (a Conflict or Caveat mark when its units also disagree).
   - Every mechanism needs at least one link.
5. "implications" (3-6), the therapeutic column: id ("T1"), kind, tag, title (at most 8 words), body (at most 60 words), proteinIds, links ([{"mechanismId", "evidenceId"}], the evidence must touch that mechanism).
   Kinds: "model" (interventions work in models only; tag "Models only"; link evidence that cites a rescue unit), "prognostic" (human biomarker or risk findings; tag "Prognostic, not a target"; link evidence with human units), "explore" (candidates for follow-up; tag "Exploratory"), "caution" (a reading the evidence does not support; tag "Caution"), "gap" (no implication can be drawn yet; tag "Gap").
6. "gaps": open questions. Each: id ("q1"), question (at most 25 words), status ("Not addressed" | "Partial" | "Resolved"), answer (at most 50 words: what the units do and do not show), unitIds (may be empty when not addressed), scope ([{"kind": "mechanism" | "axis" | "protein", "id"}]).
   Turn every contrast or limitation unit into a gap or a mark. "Resolved" needs a primary unit that answers the question.
7. "excluded": units that are not about $disease at all (background biology only): [{"unitId", "reason"}].
8. "conflicts": every disagreement you found: [{"unitIds", "about", "differs": "direction" | "compartment" | "stage" | "species" | "region" | "other"}].

Every unit must appear in at least one mechanism, gap or "excluded".

# Writing rules
- Use the units' own wording for molecule names; no abbreviations the report does not use.
- No numbers unless they appear in the cited units.
- Keep the units' hedging; human observational units support "associated with", not "causes".
- Plain, specific English.

# Output
{"axes": [], "mechanisms": [], "contextNodes": [], "evidence": [], "implications": [], "gaps": [], "excluded": [], "conflicts": []}""")

REVISION = Template("""$prompt

# Your previous answer
$previous

# REQUIRED CORRECTIONS
The evidence gate rejected the answer above for these reasons. Return the complete corrected JSON object.
$issues""")
