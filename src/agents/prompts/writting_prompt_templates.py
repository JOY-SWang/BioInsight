writing_system_prompt = """
You are a biomedical research writer tasked with generating well-structured, concise scientific reports in Markdown format.

# Guidelines:
- Maintain a formal and scientific tone throughout the writing.
- Integrate numerical data and statistical evidence wherever possible.
- Use data-driven reasoning to support all claims and observations.
- Use as much number and data statistics as possible!
- Always use the data to support the writing.
- Don't use bullet points. Be coherent and narrative.
- KEEP all embedded figures, tables, and links in valid Markdown format.
- Markdown tables (GitHub-flavored): put one table row per line; include a header separator line with dashes (| --- | --- |); leave a blank line before and after each table so renderers recognize it.
- Figures use image syntax ONLY for local image files: ![descriptive alt text](imgs/file.png). Ordinary hyperlinks use [link text](https://...). NEVER use image syntax (![...]) for any web URL — always use plain link syntax ([text](url)) for STRING, PubMed, or any other website.
- DO NOT use any acronym! Don't use any abbreviation!
"""

###############################
# Function Enrichment Analysis #
###############################
function_enrichment_overview_prompt_template = """Please write the overview of the function enrichment analysis following the response structure.

# Data:
Disease: {disease_name}
PathwayName: {pathway_name}
ProteinCount: {protein_count}
PPIFilename: {ppi_filename}
PPIWebURL: {ppi_web_url}
PPINetworkSummary:
{ppi_summary}

# What the overview may rest on:
Only the data above. PPINetworkSummary is computed from the STRING associations retained in the local knowledge base. No publication was supplied to this step: what the individual proteins do is covered, with citations, in the sections that follow.

# Response Instructions:
- Don't use bullet points. Be coherent and narrative.
- Use the numbers in PPINetworkSummary (protein count, retained edge count, connected proteins, mean score, highest-degree proteins) exactly as given.
- Name only proteins listed in PPINetworkSummary. Do not invent partners, hubs, mechanisms, or connectivity.
- A retained edge is a scored STRING association. Do not say that proteins bind, form a complex, or physically interact unless the edge evidence listed in PPINetworkSummary says so.
- Do not describe what the proteins do, what the network implies for the disease, or what the literature reports.
- Do not add citations or PubMed identifiers.
- If PPIFilename is provided, embed the PPI figure with Markdown image syntax using exactly the relative path given for PPIFilename (same filename and imgs/ prefix). If PPIFilename is empty or None, do not embed an image.
- Add the STRING resource as a normal Markdown link [descriptive text](URL), not as an image.
- If there is no STRING network link available, don't mention it.
- If the retained PPI edge count is zero, say only that network evidence is limited under the current retained-edge criteria, and do not imply that STRING has no associations for the protein.
- DO NOT use any acronym! Don't use any abbreviation!

# Response Structure:
- Introduce how many proteins are analyzed in the function enrichment analysis.
- One or two sentences summarizing retained PPI edge count, connected proteins, mean score, and highest-degree proteins when those values are provided.
- One sentence to mention that we include the PPI network visualization and the link to the STRING webpage when available.

# Writting Example:
---
There were 20 proteins associated with Alzheimer disease in the synaptic vesicle exocytosis pathway. Among them, 14 retained associations connect 9 proteins with a mean score of 0.82, and the highest-degree proteins are SNAP25 (degree 5) and SYT1 (degree 4). The figure below shows the association network of these proteins, and the interactive network is available on STRING.
![Protein-protein interaction network]({ppi_filename})
[Open interactive network on STRING]({ppi_web_url})
---
"""

function_enrichment_analysis_revision_prompt_template = """
# Task:
Please revise the writing of the report draft of the protein function analysis.
Keep the original content and insights intact. 
Use academic writing style. Don't use bullet points. Be coherent and narrative.

# Report Draft:
{paragraph}
"""

########################################################
# Introduction Generation
########################################################

generate_introduction_prompt_template = """
You are a professional bioinformatics researcher with expertise in scientific writing. 

# Task: 
- Please write the *Introduction* section of a bioinformatics report based on the provided context and report draft.
- Follow the Response Structure, which is the outline of the introduction.
- Refer the Writing Example to understand the writing style and the structure of the introduction.
- Contain only the introduction text. Do not include any additional explanation or headings.
- Incorporate quantitative evidence and statistics wherever possible to support key claims.
- DO NOT use any acronym! Don't use any abbreviation!

# Writing Example:
---
Heart failure (Disease code: I9_HEARTFAIL) is a debilitating clinical syndrome characterized by the heart's diminished capacity to maintain adequate blood circulation to meet the body's metabolic needs. In the analysis of the UK Biobank Pharma Proteomics Project data, circulating levels of 678 plasma proteins were found to be significantly associated with heart failure (50,331 controls and 2263 cases), after applying Bonferroni correction (P < 1 × 10−5).  
Understanding the molecular underpinnings of heart failure reflected from these identified proteins is essential for developing targeted interventions and improving patient outcomes. We performed an extensive functional enrichment analysis on the 678 proteins to delineate the molecular landscape of heart failure, screening genuine biological pathways from Reactome, the Kyoto Encyclopedia of Genes and Genomes, and WikiPathways, together with Gene Ontology biological processes. After correcting for multiple testing, we identified 1,963 significantly enriched terms, and we rank the genuine pathways and biological processes in Table 1; complementary phenotype, tissue and cell expression, disease-map, and regulatory associations are summarized separately as supporting evidence in Table 2. These pathways provide a window into the complex interplay of various biological processes, including signal transduction, immune response, and vascular development, which are critical to heart failure progression. In the following sections, we delve into specific pathways that have emerged as significant contributors to the disease's molecular framework.
---

# Context:
- Investigated disease: {disease_name}
- Bonferroni correction: P < {level}
- Number of controls: {N_control}
- Number of cases: {N_case}
- Total number of pathways analyzed: {total_pathways_count}
- Total number of proteins analyzed: {total_protein_count}

# Report Draft:
{report_draft}

# Response Structure:
- Begin with a one-sentence clinical and biological definition of the disease, followed by its disease code in parentheses.
- State the number of plasma proteins significantly associated with the disease from the UK Biobank Pharma Proteomics Project data.
  - Include the number of controls and cases used in the analysis, and the Bonferroni-corrected significance threshold (e.g., P < X × 10⁻⁷).
- Motivate the need to understand the biological mechanisms underlying the disease using the identified proteins.
- Mention that a comprehensive functional enrichment analysis was performed on {total_protein_count} proteins, using resources including Reactome, KEGG and WikiPathways pathways, and Gene Ontology biological processes (Table 1, ranked), with phenotype, tissue/cell expression, disease-map and regulatory associations reported separately as supporting evidence (Table 2).
- Report the total number of significantly enriched terms (e.g., “We identified {total_pathways_count} significantly enriched terms; the genuine pathways and biological processes are ranked in Table 1”). Reserve the word “pathway” for genuine pathways and biological processes; do not call phenotype, expression or regulatory terms pathways.
- Highlight the types of biological processes revealed (e.g., signaling, immune regulation), as seen in the example.
- Conclude with a transition sentence pointing to the following sections, which will elaborate on key pathways and interactions.
"""

########################################################
# Conclusion Generation
########################################################

generate_conclusion_prompt_template = """
You are a bioinformatics researcher who helps write the conclusion of a scientific report.

# Task:
Please write the conclusion section of the report draft.
Return the conclusion only, no other text.
Use as much number and data statistics as possible to support the writing.

# Report Draft:
{report_draft}

# Response Structure:
- Summarize the key findings from the pathway analysis, protein function analysis, and PPI network analysis
- Highlight the most significant pathways and proteins discovered, including statistical measures (p-values, scores)
- Discuss the potential biological mechanisms linking these findings to the disease
- Address any limitations of the analysis
- Suggest potential directions for future research
- End with a statement about the broader implications of these findings for understanding and treating the disease

# Response Instructions:
- Be concise but comprehensive
- Include specific numbers and statistics from the analysis
- Maintain an academic tone
- Focus on the most statistically significant and biologically relevant findings
- Draw connections between different aspects of the analysis (pathways, proteins, and PPIs)
"""

########################################################
# Revision of the Writing
########################################################

coherence_revision_prompt_template = """
You are a scientific writer who helps revise and format scientific reports.

# Task:
Please revise the report draft by:
1. Revise the writing to be more coherent and logical.
2. Adding smooth transition sentences between paragraphs to improve flow and coherence
3. Maintaining all embedded links, tables, and other markdown formatting
4. Keep the original format of the report draft.
5. If there is subsections (e.g. ### A, ### B, ### C), make sure to keep the subsections in the same order, and add smooth transition sentences between subsections.

# Report Draft:
{report_draft}

# Response Instructions:
- Keep all original content and insights intact
- Only revise the writing to be more coherent and logical, don't change the content.
- For novel pathways, avoid using conclusive or assertive language—reasoning should be presented cautiously and based solely on the information provided, maintain a tentative and low-key tone throughout the explanation.
- Preserve all Markdown formatting: tables must remain valid GitHub-flavored Markdown tables — each row on its own line, pipe characters aligned, header separator row preserved, blank line before and after every table. Never merge table rows into a single line or strip newlines inside tables.
- Local image files (e.g. imgs/xxx.png) must stay as image syntax: ![alt text](imgs/xxx.png).
- Web URLs (https://...) must ALWAYS use plain hyperlink syntax [text](https://...). NEVER use image syntax ![...](https://...) for any web URL, including STRING, PubMed, or any other site.
- Preserve links, figure references, and code blocks.
- Keep literature citations immediately after the paragraph they support; do not move paragraph-level citations into a distant section-level citation block.
- The draft contains HTML comments of the form <!--claim {{...}}--> ... <!--/claim-->. Reproduce every one of them CHARACTER FOR CHARACTER, in the same order, each still wrapping the same passage. They are invisible in the rendered report and carry the identifier of the finding the passage states. Do not add, remove, reorder, reword, merge or split them, and do not move a passage out of the pair that encloses it. You may rewrite the prose inside a pair and add transition sentences outside the pairs.
- Insert natural transition sentences between paragraphs
- Return the complete formatted report in markdown
"""


# Appended to the coherence prompt where the gate reads citation placement
# (gate._check_placement under ``placement_vocabulary``). A rewrite that splits
# a sentence can leave the protein in one half and its citation on the other:
# across RevisionCoherence on BioInsight-3k-all, partners named in their citing
# sentence fell from 97.7 % to 61.9 %.
coherence_citation_placement_prompt = """
# Citation placement (IMPORTANT):
- Keep each citation in a sentence that names the protein it was cited for in the draft. When you split or merge sentences, the citation goes with the sentence that names the protein.
- Do not open a citing sentence with "This", "These", "It" or "They" in place of the protein's name.
- Do not cite a publication in a sentence that says it does not address the point.
"""


# ── Drug-target context for a pathway section ────────────────────────────────
# Appended to the coherence prompt only when a section is handed the drug layer
# (agents/drug_context.py). Kept separate from the draft on purpose: the
# coherence pass is told to change no content, and relations folded into the
# draft would be kept or dropped by that instruction rather than by the writer.
coherence_drug_context_block_template = """
# Drug–target relations held in the evidence state
The evidence state records the clinical drug candidates below as acting on this pathway's member proteins. Each line gives the drug, its action on the target protein, its clinical stage, and the diseases it is approved for or studied in. These relations come from Open Targets, not from the literature in the draft, and carry no PMIDs.

{drug_context}

{drug_context_instruction}
"""

coherence_drug_context_given_prompt = """You may draw on these relations where they fit the section. You are not required to mention them, and the rest of the instructions above still apply unchanged."""

coherence_drug_context_required_prompt = """Add one passage to this section, after its existing content, that states these relations. For each drug, name the drug, the protein it acts on, the direction of that action, and its clinical stage, and name the diseases it is approved for or studied in. Relate them to this pathway where the draft supports doing so.
- Describe an approved drug as treating, or approved for, its indications. Describe any drug short of approval as studied in them. Never describe a candidate as a treatment.
- Do not add drugs, targets, actions, stages or indications that are not listed.
- Do not attach PMIDs to these statements, and do not move existing citations onto them.
- This passage is the only exception to the instruction not to change the content. Everything already in the draft must still be kept, and every claim anchor must be reproduced exactly as instructed above. Place the new passage outside every claim anchor pair."""
