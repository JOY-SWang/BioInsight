from .Agent import *
from .utils.planning_utils import *
from .prompts.planning_prompt_templates import *
from .utils.pathway_ranking import (
    select_top_pathways_for_report,
    select_supporting_evidence,
)
from .utils.source_taxonomy import annotate_dataframe

__init__ = """"""

class PlanningAgent(Agent):
  def __init__(self, model, **kwargs):
    super().__init__("PlanningAgent", model, **kwargs)
    # symbol -> Ensembl gene id, populated by act() from the g:Profiler response.
    self.ensembl_by_symbol = {}
    
  def get_agent_info(self):
    info = """
    - Objective: Profile the protein by pathway, and select the top 10 pathway for following steps.
    - Tool: gProfiler, PubMed, Semantic Scholar
    - Task:
      - profile protein list with given tool (gProfiler), and group by pathway
      - collaborate with query agent to rank pathways (PubMed + Semantic Scholar combined search)
      - rank by journal-weighted relevance, semantic similarity, and citation impact
      - select the top pathways and associate proteins, each group run the query and reasoning.
    """
    for line in info.split("\n"):
      print("|", line)
    return info
  
  # Not used by run.py or scalability_analysis.py; kept only for the legacy
  # MultiAgentSystem.py. A model-written name varied between runs and, told to
  # be one word, produced "kidneydisease", which emptied 91 % of the kidney
  # PubMed queries. Name diseases with agents/disease_names.py instead.
  def sanitize_disease_name(self, disease_name):
    return self.t2t_generate(sanitize_disease_name_prompt_template.format(disease_name=disease_name), "You are a helpful assistant.")
  
  def enrich_disease_description(self, disease_trait):
    enriched_description = self.t2t_generate(prompt_template.format(disease_trait=disease_trait), "You are a helpful assistant.")
    return enriched_description
  
  def rank_pathways(self, pathway_descriptions, disease_trait):
    enriched_description = self.enrich_disease_description(disease_trait)
    tfidf_scores = rank_pathways_tfidf(pathway_descriptions, enriched_description)
    biobert_scores = rank_pathways_biobert(pathway_descriptions, enriched_description)
    combined_scores = {}
    for desc in pathway_descriptions:
        combined = (tfidf_scores.get(desc, 0) + biobert_scores.get(desc, 0)) / 2
        combined_scores[desc] = combined
    return enriched_description, combined_scores.items()
  
  def select_top_pathways(self, df, top_count=3):
    # ``score`` is a lower-is-better ranking cost computed from literature
    # relevance and g:Profiler significance. Keep the source-balanced selection,
    # but never display the highest-cost, least-supported terms first.
    return select_top_pathways_for_report(df, top_count)

  
  def act(self, protein_list, disease_trait, query_agent=None):
    print("-| Planning")
    proteins = sanitize_protein_list(protein_list)
    print("  --| Run g:Profiler")
    result, significant_df, ensembl_by_symbol = run_gprofiler_query(proteins)
    # Retained so the orchestrator can give every gene a resolvable identifier
    # in the shared evidence state instead of a bare symbol.
    self.ensembl_by_symbol = ensembl_by_symbol
    print("  --| Classify Enrichment Terms by Evidence Type")
    significant_df = annotate_dataframe(significant_df)
    print("  --| Filter Fundamental Pathways")
    significant_df = filter_fundamental_pathways(significant_df)
    print("  --| Merge Human Protein Atlas Terms (same tissue + cell type)")
    significant_df = merge_hpa_terms(significant_df)
    print("  --| Merge Highly Overlapping Terms (same resource, shared genes)")
    significant_df = merge_overlapping_terms(significant_df)
    print("  --| Filter Duplicate Pathways (near-identical names, same evidence type)")
    significant_df = filter_duplicate_pathways(significant_df)
    print("  --| Rank Pathways by Literature Relevance (PubMed + Semantic Scholar)")
    ranked_significant_pubmed_df = rank_pathways_by_pubmed_relevance(significant_df, disease_trait, query_agent)
    ranked_significant_pubmed_df = annotate_dataframe(ranked_significant_pubmed_df)

    top_count = 2
    top_pathways = self.select_top_pathways(ranked_significant_pubmed_df, top_count)
    print(f"  --| Select Top {top_count} Pathways / Biological Processes per resource")
    print(f"      ---| Total: {len(top_pathways)} ranked pathway terms selected.")
    for label in top_pathways["evidence_label"].unique():
      print(f"      ---| {label}: {len(top_pathways[top_pathways['evidence_label'] == label])} terms")

    supporting_evidence = select_supporting_evidence(ranked_significant_pubmed_df, per_group=3)
    if supporting_evidence is not None and not supporting_evidence.empty:
      print("  --| Select Supporting (non-pathway) Evidence by Type")
      for grp in supporting_evidence["group_label"].unique():
        print(f"      ---| {grp}: {len(supporting_evidence[supporting_evidence['group_label'] == grp])} terms")

    return ranked_significant_pubmed_df, top_pathways, supporting_evidence
