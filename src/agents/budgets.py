"""Declared display budgets and retention thresholds.

Two kinds of limit shrink what a run carries, and they are not the same thing:

  A **threshold** is a retention criterion. An item below it was judged not
  relevant enough, and dropping it is a finding about that item.

  A **budget** is a display limit. An item beyond it was not judged at all; it
  was ranked below the cut. Dropping it says nothing about the item.

Conflating them makes a faithfulness number incomparable across systems. If part
of an omission rate is a top-N cut that this system declares and a baseline does
not apply, the two rates measure different things: ours mixes declared truncation
with failure, theirs is failure only. So every budget here is

  *enumerable*   listed below, with the value the code actually uses, and
  *recoverable*  applied through ``apply_budget``, which returns what it kept AND
                 what it set aside, so the omitted set is never merely absent.

An omission inside a declared budget is reported as ``L.budgeted_omission``
(a warning); an omission with no declared reason stays ``L.publication_dropped``
or ``L.entity_dropped`` (an error). Only the latter is comparable across systems.

Values mirror the defaults in the code, which remain the authority; this module
is the registry that makes them countable in one place. Pure stdlib, so the gate
can import it.
"""

from dataclasses import dataclass

__all__ = [
    "Budget", "Threshold", "DECLARED_BUDGETS", "DECLARED_THRESHOLDS",
    "apply_budget", "budget_value", "declared_report",
]


@dataclass(frozen=True)
class Budget:
    """A display limit: how many of an already-ranked set are carried forward."""

    name: str
    value: int
    limits: str          # what is being counted
    applied_in: str      # where the cut happens


@dataclass(frozen=True)
class Threshold:
    """A retention criterion: what an item must satisfy to be carried at all."""

    name: str
    value: float
    criterion: str
    applied_in: str


# --- budgets: ranked-then-cut ------------------------------------------------
DECLARED_BUDGETS = (
    # Search
    Budget("packet_max_items", 20, "publications per evidence packet B_q",
           "planning_utils.PACKET_MAX_ITEMS"),
    Budget("pubmed_request", 30, "PubMed candidates requested per query",
           "planning_utils.retrieve_evidence_packet"),
    Budget("pubmed_request_ranking", 50, "PubMed candidates per enrichment term",
           "planning_utils.rank_pathways_by_pubmed_relevance"),
    Budget("s2_request", 20, "Semantic Scholar candidates requested per query",
           "planning_utils.retrieve_evidence_packet"),
    Budget("s2_request_ranking", 30, "Semantic Scholar candidates per term",
           "planning_utils.rank_pathways_by_pubmed_relevance"),
    # Planning
    Budget("gprofiler_per_source", 20, "enrichment terms kept per resource",
           "planning_utils.run_gprofiler_query"),
    Budget("ranked_terms_per_resource", 2, "ranked pathway terms per resource",
           "PlanningAgent.act (top_count)"),
    Budget("supporting_terms_per_group", 3, "supporting terms per evidence group",
           "planning_utils.select_supporting_evidence (per_group)"),
    # Reasoning
    Budget("ppi_clusters", 2, "protein clusters reported per term",
           "QueryAgent.act Cluster (k)"),
    Budget("ppi_top_pairs", 8, "association edges shown in the PPI summary",
           "query_utils.summarize_ppi_data (max_pairs)"),
    Budget("ppi_hubs", 5, "hub proteins shown in the PPI summary",
           "query_utils.summarize_ppi_data (max_hubs)"),
    Budget("ppi_components", 4, "connected components shown in the PPI summary",
           "query_utils.summarize_ppi_data (max_components)"),
    Budget("proteins_per_call", 12,
           "proteins analysed in one Protein_Function_Analysis call; a longer "
           "list is split, so none is chosen away by the model",
           "run.PROTEINS_PER_CALL"),
    Budget("unassigned_proteins", 20,
           "most significant input proteins analysed outside every analysed "
           "pathway; the rest are declared not analysed in R and in S*",
           "run.UNASSIGNED_PROTEINS"),
    Budget("function_publications", 8,
           "FUNCTION-tagged citations per protein function record "
           "(identifiers inline in the function text are never capped)",
           "query_utils._function_publication_ids (max_publications)"),
    # Search-Reasoning loop
    Budget("requests_per_iteration", 4, "open gaps pursued per iteration",
           "run._run_search_reasoning_iterations"),
    Budget("iterations", 5, "Search-Reasoning iterations (a cap: the loop also stops on an iteration that adds no publication)",
           "run.run (max_iterations)"),
    Budget("evidence_requests", 40,
           "proteins with no publication of their own searched for evidence, "
           "most significant first",
           "run.run (evidence_requests)"),
    # Visualization projection D
    Budget("projection_terms", 10, "enrichment terms rendered in D",
           "generate_v3.build_info_from_state (top_n)"),
    Budget("projection_proteins", 80, "proteins entering the D interaction pool",
           "generate_v3 (ppi_pool)"),
    Budget("drug_indications", 12,
           "indications carried per drug-target edge",
           "state.DRUG_INDICATION_BUDGET"),
    Budget("drug_context_per_section", 12,
           "drug-target edges handed to the writer per pathway section",
           "drug_context.DRUG_CONTEXT_BUDGET"),
    Budget("drug_context_indications", 3,
           "indications per drug edge in the writer's drug context",
           "drug_context.DRUG_CONTEXT_INDICATIONS"),
    Budget("projection_drugs", 40, "drug nodes rendered in the main D view",
           "generate_v3.PROJECTION_MAX_DRUGS"),
    Budget("projection_indications", 30,
           "indication diseases rendered in the main D view",
           "generate_v3.PROJECTION_MAX_INDICATIONS"),
    Budget("projection_edges", 120, "association edges rendered in the main D view",
           "generate_v3.PROJECTION_MAX_EDGES"),
)

# --- thresholds: judged and rejected ----------------------------------------
DECLARED_THRESHOLDS = (
    Threshold("packet_relevance", 0.25, "f(q,a) >= tau to enter a packet",
              "planning_utils.PACKET_RELEVANCE_THRESHOLD"),
    Threshold("enrichment_significance", 0.05, "g:Profiler FDR-corrected p",
              "planning_utils.run_gprofiler_query (user_threshold)"),
    Threshold("term_size_min", 10, "enrichment term gene-set size lower bound",
              "planning_utils.filter_fundamental_pathways"),
    Threshold("term_size_max", 500, "enrichment term gene-set size upper bound",
              "planning_utils.filter_fundamental_pathways"),
    Threshold("term_gene_overlap", 0.7,
              "Jaccard overlap above which same-resource terms merge",
              "planning_utils.merge_overlapping_terms"),
    Threshold("term_name_similarity", 0.98,
              "name similarity above which same-type terms are deduplicated",
              "planning_utils.filter_duplicate_pathways"),
)

_BY_NAME = {budget.name: budget for budget in DECLARED_BUDGETS}


def budget_value(name):
    """The declared value, or None when the name is not registered."""
    budget = _BY_NAME.get(name)
    return budget.value if budget is not None else None


def apply_budget(items, limit):
    """``(kept, omitted)`` for an already-ordered sequence.

    Returning the complement is the point. A bare ``items[:limit]`` leaves the
    omitted items merely absent, and an absent item is indistinguishable from a
    lost one -- which is exactly the distinction the gate has to make. With the
    complement in hand the omission is recoverable: the caller declares it, the
    gate reports it as budgeted, and only unexplained absences stay errors.
    """
    items = list(items)
    if limit is None or limit < 0 or len(items) <= limit:
        return items, []
    return items[:limit], items[limit:]


def declared_report():
    """Every declared limit, for the run record and the paper's parameter table."""
    return {
        "budgets": [
            {"name": b.name, "value": b.value, "limits": b.limits,
             "applied_in": b.applied_in} for b in DECLARED_BUDGETS],
        "thresholds": [
            {"name": t.name, "value": t.value, "criterion": t.criterion,
             "applied_in": t.applied_in} for t in DECLARED_THRESHOLDS],
    }
