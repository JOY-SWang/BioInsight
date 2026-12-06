"""Shared pathway ranking helpers."""

import pandas as pd

from .source_taxonomy import (
    RANKED_GROUPS,
    GROUP_ORDER,
    annotate_dataframe,
)


def _ensure_annotated(df):
    if "evidence_group" not in df.columns:
        return annotate_dataframe(df)
    return df


def select_top_pathways_for_report(df, top_count=2):
    """Select source-balanced top *pathways* (and biological processes).

    Only genuine pathway / biological-process terms (``RANKED_GROUPS``) are
    ranked here -- phenotype, expression, disease, regulatory and other evidence
    are handled separately by :func:`select_supporting_evidence`. Within the
    ranked terms we still balance across resources (Reactome / KEGG /
    WikiPathways / GO biological process) and order by lower-is-better score.
    """
    if df is None or df.empty:
        return df

    ranked = _ensure_annotated(df.copy())
    ranked = ranked[ranked["evidence_group"].isin(RANKED_GROUPS)].copy()
    if ranked.empty:
        return ranked

    ranked["score"] = pd.to_numeric(ranked["score"], errors="coerce")
    ranked["p_value"] = pd.to_numeric(ranked["p_value"], errors="coerce")
    ranked = ranked.sort_values(
        by=["score", "p_value"],
        ascending=[True, True],
        na_position="last",
    )
    # Balance across the fine-grained resource (so a KEGG disease map removed
    # earlier does not let one resource dominate).
    selected = ranked.groupby("evidence_label", sort=False).head(top_count).copy()
    selected = selected.sort_values(
        by=["score", "p_value"],
        ascending=[True, True],
        na_position="last",
    )
    return selected.reset_index(drop=True)


def select_supporting_evidence(df, per_group=3):
    """Select top non-pathway evidence terms, grouped by evidence type.

    Returns a frame containing the best ``per_group`` terms for each
    non-ranked evidence group (phenotype, expression, disease, regulatory,
    molecular function, cellular component, complex, ...), ordered by the same
    lower-is-better score, with groups in :data:`GROUP_ORDER`.
    """
    if df is None or df.empty:
        return df

    annotated = _ensure_annotated(df.copy())
    supporting = annotated[~annotated["evidence_group"].isin(RANKED_GROUPS)].copy()
    if supporting.empty:
        return supporting

    supporting["score"] = pd.to_numeric(supporting["score"], errors="coerce")
    supporting["p_value"] = pd.to_numeric(supporting["p_value"], errors="coerce")
    supporting = supporting.sort_values(
        by=["score", "p_value"], ascending=[True, True], na_position="last"
    )
    selected = supporting.groupby("evidence_group", sort=False).head(per_group).copy()

    order = {g: i for i, g in enumerate(GROUP_ORDER)}
    selected["_order"] = selected["evidence_group"].map(lambda g: order.get(g, 99))
    selected = selected.sort_values(
        by=["_order", "score", "p_value"], ascending=[True, True, True], na_position="last"
    ).drop(columns="_order")
    return selected.reset_index(drop=True)
