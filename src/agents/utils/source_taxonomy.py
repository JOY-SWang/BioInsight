"""Central evidence-source taxonomy for g:Profiler enrichment terms.

Not every enrichment term g:Profiler returns is a biological *pathway*. The
profiler aggregates terms from many resources (Reactome, KEGG, WikiPathways,
Gene Ontology, the Human Phenotype Ontology, the Human Protein Atlas,
transcription-factor / miRNA targets, CORUM complexes ...). Calling all of them
"pathways" is biologically wrong and clutters the pathway ranking with terms
that are really phenotype, expression, disease or regulatory evidence.

This module is the single source of truth for classifying each term into an
*evidence group* so the report can:

  1. group results by evidence type instead of labelling everything "pathway";
  2. rank only genuine pathways / biological processes (``RANKED_GROUPS``);
  3. present the remaining resources as clearly-labelled supporting evidence.

It deliberately depends only on the standard library so it can be imported in
lightweight contexts (HTML rendering, offline post-processing) without pulling
in torch / transformers.
"""

import re

# ── Coarse evidence groups ────────────────────────────────────────────────────
GROUP_PATHWAY = "pathway"
GROUP_BIOPROCESS = "biological_process"
GROUP_MOLECULAR_FUNCTION = "molecular_function"
GROUP_CELLULAR_COMPONENT = "cellular_component"
GROUP_PHENOTYPE = "phenotype"
GROUP_EXPRESSION = "expression"
GROUP_DISEASE = "disease"
GROUP_REGULATORY = "regulatory"
GROUP_COMPLEX = "complex"
GROUP_OTHER = "other"

# Groups that represent genuine pathways / biological processes. Only these feed
# the pathway ranking and the per-pathway literature deep-dive (proposal 2).
RANKED_GROUPS = (GROUP_PATHWAY, GROUP_BIOPROCESS)

# Human-readable label per group (used as section titles / the report column).
GROUP_LABELS = {
    GROUP_PATHWAY: "Biological Pathways",
    GROUP_BIOPROCESS: "Biological Processes",
    GROUP_MOLECULAR_FUNCTION: "Molecular Functions",
    GROUP_CELLULAR_COMPONENT: "Cellular Components",
    GROUP_PHENOTYPE: "Phenotype Associations",
    GROUP_EXPRESSION: "Tissue / Cell Expression",
    GROUP_DISEASE: "Disease Associations",
    GROUP_REGULATORY: "Regulatory Evidence",
    GROUP_COMPLEX: "Protein Complexes",
    GROUP_OTHER: "Other Evidence",
}

# Section ordering for the report: genuine pathways first, supporting evidence
# afterwards.
GROUP_ORDER = [
    GROUP_PATHWAY,
    GROUP_BIOPROCESS,
    GROUP_MOLECULAR_FUNCTION,
    GROUP_CELLULAR_COMPONENT,
    GROUP_COMPLEX,
    GROUP_DISEASE,
    GROUP_PHENOTYPE,
    GROUP_EXPRESSION,
    GROUP_REGULATORY,
    GROUP_OTHER,
]

# Canonical per-resource (group, display label). The display label is the
# "Evidence Type" cell wording.
_KEY_GROUP_LABEL = {
    "REAC": (GROUP_PATHWAY, "Reactome pathway"),
    "WP": (GROUP_PATHWAY, "WikiPathways pathway"),
    "KEGG": (GROUP_PATHWAY, "KEGG pathway"),
    "KEGG_DISEASE": (GROUP_DISEASE, "KEGG disease map"),
    "GO:BP": (GROUP_BIOPROCESS, "GO biological process"),
    "GO:MF": (GROUP_MOLECULAR_FUNCTION, "GO molecular function"),
    "GO:CC": (GROUP_CELLULAR_COMPONENT, "GO cellular component"),
    "HP": (GROUP_PHENOTYPE, "Human Phenotype Ontology term"),
    "HPA": (GROUP_EXPRESSION, "Human Protein Atlas expression"),
    "TF": (GROUP_REGULATORY, "Transcription-factor motif"),
    "MIRNA": (GROUP_REGULATORY, "miRNA target set"),
    "CORUM": (GROUP_COMPLEX, "CORUM protein complex"),
}

SOURCE_LABELS = {key: lbl for key, (grp, lbl) in _KEY_GROUP_LABEL.items()}

# Reverse map: a previously-rendered descriptive label back to (group, label).
# Lets us re-classify a report whose "Evidence Type" column already holds the
# descriptive label instead of the raw g:Profiler source code.
_LABEL_TO_KEY = {lbl.lower(): key for key, (grp, lbl) in _KEY_GROUP_LABEL.items()}

# Native term-id prefix → resource key, for inferring the resource when the
# source string is missing or unrecognized (GO branches cannot be inferred from
# the id alone and rely on the source string / label instead).
_NATIVE_PREFIX_KEY = [
    ("REAC:", "REAC"),
    ("R-HSA-", "REAC"),
    ("WP:", "WP"),
    ("HP:", "HP"),
    ("HPA:", "HPA"),
    ("TF:", "TF"),
    ("MIRNA:", "MIRNA"),
    ("MIR", "MIRNA"),
    ("CORUM:", "CORUM"),
]


def _kegg_code(native):
    """Return the zero-padded KEGG map number from a native id, else None."""
    m = re.search(r"KEGG:0*(\d+)", str(native or ""))
    return m.group(1).zfill(5) if m else None


def is_kegg_disease_map(native):
    """KEGG map 05xxx = Human Diseases, 07xxx = Drug Development.

    These are curated disease / drug maps, not signaling or metabolic pathways,
    so they should not be ranked as pathways (proposal 2's KEGG caveat).
    """
    code = _kegg_code(native)
    return bool(code) and (code.startswith("05") or code.startswith("07"))


def _key_from_source(src_upper):
    """Map a raw g:Profiler source code to a resource key (KEGG handled later)."""
    if src_upper == "REAC":
        return "REAC"
    if src_upper in ("WP", "WIKIPATHWAYS"):
        return "WP"
    if src_upper == "KEGG":
        return "KEGG"
    if src_upper in ("GO:BP", "GOBP"):
        return "GO:BP"
    if src_upper in ("GO:MF", "GOMF"):
        return "GO:MF"
    if src_upper in ("GO:CC", "GOCC"):
        return "GO:CC"
    if src_upper in ("HP", "HPO"):
        return "HP"
    if src_upper == "HPA":
        return "HPA"
    if src_upper == "TF":
        return "TF"
    if src_upper in ("MIRNA", "MIR"):
        return "MIRNA"
    if src_upper == "CORUM":
        return "CORUM"
    return None


def _resolve_key(source, native):
    """Resolve a resource key from the source string (code or descriptive label)
    or, failing that, from the native term-id prefix."""
    src = str(source or "").strip()
    # 1) raw source code
    key = _key_from_source(src.upper())
    if key:
        return key
    # 2) a previously-rendered descriptive label (e.g. "Reactome pathway")
    key = _LABEL_TO_KEY.get(src.lower())
    if key:
        return key
    # 3) infer from the native term-id prefix
    nat = str(native or "").strip().upper()
    for prefix, k in _NATIVE_PREFIX_KEY:
        if nat.startswith(prefix):
            return k
    return None


def classify_term(source, native=""):
    """Classify one enrichment term.

    Returns ``(evidence_group, source_label)``. Robust to three input forms for
    ``source``: the raw g:Profiler code (``"WP"``), a previously-rendered
    descriptive label (``"WikiPathways pathway"``), or nothing (in which case the
    ``native`` term-id prefix is used).
    """
    key = _resolve_key(source, native)
    if key == "KEGG":
        key = "KEGG_DISEASE" if is_kegg_disease_map(native) else "KEGG"
    if key and key in _KEY_GROUP_LABEL:
        return _KEY_GROUP_LABEL[key]
    src = str(source or "").strip()
    return GROUP_OTHER, (src or "Other")


def is_pathway_source(source, native=""):
    """True when the term belongs to a ranked pathway / biological-process group."""
    group, _ = classify_term(source, native)
    return group in RANKED_GROUPS


def group_label(group):
    return GROUP_LABELS.get(group, GROUP_LABELS[GROUP_OTHER])


def annotate_dataframe(df):
    """Add evidence-type columns to a g:Profiler results DataFrame.

    Adds: ``evidence_group`` (coarse constant), ``evidence_label`` (fine-grained
    resource label), ``group_label`` (human group title) and ``is_pathway``
    (bool, True for ranked pathway / biological-process groups).
    """
    if df is None or len(df) == 0:
        return df

    natives = df["native"].tolist() if "native" in df.columns else [""] * len(df)
    sources = df["source"].tolist()

    groups, labels = [], []
    for src, native in zip(sources, natives):
        grp, lbl = classify_term(src, native)
        groups.append(grp)
        labels.append(lbl)

    out = df.copy()
    out["evidence_group"] = groups
    out["evidence_label"] = labels
    out["group_label"] = [group_label(g) for g in groups]
    out["is_pathway"] = [g in RANKED_GROUPS for g in groups]
    return out
