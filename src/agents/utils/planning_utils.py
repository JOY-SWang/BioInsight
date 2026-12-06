import re
import ast
import json
import copy
import requests
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .source_taxonomy import annotate_dataframe
from .search_query import build_query_ladder, strip_epistemic_frame
from ..budgets import apply_budget

import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from tqdm import tqdm

# BioBERT, for E(q,a) and the name-similarity merge. Loaded on first use, not at
# import: every reported run loaded it at import from one machine's absolute path,
# so importing run.py (and every test that does) failed on any other machine.
#
# BIORELAY_BIOBERT_MODEL names a local directory or a Hugging Face model id. The
# default is the model the runs used, pinned to the commit whose files the local
# copy held: the same four files, pytorch_model.bin sha256 21cf2141...c787.
BIOBERT_MODEL_ENV = "BIORELAY_BIOBERT_MODEL"
BIOBERT_DEFAULT_MODEL = "dmis-lab/biobert-base-cased-v1.1"
BIOBERT_DEFAULT_REVISION = "924f12e0c3db7f156a765ad53fb6b11e7afedbc8"
_biobert = None


class BioBERTUnavailable(RuntimeError):
  """The configured BioBERT could not be loaded.

  Never absorbed by the keyword-only fallbacks below. A missing model used to
  stop the import; if it turned into a fallback instead, a run on a machine
  without the model would rank its pathways and publications differently from
  every reported run and say so in one printed line.
  """


def biobert_source():
  """(name, revision) of the BioBERT this process loads: the env var, else the pinned default."""
  name = os.environ.get(BIOBERT_MODEL_ENV, "").strip() or BIOBERT_DEFAULT_MODEL
  return name, (BIOBERT_DEFAULT_REVISION if name == BIOBERT_DEFAULT_MODEL else None)


def _load_biobert():
  global _biobert
  if _biobert is None:
    name, revision = biobert_source()
    try:
      import torch
      from transformers import AutoTokenizer, AutoModel
      kwargs = {}
      if revision:
        # The pinned commit holds pytorch_model.bin only. Asked for nothing in
        # particular, transformers loads it, then starts a background thread that
        # fetches a bot's safetensors conversion from another commit (433 MB that
        # nothing reads). Ask for the .bin, and leave the conversion off.
        os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "true")
        kwargs = {"revision": revision, "use_safetensors": False}
      tokenizer = AutoTokenizer.from_pretrained(name, revision=revision) if revision else AutoTokenizer.from_pretrained(name)
      model = AutoModel.from_pretrained(name, **kwargs)
    except Exception as exc:
      raise BioBERTUnavailable(
          f"BioBERT could not be loaded from {name!r}"
          + (f" at revision {revision}" if revision else "")
          + f" ({type(exc).__name__}: {exc}). Set {BIOBERT_MODEL_ENV} to a local copy of "
          f"{BIOBERT_DEFAULT_MODEL}, or allow the download from Hugging Face.") from exc
    _biobert = (torch, tokenizer, model)
  return _biobert

def sanitize_protein_list(protein_list):
  if isinstance(protein_list, list):
      return protein_list
  elif isinstance(protein_list, str):
      temp = protein_list.split(",")
      return [x.strip() for x in temp]
  else:
      return []

def gprofiler_query(query, organism="hsapiens", sources=['REAC', 'KEGG', 'HP', 'GO:MF', 'GO:BP'], user_threshold=0.0001):
  url = "https://biit.cs.ut.ee/gprofiler/api/gost/profile/"
  payload = {
      "organism": organism,
      "query": query,
      "sources": sources,
      "user_threshold": user_threshold,
      "no_iea": True,  
      "ordered": False, 
      "highlight": True,
      "significance_threshold_method": "fdr" 
  }
  headers = {"Content-Type": "application/json"}
  response = requests.post(url, data=json.dumps(payload), headers=headers)
  if response.status_code == 200:
      result = response.json()
      with open("result.json", "w") as f:
          json.dump(result, f)
      if result["result"] == []:
          return None, None, {}
      result_df = pd.DataFrame(result["result"])
      
      raw_mapping = result["meta"]["genes_metadata"]["query"]["query_1"]["mapping"]
      # g:Profiler resolves each query symbol to a stable Ensembl gene id. Keep
      # that mapping: it is the only authoritative identifier the pipeline sees,
      # and it is what lets a gene carry a real CURIE in the evidence state.
      ensembl_by_symbol = {symbol: ids[0]
                           for symbol, ids in raw_mapping.items() if ids}
      genes_mapping = {v[0]: k for k, v in raw_mapping.items()}
      ordered_protein = result["meta"]["genes_metadata"]["query"]["query_1"]["ensgs"]
      ordered_protein = [genes_mapping.get(ensg, ensg) for ensg in ordered_protein]
      
      significant_df = result_df[result_df['significant'] == True].copy()
      # g:Profiler returns, per term, an evidence list aligned positionally with
      # ``ordered_protein`` (one entry per query gene). Map the non-empty evidence
      # positions back to gene symbols. This MUST be assigned while the rows are
      # still in their original order, BEFORE any sort_values reorders the frame;
      # otherwise a positional column assignment shuffles each term's gene list
      # onto the wrong row, leaving intersection_size and intersections mismatched.
      intersections_protiens = []
      for intersection in significant_df["intersections"].values:
          temp = []
          if intersection:
              for i, inter in enumerate(intersection):
                  if i < len(ordered_protein) and len(inter) > 0:
                      temp.append(ordered_protein[i])
          intersections_protiens.append(temp)
      significant_df["intersections"] = intersections_protiens

      significant_df = significant_df.sort_values('p_value', ascending=True)
      significant_df = significant_df[["native","name", "description", "source", "effective_domain_size", "term_size", "p_value", "intersections", "intersection_size", "highlighted"]]
      return result, significant_df, ensembl_by_symbol
  else:
      print("Error:", response.status_code, response.text)
      return None, None, {}
  
def run_gprofiler_query(query, organism="hsapiens", user_threshold=0.05, top=20):
    sources = ["REAC", "KEGG", "HP", "WP", "TF", "MIRNA", "CORUM", "HPA"]
    go_sources = ["GO:MF", "GO:BP", "GO:CC"]
    results = []
    result_df = pd.DataFrame()
    
    ensembl_by_symbol = {}

    result, significant_df, mapping = gprofiler_query(query, organism, sources, user_threshold)
    ensembl_by_symbol.update(mapping)
    results.append(result)
    result_df = pd.concat([result_df, significant_df])

    result, significant_df, mapping = gprofiler_query(query, organism, go_sources, user_threshold)
    ensembl_by_symbol.update(mapping)
    significant_df = significant_df[significant_df["highlighted"] == True]
    results.append(result)
    result_df = pd.concat([result_df, significant_df])
    
    result_df = result_df.drop(columns=["highlighted"])
    result_df = result_df.sort_values("p_value", ascending=True)
    
    result_df = result_df.groupby("source").head(top)

    return results, result_df, ensembl_by_symbol

def get_biobert_embedding(text):
  torch, biobert_tokenizer, biobert_model = _load_biobert()
  inputs = biobert_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
  with torch.no_grad():
      outputs = biobert_model(**inputs)
  cls_embedding = outputs.last_hidden_state[:, 0, :].numpy()
  return cls_embedding

# Column carrying, on each surviving row, the terms absorbed into it during
# construction. A merged term that leaves no trace is indistinguishable from one
# that was never enriched, and the survivor then silently stands for several
# findings rather than one.
_MERGE_COLUMN = "merged_terms"


def _append_merge_provenance(result_df, additions):
    """Record on each surviving row which terms merged into it, and why.

    ``additions`` maps a DataFrame index label to provenance records. Appends
    rather than overwrites, because the merge passes run in sequence and a term
    can absorb others at more than one stage.
    """
    if result_df is None or result_df.empty or not additions:
        return result_df
    existing = (result_df[_MERGE_COLUMN].tolist()
                if _MERGE_COLUMN in result_df.columns
                else [None] * len(result_df))
    column = []
    for position, index in enumerate(result_df.index):
        # A cell can come back as NaN after a concat, and NaN is truthy.
        current = (list(existing[position])
                   if isinstance(existing[position], list) else [])
        current.extend(additions.get(index, ()))
        column.append(current)
    result_df = result_df.copy()
    result_df[_MERGE_COLUMN] = column
    return result_df


def _absorbed(row, reason, **detail):
    """One provenance record for a term absorbed into another."""
    record = {"native": row.get("native"), "name": row.get("name"),
              "reason": reason, "p_value": row.get("p_value"),
              "evidence_label": row.get("evidence_label")}
    record.update(detail)
    return record


def filter_duplicate_pathways(result_df):
    """Merge near-identical term names, but only WITHIN the same evidence group.

    Collapsing terms across evidence groups would silently merge, e.g., a
    phenotype term into a pathway term. We therefore only consider two terms as
    duplicates when they belong to the same evidence group (Reactome pathway vs
    Reactome pathway, phenotype vs phenotype, ...). The lower p-value term wins.
    """
    if result_df is None or result_df.empty:
        return result_df

    if "evidence_group" not in result_df.columns:
        result_df = annotate_dataframe(result_df)

    # Visit the strongest term first so a representative never disappears later in this pass.
    result_df = result_df.sort_values("p_value", key=pd.to_numeric, kind="stable")
    names = result_df["name"].tolist()
    groups = result_df["evidence_group"].tolist()
    embeddings = []
    for name in names:
        if ";" in name:
            name = name.split(";")[1].strip()
        embeddings.append(get_biobert_embedding(name))
    output_df = copy.deepcopy(result_df)
    to_drop = set()
    additions = {}
    for i in range(len(embeddings)):
        if i in to_drop:
            continue
        for j in range(i + 1, len(embeddings)):
            if j in to_drop:
                continue
            if groups[i] != groups[j]:
                continue
            sim = cosine_similarity(embeddings[i], embeddings[j])[0][0]
            if sim > 0.98:
                print(f"      ---| {result_df.iloc[i]['name']} | {result_df.iloc[j]['name']}")
                to_drop.add(j)
                absorbed = result_df.iloc[j]
                records = additions.setdefault(result_df.index[i], [])
                records.append(_absorbed(absorbed, "name_similarity", similarity=round(float(sim), 4)))
                if isinstance(absorbed.get(_MERGE_COLUMN), list):
                    records.extend(absorbed[_MERGE_COLUMN])
    output_df = _append_merge_provenance(output_df, additions)
    output_df = output_df.drop(result_df.index[list(to_drop)])
    return output_df


# ============================================================
# Term deduplication / semantic merging (proposal 3)
# ============================================================
def _gene_set(value):
    """Coerce an ``intersections`` cell (list or stringified list) to a gene set."""
    if isinstance(value, (list, tuple, set)):
        return {str(g).strip() for g in value if str(g).strip()}
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return set()
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple, set)):
                return {str(g).strip() for g in parsed if str(g).strip()}
        except (ValueError, SyntaxError):
            pass
        return {g.strip(" '\"") for g in s.strip("[]").split(",") if g.strip(" '\"")}
    return set()


def _jaccard(a, b):
    if not a or not b:
        return 0.0
    union = len(a | b)
    return (len(a & b) / union) if union else 0.0


def merge_overlapping_terms(result_df, jaccard_threshold=0.7):
    """Collapse terms from the SAME resource whose gene overlap is very high.

    Within one database, two terms sharing most of their associated proteins are
    effectively the same finding; we keep only the one with the lowest p-value
    (highest rank). Cross-resource overlap is intentionally left untouched so a
    pathway and an independent phenotype hit are not merged.
    """
    if result_df is None or result_df.empty or "intersections" not in result_df.columns:
        return result_df

    if "evidence_label" not in result_df.columns:
        result_df = annotate_dataframe(result_df)

    # Visit the strongest term first so a representative never disappears later in this pass.
    result_df = result_df.sort_values("p_value", key=pd.to_numeric, kind="stable")
    gene_sets = [_gene_set(v) for v in result_df["intersections"].tolist()]
    labels = result_df["evidence_label"].tolist()

    to_drop = set()
    additions = {}
    n = len(result_df)
    for i in range(n):
        if i in to_drop:
            continue
        for j in range(i + 1, n):
            if j in to_drop or labels[i] != labels[j]:
                continue
            overlap = _jaccard(gene_sets[i], gene_sets[j])
            if overlap >= jaccard_threshold:
                to_drop.add(j)
                absorbed = result_df.iloc[j]
                records = additions.setdefault(result_df.index[i], [])
                records.append(_absorbed(absorbed, "gene_overlap", jaccard=round(overlap, 4)))
                if isinstance(absorbed.get(_MERGE_COLUMN), list):
                    records.extend(absorbed[_MERGE_COLUMN])
    output_df = _append_merge_provenance(result_df, additions)
    output_df = output_df.drop(result_df.index[list(to_drop)])
    return output_df


def _parse_hpa_tissue_cell(name):
    """Parse a Human Protein Atlas term name into (tissue, cell type) keys.

    HPA names look like ``"Skin 2; fibrohistiocytic cells[High]"``. We strip the
    expression-level bracket and the trailing tissue replicate number so that
    e.g. ``"Skin 1; macrophages[High]"`` and ``"Skin 2; macrophages[Medium]"``
    collapse onto the same (tissue, cell type) key.
    """
    s = re.sub(r"\[[^\]]*\]", "", str(name or ""))
    if ";" in s:
        tissue, cell = s.split(";", 1)
    else:
        tissue, cell = s, ""
    tissue = re.sub(r"\s*\d+\s*$", "", tissue).strip().lower()
    cell = cell.strip().lower()
    return tissue, cell


def merge_hpa_terms(result_df):
    """Merge Human Protein Atlas terms that share tissue + cell type.

    The Atlas reports the same tissue/cell at multiple expression levels and
    replicate numbers as separate terms; we keep the most significant one per
    (tissue, cell type) pair.
    """
    if result_df is None or result_df.empty:
        return result_df

    if "evidence_group" not in result_df.columns:
        result_df = annotate_dataframe(result_df)

    is_hpa = result_df["evidence_group"] == "expression"
    if not is_hpa.any():
        return result_df

    hpa = result_df[is_hpa].copy()
    hpa["_p"] = pd.to_numeric(hpa["p_value"], errors="coerce")
    hpa["_key"] = [_parse_hpa_tissue_cell(n) for n in hpa["name"].tolist()]
    keep_idx = (
        hpa.sort_values("_p", ascending=True)
        .drop_duplicates(subset="_key", keep="first")
        .index
    )
    dropped = hpa.index.difference(keep_idx)
    survivor_by_key = {hpa.loc[idx, "_key"]: idx for idx in keep_idx}
    additions = {}
    for idx in dropped:
        print(f"      ---| HPA tissue/cell merge: {result_df.loc[idx, 'name']}")
        survivor = survivor_by_key.get(hpa.loc[idx, "_key"])
        if survivor is not None:
            additions.setdefault(survivor, []).append(
                _absorbed(result_df.loc[idx], "hpa_tissue_cell",
                          tissue_cell=str(hpa.loc[idx, "_key"])))

    output_df = _append_merge_provenance(result_df, additions)
    output_df = output_df.drop(dropped)
    return output_df.sort_values("p_value", ascending=True)

def filter_fundamental_pathways(result_df, term_size_thresholds = [10, 500]):
    output_df = copy.deepcopy(result_df)
    output_df = output_df[(output_df["term_size"] < term_size_thresholds[1]) & (output_df["term_size"] > term_size_thresholds[0])]
    filtered = result_df[(result_df["term_size"] < term_size_thresholds[0]) | (result_df["term_size"] > term_size_thresholds[1])]
    filtered_names = filtered["name"].tolist()
    for name in filtered_names:
        print(f"      ---| {name}")
    return output_df

# ============================================================
# Journal impact weighting (adapted from SearchMedPaper/search.py)
# ============================================================
_JOURNAL_WEIGHT_DEFAULT = 1.0
_JOURNAL_WEIGHT_RANGE = (0.5, 2.2)

def _normalize_journal(name):
    if not name:
        return None
    import re as _re
    s = name.lower().strip()
    s = _re.sub(r'\(.*?\)', '', s)
    s = _re.sub(r':.*$', '', s)
    s = _re.sub(r'[^a-z0-9\s&\-\.]', ' ', s)
    s = _re.sub(r'\bthe\b', ' ', s)
    s = _re.sub(r'\s+', ' ', s).strip()
    return s

_JOURNAL_WEIGHTS = {
    _normalize_journal('Nature'): 2.0,
    _normalize_journal('Science'): 2.0,
    _normalize_journal('Cell'): 2.0,
    _normalize_journal('The New England Journal of Medicine'): 2.0,
    _normalize_journal('Lancet (London, England)'): 2.0,
    _normalize_journal('JAMA'): 1.9,
    _normalize_journal('Nature Medicine'): 1.9,
    _normalize_journal('Nature Genetics'): 1.9,
    _normalize_journal('Nature Neuroscience'): 1.9,
    _normalize_journal('Nature Communications'): 1.6,
    _normalize_journal('Science Advances'): 1.5,
    _normalize_journal('Cell Reports'): 1.5,
    _normalize_journal('PNAS'): 1.7,
    _normalize_journal('Proceedings of the National Academy of Sciences of the United States of America'): 1.7,
    _normalize_journal('Neuron'): 1.8,
    _normalize_journal('Brain : a journal of neurology'): 1.6,
    _normalize_journal('Acta Neuropathologica'): 1.7,
    _normalize_journal('Molecular Psychiatry'): 1.7,
    _normalize_journal("Alzheimer's & Dementia"): 1.6,
    _normalize_journal('Human Molecular Genetics'): 1.6,
    _normalize_journal('The Journal of Neuroscience'): 1.6,
    _normalize_journal('The Journal of Clinical Investigation'): 1.8,
    _normalize_journal('eLife'): 1.4,
    _normalize_journal('Genome Medicine'): 1.5,
    _normalize_journal('EMBO Molecular Medicine'): 1.5,
    _normalize_journal('Scientific Reports'): 1.05,
    _normalize_journal('PloS one'): 0.95,
    _normalize_journal('Frontiers in Aging Neuroscience'): 1.1,
    _normalize_journal('Frontiers in Neuroscience'): 1.1,
    _normalize_journal('International Journal of Molecular Sciences'): 1.0,
}


def _journal_weight(journal_name):
    key = _normalize_journal(journal_name)
    if not key:
        return _JOURNAL_WEIGHT_DEFAULT
    if key in _JOURNAL_WEIGHTS:
        return _JOURNAL_WEIGHTS[key]
    if key == 'nature' or key == 'science' or key == 'cell':
        return 2.0
    if key.startswith('nature '):
        return 1.6
    if key.startswith('science '):
        return 1.4
    if key.startswith('cell '):
        return 1.4
    if 'lancet' in key:
        return 2.0
    if 'jama' in key:
        return 1.9
    if 'pnas' in key or 'national academy' in key:
        return 1.7
    if key.startswith('frontiers '):
        return 1.1
    if key == 'scientific reports':
        return 1.05
    if 'plos one' in key:
        return 0.95
    return _JOURNAL_WEIGHT_DEFAULT


# ============================================================
# Relevance scoring: keyword + semantic
# ============================================================
# Retention threshold tau and score cap f_max for an evidence packet. Named so
# the evidence-continuity gate can check a packet against the same bounds the
# scorer applied, instead of both sides carrying a magic number.
PACKET_RELEVANCE_THRESHOLD = 0.25
PACKET_SCORE_CAP = _JOURNAL_WEIGHT_RANGE[1]
# Publications retained per packet. Anything beyond this is dropped, so the
# count that passed the threshold is reported alongside it.
PACKET_MAX_ITEMS = 20


def _keyword_relevance(pub, disease_trait, pathway_name):
    """Keyword-overlap relevance score in [0, 1]."""
    title = (pub.get("Title") or "").lower()
    abstract = (pub.get("Abstract") or "").lower()
    disease_low = disease_trait.lower()
    pathway_low = pathway_name.lower()

    score = 0.0
    if disease_low in title:
        score += 3.0
    if pathway_low in title:
        score += 2.0
    if disease_low in abstract:
        score += 1.5
    if pathway_low in abstract:
        score += 1.5

    disease_tokens = disease_low.split()
    pathway_tokens = pathway_low.split()
    for tok in disease_tokens:
        if len(tok) > 3 and tok in abstract:
            score += 0.3
    for tok in pathway_tokens:
        if len(tok) > 3 and tok in abstract:
            score += 0.3

    max_score = 3.0 + 2.0 + 1.5 + 1.5 + 0.3 * max(len(disease_tokens), 1) + 0.3 * max(len(pathway_tokens), 1)
    return min(score / max_score, 1.0)


def _semantic_relevance(pub, disease_trait, pathway_name):
    """BioBERT cosine similarity between (disease+pathway) query and paper text."""
    query_text = f"{disease_trait} {pathway_name}"
    paper_text = f"{pub.get('Title', '')} {pub.get('Abstract', '')}"
    if not paper_text.strip():
        return 0.0
    try:
        q_emb = get_biobert_embedding(query_text)
        p_emb = get_biobert_embedding(paper_text[:512])
        sim = cosine_similarity(q_emb, p_emb)[0][0]
        return float(max(sim, 0.0))
    except BioBERTUnavailable:
        raise
    except Exception:
        return 0.0


# Phi's weights over the components of f(q,a). Two sets, because E is absent
# when semantic scoring is unavailable and its weight has to go somewhere.
_RELEVANCE_WEIGHTS_SEMANTIC = {"K": 0.45, "E": 0.35, "C": 0.20}
_RELEVANCE_WEIGHTS_KEYWORD = {"K": 0.70, "C": 0.30}
_CITATION_CAP = 0.3
_CITATION_SCALE = 10.0


def relevance_components(pub, disease_trait, pathway_name, use_semantic=True):
    """The components of f(q,a) = min(Phi(K,E,C) * J(a), f_max), before Phi.

    K  keyword agreement between the publication and the request
    E  embedding agreement, ``None`` when semantic scoring is unavailable
    C  citation weight, which in this pipeline comes only from Semantic Scholar
    J  journal weight

    Returned separately because a checker can only verify what the state holds.
    Once Phi has multiplied them into one number, nothing downstream can tell a
    paper that is topically on point in a weak journal from a marginal one in a
    strong journal -- and nothing can tell that C was identically zero for a whole
    run because the source that supplies it was unavailable.
    """
    citations = pub.get("CitationCount", 0)
    components = {
        "K": float(_keyword_relevance(pub, disease_trait, pathway_name)),
        "E": None,
        "C": (float(min(np.log1p(citations) / _CITATION_SCALE, _CITATION_CAP))
              if citations and citations > 0 else 0.0),
        "J": float(_journal_weight(pub.get("Journal"))),
    }
    if use_semantic:
        components["E"] = float(
            _semantic_relevance(pub, disease_trait, pathway_name))
        components["weights"] = dict(_RELEVANCE_WEIGHTS_SEMANTIC)
    else:
        components["weights"] = dict(_RELEVANCE_WEIGHTS_KEYWORD)
    components["f_max"] = PACKET_SCORE_CAP
    return components


def combine_components(components):
    """Phi(K, E, C) * J(a), clipped to f_max.

    Summed in the weight dictionary's own order, which is the order the original
    expression used, so the float result is bit-for-bit what it was before the
    components were split out.
    """
    weights = components.get("weights") or _RELEVANCE_WEIGHTS_KEYWORD
    raw = 0.0
    for name, weight in weights.items():
        raw += weight * (components.get(name) or 0.0)
    cap = components.get("f_max", PACKET_SCORE_CAP)
    return float(np.clip(raw * (components.get("J") or 0.0), 0.0, cap))


def compute_publication_relevance(pub, disease_trait, pathway_name, use_semantic=True):
    """Combined relevance score for a single publication.

    The single-number entry point, unchanged for callers that only rank. Anything
    that has to check how the number was reached reads relevance_components.
    """
    return combine_components(
        relevance_components(pub, disease_trait, pathway_name, use_semantic))


# ============================================================
# Merge & deduplicate publications from multiple sources
# ============================================================

def _merge_publications(pubmed_pubs, s2_pubs):
    """Merge the same study across sources before computing the citation/venue score."""
    records = [*pubmed_pubs, *s2_pubs]

    def identity(pub):
        pmid = str(pub.get("PMID") or "").strip()
        title = " ".join(str(pub.get("Title") or "").casefold().split())
        return (pmid if pmid.isdigit() else "", title if title != "n/a" else "")

    # Title-only records can join a PMID only when the title identifies it uniquely.
    ids_by_title = {}
    for pub in records:
        pmid, title = identity(pub)
        if pmid and title:
            ids_by_title.setdefault(title, set()).add(pmid)

    merged = {}
    for index, pub in enumerate(records):
        pmid, title = identity(pub)
        known_ids = ids_by_title.get(title, ())
        if not pmid and len(known_ids) == 1:
            pmid = next(iter(known_ids))
        if pmid:
            key = ("pmid", pmid)
        elif title:
            key = ("title", title)
        else:
            key = ("row", index)
        if key not in merged:
            merged[key] = dict(pub)
            continue
        existing = merged[key]
        for field, value in pub.items():
            if not existing.get(field) or existing[field] == "N/A":
                existing[field] = value
        existing["CitationCount"] = max(existing.get("CitationCount") or 0,
                                        pub.get("CitationCount") or 0)
        sources = existing.get("Source", "").split(" + ") + [pub.get("Source", "")]
        existing["Source"] = " + ".join(dict.fromkeys(s for s in sources if s))
    return list(merged.values())


# ============================================================
# Main ranking entry point
# ============================================================

def _semantic_scoring_available():
    """Whether BioBERT can be used for E(q,a) in this process."""
    try:
        get_biobert_embedding("test")
        return True
    except BioBERTUnavailable:
        raise
    except Exception:
        print("  --| BioBERT unavailable, falling back to keyword-only scoring")
        return False


def retrieve_evidence_packet(request_text, disease_trait, query_agent,
                             pubmed_results=30, s2_results=20,
                             gene_symbols=(), anchor_label=""):
    """Search Agent for one structured request q: retrieve, score, order, cut.

    The request is searched through a widening query ladder rather than by
    pasting its description into a keyword box. A description raised by the
    Reasoning Agent is an epistemic statement -- "Whether X is altered in Y is
    not addressed." -- and PubMed ANDs "whether" and "addressed" with the
    biology, so the request returns nothing at all rather than something
    imprecise. ``gene_symbols`` and ``anchor_label`` are the state's record of
    what the request was raised against and form the ladder's lower rungs, so a
    question the literature does not phrase the way the agent phrased it still
    retrieves against the term it was raised on.

    Applies the same relevance function f(q,a), retention threshold tau and
    packet cap as the pathway ranking, so every packet produced in a run is
    comparable and the gate can check them all against one set of bounds.

    Returns ``(packet, retained_count, sources, retrieval, candidates)``.
    ``retained_count`` is how many publications passed the threshold before the
    cap, which the gate uses to detect a silent truncation; ``sources`` maps each
    declared database to the number of candidates it returned; ``retrieval``
    records which rung answered, so a packet retrieved by a broad fallback is
    distinguishable from one retrieved by the question as asked; ``candidates`` is
    every scored publication as ``(item, retained, rejected_by)``, so what the
    threshold and the cap removed enters S instead of vanishing.
    """
    if not request_text or not str(request_text).strip():
        return [], 0, {}, {"tier": None, "query": "", "rungs_probed": 0,
                           "ladder_depth": 0, "attrition": None}, []

    ladder = build_query_ladder(request_text, disease_trait,
                                gene_symbols=gene_symbols,
                                anchor_label=anchor_label)
    retrieval = {"tier": None, "query": "", "rungs_probed": 0,
                 "ladder_depth": len(ladder)}
    # Every query actually put to a database, in order. The winning rung alone
    # does not describe the run: the rungs probed before it are separate corpus
    # entries, and a later pass that has to re-ask them cannot reconstruct which
    # they were. Re-deriving the ladder afterwards would be a second derivation
    # of something already computed here, which is how a renderer and a gate end
    # up disagreeing about what they are looking at.
    issued = []

    pubmed_pubs = []
    for probed, (tier, query) in enumerate(ladder, start=1):
        issued.append({"source": "PubMed", "query": query,
                       "max_results": pubmed_results, "rung": tier})
        pubmed_pubs = query_agent.act(
            "PubMed", {"keywords": query, "max_results": pubmed_results}) or []
        retrieval = {"tier": tier if pubmed_pubs else None, "query": query,
                     "rungs_probed": probed, "ladder_depth": len(ladder)}
        if pubmed_pubs:
            break

    # Semantic Scholar ranks a natural-language query rather than parsing
    # boolean operators, so it gets the description with its framing removed
    # instead of a rung of the ladder.
    focused_text = strip_epistemic_frame(request_text) or str(request_text).strip()
    s2_query = f"{disease_trait} {focused_text}"
    issued.append({"source": "SemanticScholar", "query": s2_query,
                   "max_results": s2_results, "rung": None})
    s2_pubs = query_agent.act(
        "SemanticScholar", {"keywords": s2_query,
                            "max_results": s2_results}) or []
    # How many candidates each declared source actually returned. A source that
    # silently fails returns an empty list, which is indistinguishable from a
    # source with nothing to say unless the count is recorded.
    sources = {"PubMed": len(pubmed_pubs), "SemanticScholar": len(s2_pubs)}

    merged = _merge_publications(pubmed_pubs, s2_pubs)
    publications, unidentifiable = _partition_identifiable(merged)
    if not publications:
        retrieval["issued"] = issued
        retrieval["attrition"] = {
            "retrieved": sum(sources.values()), "merged": len(merged),
            "candidates": 0, "above_threshold": 0, "kept": 0,
            "unidentifiable": len(unidentifiable),
            "unidentifiable_by_source": _unidentifiable_by_source(unidentifiable),
            "threshold": PACKET_RELEVANCE_THRESHOLD,
            "budget": PACKET_MAX_ITEMS, "omitted_by_budget": []}
        return [], 0, sources, retrieval, []

    use_semantic = _semantic_scoring_available()
    # Scored against the focused text: the framing words are not part of the
    # request's content and dilute both the keyword and the semantic match. The
    # components are computed once and carried, rather than recomputed, so the
    # score a packet item reports and the components recorded beside it are the
    # same arithmetic and not two evaluations that could drift.
    scored = []
    for pub in publications:
        components = relevance_components(
            pub, disease_trait, focused_text, use_semantic=use_semantic)
        scored.append((pub, combine_components(components), components))
    scored.sort(key=lambda item: item[1], reverse=True)

    retained, below_threshold = [], []
    for pub, score, components in scored:
        item = {
            "Title": pub.get("Title", "N/A"),
            "Abstract": pub.get("Abstract", "N/A"),
            "PMID": pub.get("PMID", "N/A"),
            "Journal": pub.get("Journal", "N/A"),
            "Publication Date": pub.get("Publication Date", "N/A"),
            "Source": pub.get("Source", ""),
            "relevance_score": round(score, 4),
            "relevance_components": components,
        }
        (retained if score >= PACKET_RELEVANCE_THRESHOLD
         else below_threshold).append(item)

    kept, over_budget = apply_budget(retained, PACKET_MAX_ITEMS)
    retrieval["issued"] = issued
    # The two causes are recorded apart. A publication below tau was judged and
    # rejected; one beyond the cap was never judged, only ranked below the cut.
    # Neither ever reaches a stage, so without this the survival curve starts at
    # a survivor count presented as a total.
    retrieval["attrition"] = {
        "retrieved": sum(sources.values()),
        # After deduplication but before dropping what carries no identifier, so
        # the two losses stay separable: the same paper from two sources, and a
        # paper this system has no way to reference.
        "merged": len(merged),
        "candidates": len(publications),
        "above_threshold": len(retained),
        "kept": len(kept),
        "unidentifiable": len(unidentifiable),
        "unidentifiable_by_source": _unidentifiable_by_source(unidentifiable),
        "threshold": PACKET_RELEVANCE_THRESHOLD,
        "budget": PACKET_MAX_ITEMS,
        "omitted_by_budget": [str(pub.get("PMID", "")) for pub in over_budget],
    }
    # Every scored publication, with why it did or did not survive, for the
    # caller to merge into S. The packet itself stays exactly what it was.
    candidates = ([(item, True, "") for item in kept]
                  + [(item, False, "budget") for item in over_budget]
                  + [(item, False, "threshold") for item in below_threshold])
    return kept, len(retained), sources, retrieval, candidates


def _partition_identifiable(publications):
    """Split retrieved publications into the citable and the unrepresentable.

    Every downstream structure in this system is keyed by PubMed identifier: the
    packet is what the model is told to cite, the gate resolves citations against
    it, and S records evidence and candidates under a publication id. A result
    with no PubMed identifier can take part in none of that.

    Leaving it in the packet is not a harmless surplus. It is rendered to the
    model as ``PMID: N/A`` beside citable entries, and the model cites it in that
    form -- observed on real runs as ``PubMed:N/A`` in both the citation list and
    the evidence assessment, which the gate then reports as a malformed
    identifier. The fabricated citation is manufactured by the packet, not by the
    model. So the item is removed here, and counted, because a source returning
    results this system cannot represent is a fact about the run.

    Returns ``(citable, unidentifiable)``.
    """
    citable, unidentifiable = [], []
    for pub in publications or ():
        pmid = str(pub.get("PMID", "")).strip()
        (citable if pmid and pmid.upper() != "N/A"
         else unidentifiable).append(pub)
    return citable, unidentifiable


def _unidentifiable_by_source(unidentifiable):
    """Which database returned results carrying no PubMed identifier."""
    counts = {}
    for pub in unidentifiable:
        source = str(pub.get("Source") or "unknown")
        counts[source] = counts.get(source, 0) + 1
    return counts


def rank_pathways_by_pubmed_relevance(ranked_significant_df, disease_trait, query_agent):
    """Rank pathways by combined PubMed + Semantic Scholar literature relevance."""
    if ranked_significant_df is None or ranked_significant_df.empty:
        return ranked_significant_df

    literature_scores = []
    validated_publications = []
    number_of_publications = []
    # Per-term record of how many candidates each declared database returned,
    # so a source that fails for the whole run is visible rather than silently
    # degrading the packet.
    retrieval_sources = []
    # Per-term record of what tau and the packet cap each removed, so stage 0 of
    # the survival curve has a denominator.
    retrieval_attrition = []
    # Every scored publication per term, with why it survived or did not, so the
    # threshold's effect is checkable against S rather than only announced.
    retrieval_candidates = []
    # The queries this pass actually put to each database, per term. Recorded
    # rather than left to be reconstructed later from the term name: a top-up
    # that rebuilds the string itself writes a different cache key whenever the
    # construction changes, and then fills nothing while appearing to succeed.
    retrieval_queries = []

    use_semantic = True
    try:
        get_biobert_embedding("test")
    except BioBERTUnavailable:
        raise
    except Exception:
        use_semantic = False
        print("  --| BioBERT unavailable, falling back to keyword-only scoring")

    for i in tqdm(range(len(ranked_significant_df))):
        row = ranked_significant_df.iloc[i]
        name = row["name"]
        keywords = f"{disease_trait} AND {name}"
        s2_keywords = f"{disease_trait} {name}"
        retrieval_queries.append([
            {"source": "PubMed", "query": keywords, "max_results": 50},
            {"source": "SemanticScholar", "query": s2_keywords,
             "max_results": 30}])

        pubmed_pubs = query_agent.act("PubMed", {"keywords": keywords, "max_results": 50}) or []
        s2_pubs = query_agent.act("SemanticScholar", {"keywords": s2_keywords, "max_results": 30}) or []
        sources = {"PubMed": len(pubmed_pubs), "SemanticScholar": len(s2_pubs)}
        retrieval_sources.append(sources)

        merged = _merge_publications(pubmed_pubs, s2_pubs)
        publications, unidentifiable = _partition_identifiable(merged)

        if not publications:
            literature_scores.append(0.0)
            validated_publications.append([])
            number_of_publications.append(0)
            retrieval_attrition.append({
                "retrieved": sum(sources.values()), "merged": len(merged),
                "candidates": 0, "above_threshold": 0, "kept": 0,
                "unidentifiable": len(unidentifiable),
                "unidentifiable_by_source": _unidentifiable_by_source(unidentifiable),
                "threshold": PACKET_RELEVANCE_THRESHOLD,
                "budget": PACKET_MAX_ITEMS, "omitted_by_budget": []})
            retrieval_candidates.append([])
            continue

        scored_pubs = []
        for pub in publications:
            components = relevance_components(
                pub, disease_trait, name, use_semantic=use_semantic)
            scored_pubs.append((pub, combine_components(components), components))

        scored_pubs.sort(key=lambda item: item[1], reverse=True)

        pathway_score = (sum(s for _, s, _ in scored_pubs) / len(scored_pubs)
                         if scored_pubs else 0.0)
        top_score = scored_pubs[0][1] if scored_pubs else 0.0
        pathway_score = 0.6 * pathway_score + 0.4 * top_score

        validated, below_threshold = [], []
        for pub, rel, components in scored_pubs:
            simplified = {
                "Title": pub.get("Title", "N/A"),
                "Abstract": pub.get("Abstract", "N/A"),
                "PMID": pub.get("PMID", "N/A"),
                "Journal": pub.get("Journal", "N/A"),
                # Which database returned it. Omitted here previously, so every
                # candidate the pathway pass contributed to S carried no source
                # at all -- three quarters of them on a real run.
                "Source": pub.get("Source", ""),
                "relevance_score": round(rel, 4),
                "relevance_components": components,
            }
            (validated if rel >= PACKET_RELEVANCE_THRESHOLD
             else below_threshold).append(simplified)

        kept, over_budget = apply_budget(validated, PACKET_MAX_ITEMS)
        validated_publications.append(kept)
        number_of_publications.append(len(validated))
        literature_scores.append(pathway_score)
        retrieval_attrition.append({
            "retrieved": sum(sources.values()),
            "merged": len(merged),
            "candidates": len(publications),
            "above_threshold": len(validated),
            "kept": len(kept),
            "unidentifiable": len(unidentifiable),
            "unidentifiable_by_source": _unidentifiable_by_source(unidentifiable),
            "threshold": PACKET_RELEVANCE_THRESHOLD,
            "budget": PACKET_MAX_ITEMS,
            "omitted_by_budget": [str(pub.get("PMID", "")) for pub in over_budget],
        })
        retrieval_candidates.append(
            [(item, True, "") for item in kept]
            + [(item, False, "budget") for item in over_budget]
            + [(item, False, "threshold") for item in below_threshold])

    ranked_significant_df["pubmed_relevance"] = literature_scores
    p_rank = ranked_significant_df["p_value"].rank(method="min", ascending=True)
    p_norm = p_rank / p_rank.max() if p_rank.max() > 0 else p_rank
    lit_norm = pd.Series(literature_scores)
    lit_max = lit_norm.max()
    if lit_max > 0:
        lit_norm = lit_norm / lit_max
    lit_norm.index = ranked_significant_df.index

    ranked_significant_df["score"] = (1.0 - lit_norm) * 0.6 + p_norm * 0.4

    ranked_significant_df["validated_publications"] = validated_publications
    ranked_significant_df["num_publications"] = number_of_publications
    ranked_significant_df["retrieval_sources"] = retrieval_sources
    ranked_significant_df["retrieval_attrition"] = retrieval_attrition
    ranked_significant_df["retrieval_candidates"] = retrieval_candidates
    ranked_significant_df["retrieval_queries"] = retrieval_queries

    # A database that returned nothing for a single term may simply have nothing
    # on it; one that returned nothing for every term is unavailable, and the
    # relevance score silently loses whatever it contributed.
    for source in ("PubMed", "SemanticScholar"):
        total = sum(counts.get(source, 0) for counts in retrieval_sources)
        if retrieval_sources and total == 0:
            print(f"  --| WARNING: {source} returned no candidate for any of the "
                  f"{len(retrieval_sources)} terms; this run is effectively "
                  f"single-source and the citation term of the relevance score "
                  f"is inert.")
    ranked_significant_df = ranked_significant_df.sort_values(by=["score"], ascending=True)

    return ranked_significant_df
