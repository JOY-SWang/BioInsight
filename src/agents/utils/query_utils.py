import json
import re
import time
import pandas as pd
from . import retrieval_cache

# PPI query
PPI_COLUMNS = ["protein1", "protein2", "edge_dir", "score", "ppi"]


def _empty_ppi_df():
    return pd.DataFrame(columns=PPI_COLUMNS)


def _dedupe_ppi_edges(ppi_df):
    if ppi_df is None or ppi_df.empty:
        return _empty_ppi_df()
    df = ppi_df.copy()
    df["protein1"] = df["protein1"].astype(str).str.strip()
    df["protein2"] = df["protein2"].astype(str).str.strip()
    df = df[(df["protein1"] != "") & (df["protein2"] != "")]
    df = df[df["protein1"] != df["protein2"]]
    if df.empty:
        return _empty_ppi_df()

    df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0.0)
    df["_a"] = df[["protein1", "protein2"]].min(axis=1)
    df["_b"] = df[["protein1", "protein2"]].max(axis=1)

    rows = []
    for (_, _), group in df.groupby(["_a", "_b"], sort=False):
        best = group.sort_values("score", ascending=False).iloc[0]
        evidence = sorted({str(x) for x in group.get("ppi", []) if str(x).strip()})
        edge_dirs = sorted({str(x) for x in group.get("edge_dir", []) if str(x).strip()})
        rows.append({
            "protein1": best["_a"],
            "protein2": best["_b"],
            "edge_dir": ",".join(edge_dirs) if edge_dirs else str(best.get("edge_dir", "")),
            "score": float(best["score"]),
            "ppi": ",".join(evidence) if evidence else str(best.get("ppi", "")),
        })
    return pd.DataFrame(rows, columns=PPI_COLUMNS).sort_values(
        by="score", ascending=False
    ).reset_index(drop=True)


def query_ppi(target_proteins, ppi_data):
    target_proteins = list(dict.fromkeys([p.strip() for p in target_proteins if p and p.strip()]))
    if len(target_proteins) < 2:
        return _empty_ppi_df(), target_proteins
    target_set = set(target_proteins)
    filtered_data = ppi_data[
        ppi_data["protein1"].isin(target_set) & ppi_data["protein2"].isin(target_set)
    ]
    extracted_ppi_data = _dedupe_ppi_edges(filtered_data)
    protein_with_no_connections = set(target_proteins) - set(
        extracted_ppi_data["protein1"].unique()) - set(extracted_ppi_data["protein2"].unique())
    
    return extracted_ppi_data, list(protein_with_no_connections)

def find_cluster_from_ppi(extracted_ppi_data, k=5):
    if extracted_ppi_data is None or extracted_ppi_data.empty:
        return []
    
    import networkx as nx
    G = nx.Graph()
    for _, row in extracted_ppi_data.iterrows():
        G.add_edge(row['protein1'], row['protein2'], weight=row['score'])
    clusters = list(nx.connected_components(G))
    
    def cluster_score(cluster):
        total_weight = 0
        for node1, node2 in G.subgraph(cluster).edges():
            total_weight += G[node1][node2]['weight']
        return total_weight

    sorted_clusters = sorted(clusters, key=lambda x: (cluster_score(x), len(x)), reverse=True)
    
    return [list(cluster) for cluster in sorted_clusters[:k]]


def summarize_ppi_data(target_proteins, extracted_ppi_data, max_pairs=8, max_hubs=5, max_components=4):
    target_proteins = list(dict.fromkeys([p.strip() for p in target_proteins if p and p.strip()]))
    target_set = set(target_proteins)
    if extracted_ppi_data is None or extracted_ppi_data.empty:
        return {
            "protein_count": len(target_proteins),
            "edge_count": 0,
            "connected_protein_count": 0,
            "isolated_proteins": sorted(target_set),
            "mean_score": None,
            "top_pairs": [],
            "hubs": [],
            "components": [],
            "source": "drug-target-agent/knowledge_base/ppi_significant.csv",
            "note": "No retained high-confidence association was found within the supplied protein set.",
        }

    df = _dedupe_ppi_edges(extracted_ppi_data)
    connected = set(df["protein1"]).union(set(df["protein2"]))
    scores = [float(x) for x in df["score"].tolist()]

    degree = {}
    weighted_degree = {}
    for row in df.itertuples(index=False):
        a, b, score = row.protein1, row.protein2, float(row.score)
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
        weighted_degree[a] = weighted_degree.get(a, 0.0) + score
        weighted_degree[b] = weighted_degree.get(b, 0.0) + score

    hubs = [
        {
            "protein": protein,
            "degree": degree[protein],
            "weighted_score": round(weighted_degree[protein], 3),
        }
        for protein in sorted(degree, key=lambda p: (-degree[p], -weighted_degree[p], p))[:max_hubs]
    ]

    top_pairs = [
        {
            "protein1": row.protein1,
            "protein2": row.protein2,
            "score": round(float(row.score), 3),
            "evidence": row.ppi,
        }
        for row in df.head(max_pairs).itertuples(index=False)
    ]

    import networkx as nx
    G = nx.Graph()
    for row in df.itertuples(index=False):
        G.add_edge(row.protein1, row.protein2, weight=float(row.score))

    components = []
    for component in sorted(nx.connected_components(G), key=lambda c: (-len(c), sorted(c))):
        sub = G.subgraph(component)
        component_scores = [float(data.get("weight", 0.0)) for _, _, data in sub.edges(data=True)]
        components.append({
            "protein_count": len(component),
            "edge_count": sub.number_of_edges(),
            "mean_score": round(sum(component_scores) / len(component_scores), 3) if component_scores else None,
            "proteins": sorted(component),
        })
        if len(components) >= max_components:
            break

    mean_score = round(sum(scores) / len(scores), 3) if scores else None
    return {
        "protein_count": len(target_proteins),
        "edge_count": len(df),
        "connected_protein_count": len(connected),
        "isolated_proteins": sorted(target_set - connected),
        "mean_score": mean_score,
        "top_pairs": top_pairs,
        "hubs": hubs,
        "components": components,
        "source": "drug-target-agent/knowledge_base/ppi_significant.csv",
        "note": "STRING association rows are high-confidence protein associations and should not be over-stated as direct physical binding unless the evidence type supports that claim.",
    }
    
  
# Protein functions query

# UniProt embeds the identifiers a function sentence rests on in the sentence
# itself: "... infectivity of HCV viral particles (PubMed:25122793, ...)".
_FUNCTION_PMID = re.compile(r"PubMed:(\d{5,9})")

# Some annotations hold only under a stated condition, marked by a leading
# parenthetical. "(Microbial infection) Through its interaction with HCV
# envelope glycoprotein E2 ..." is not what APOE does; it is what APOE does
# during hepatitis C infection. Quoted without that prefix it reads as the
# protein's general function.
_CONDITIONAL_PREFIX = re.compile(r"^\(([^)]{3,60})\)\s*")


def _split_function_condition(text):
    """``(condition, statement)`` for one function annotation."""
    text = str(text or "").strip()
    match = _CONDITIONAL_PREFIX.match(text)
    if not match:
        return "", text
    return match.group(1).strip(), text[match.end():].strip()


def _pmids_from_references(references, positions=None):
    """PubMed identifiers attached to knowledge-base references.

    ``positions`` restricts the result to references whose ``referencePositions``
    mention one of the given annotation kinds, e.g. ``("FUNCTION",)``. An entry's
    reference list covers every annotation on it -- sequence, variants,
    subcellular location -- so an unrestricted read is not evidence for the
    function statement being quoted.
    """
    pmids = []
    for reference in references or []:
        if positions is not None:
            where = " ".join(str(p) for p in reference.get("referencePositions") or [])
            if not any(kind in where for kind in positions):
                continue
        citation = reference.get("citation") or {}
        for xref in citation.get("citationCrossReferences") or []:
            if str(xref.get("database", "")).lower() == "pubmed":
                pmid = str(xref.get("id", "")).strip()
                if pmid and pmid not in pmids:
                    pmids.append(pmid)
    return pmids


def _function_publication_ids(record, max_publications=8):
    """Identifiers supporting this record's function statement, most exact first.

    Returns ``(pmids, provenance)``:

      ``inline``    identifiers UniProt put in the function text itself. Exact by
                    construction: these are the papers the sentence cites, and
                    they are returned in full -- ``max_publications`` does not
                    apply, because the model can read them in the text regardless.
      ``function``  references tagged as supporting a FUNCTION annotation, capped
                    at ``max_publications`` since these are not in the text.
      ``none``      the entry records no evidence for its function statement.

    The entry's own reference list is deliberately NOT a third fallback. It was
    used unconditionally before, which is why an APOE function statement about
    hepatitis C arrived carrying eight papers from the 1980s, and why GFAP's
    arrived carrying nucleotide-sequence and phosphorylation papers. Handing
    those to a model as "supporting publications" and then faulting the model for
    citing them puts the fabrication in the harness. 69% of symbols here have
    inline or FUNCTION-tagged support; for the remaining 31% the honest answer is
    that none was supplied, and the prompt says so.
    """
    inline = []
    for pmid in _FUNCTION_PMID.findall(str(record.get("functions") or "")):
        if pmid not in inline:
            inline.append(pmid)
    if inline:
        # Deliberately not capped. The cap keeps a prompt small, but these
        # identifiers are already in the function text the prompt renders, so
        # truncating the list only hides from the gate what the model can still
        # read and cite -- which is precisely a L.citation_not_in_packet failure
        # manufactured by the harness. The median record cites two; the largest
        # cites 53.
        return inline, "inline"

    tagged = _pmids_from_references(record.get("references"),
                                    positions=("FUNCTION",))
    if tagged:
        return tagged[:max_publications], "function"

    return [], "none"


def _select_function_record(records, prefer_organism="human"):
    """Pick the record whose function statement is the least qualified.

    Two axes. The knowledge base holds both human and mouse entries (18,648 of
    its 40,828 records describe the mouse ortholog) and they are not ordered, so
    taking the first entry can present a mouse function as the human one; the
    requested organism is therefore preferred.

    But a record can carry only a conditional annotation. Human APOE's sole
    function statement here describes what APOE does during hepatitis C
    infection, while the unconditional lipid-transport statement sits on the
    mouse entry. Presenting a conditional annotation as the protein's function is
    wrong in any organism, whereas a mouse statement labelled as mouse is a
    qualified fact -- so an unconditional statement outranks the organism
    preference. The organism of whatever is returned is retained by the caller
    either way, and so is the condition when one survives.
    """
    if not records:
        return None

    def rank(record):
        condition, statement = _split_function_condition(record.get("functions"))
        return (
            bool(condition),                                        # unconditional first
            not statement,                                          # non-empty first
            str(record.get("organism", "")).lower() != prefer_organism,
        )

    return min(records, key=rank)


def query_protein_function_records(proteins, protein_functions,
                                   prefer_organism="human", max_publications=8):
    """Function records with their species qualifier and citations retained.

    Returns ``{symbol: {functions, organism, protein_name, publication_ids}}``.
    The publication identifiers are what lets a function statement be traced to
    a source, and what the evidence-continuity gate resolves citations against.
    """
    records = {}
    for protein in proteins:
        record = _select_function_record(
            protein_functions.get(protein), prefer_organism)
        if record is None:
            records[protein] = {
                "functions": "Function not found",
                "condition": "",
                "organism": "",
                "protein_name": "",
                "publication_ids": [],
                "citation_provenance": "",
            }
            continue
        condition, _statement = _split_function_condition(record.get("functions"))
        publication_ids, provenance = _function_publication_ids(
            record, max_publications)
        records[protein] = {
            "functions": record.get("functions", ""),
            "condition": condition,
            "organism": record.get("organism", ""),
            "protein_name": record.get("proteinName", ""),
            "publication_ids": publication_ids,
            "citation_provenance": provenance,
        }
    return records


def query_protein_functions(proteins, protein_functions):
    """Symbol -> function description, for callers that need only the text."""
    records = query_protein_function_records(proteins, protein_functions)
    return {symbol: record["functions"] for symbol, record in records.items()}
  
# Pubmed query
from io import StringIO

def _fetch_pubmed_medline(keywords, max_results):
    """esearch then efetch, returning the raw MEDLINE text.

    Raises on any Entrez failure so :func:`retrieval_cache.cached` never stores
    one. An empty string means the search matched nothing, which is an answer and
    is cached as such.

    The raw text is what gets cached rather than the parsed publications, so a
    change to the fields extracted below does not invalidate a corpus that took
    hours to retrieve.
    """
    from Bio import Entrez

    Entrez.email = "test@gmail.com"
    Entrez.tool = "PubMedQueryTool"
    with Entrez.esearch(db="pubmed", term=keywords, retmax=max_results * 3,
                        sort="relevance") as search_handle:
        id_list = Entrez.read(search_handle)["IdList"]
    time.sleep(1)
    if not id_list:
        return ""
    with Entrez.efetch(db="pubmed", id=",".join(id_list), rettype="medline",
                       retmode="text") as fetch_handle:
        records_text = fetch_handle.read()
    time.sleep(1)
    return records_text


def query_pubmed(keywords, max_results=10):
    """PubMed search without restrictive journal filter; returns richer metadata."""
    from Bio import Medline

    if not keywords or not isinstance(keywords, str) or keywords.strip() == "":
        print(f"Invalid keywords: {keywords}")
        return []

    records_text = retrieval_cache.cached(
        "PubMed",
        {"endpoint": "esearch+efetch", "term": keywords,
         "retmax": max_results * 3, "sort": "relevance"},
        lambda: _fetch_pubmed_medline(keywords, max_results))
    if not records_text:
        return []
    records = list(Medline.parse(StringIO(records_text)))
    publications = []
    for record in records:
        pub_info = {
            "Title": record.get("TI", "N/A"),
            "Authors": record.get("AU", []),
            "Abstract": record.get("AB", "N/A"),
            "Journal": record.get("JT", "N/A"),
            "Publication Date": record.get("DP", "N/A"),
            "PMID": record.get("PMID", "N/A"),
            # MEDLINE's SO field is the source *publication* -- the journal
            # citation string. This pipeline uses "Source" for the source
            # *database*, which is what provenance is recorded from, so the two
            # meanings are kept in separate keys. Writing the citation here made
            # every PubMed record's retrieved_from read "Nature. 2026 Aug 26..."
            # instead of "PubMed".
            "Citation": record.get("SO", "N/A"),
            "Source": "PubMed",
        }
        publications.append(pub_info)

    publications = [pub for pub in publications if pub["Abstract"] != "N/A"]
    unique_publications = []
    seen_titles = set()
    for pub in publications:
        title = pub["Title"]
        if title not in seen_titles:
            seen_titles.add(title)
            unique_publications.append(pub)
    unique_publications.sort(key=lambda x: x["Publication Date"], reverse=True)
    publications = unique_publications[:max_results]
    return publications


# ============================================================
# Semantic Scholar search (keyword + snippet)
# ============================================================
import os
import logging
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

_S2_GRAPH_API = "https://api.semanticscholar.org/graph/v1"
_S2_PAPER_FIELDS = (
    "paperId,corpusId,url,title,abstract,authors,authors.name,"
    "year,venue,citationCount,externalIds,isOpenAccess"
)


# Semantic Scholar answers the first attempt with 429 almost every time, keyed
# or not, and serves the retry. Measured over 10 keyword searches: the previous
# policy (3 attempts, 0.3 backoff -> waits of 0.6s and 1.2s) answered 7/10 and
# returned partial result sets; 6 attempts at 1.5 answered 10/10 with full ones.
# The distinction matters more than the latency it costs: a source that answers
# a random 70% of requests is not a degraded source but an uncontrolled one. It
# perturbs every packet, ranking and downstream metric without being visible,
# because the gate's L.source_unavailable only fires when a source answers
# nothing at all.
_S2_RETRY_ATTEMPTS = 6
_S2_BACKOFF_FACTOR = 1.5
# Sent between requests so the retry budget is spent on the server's throttle
# rather than on our own burst.
_S2_MIN_REQUEST_GAP = 1.0
_s2_last_request = [0.0]


def _s2_session():
    session = requests.Session()
    retry = Retry(total=_S2_RETRY_ATTEMPTS, backoff_factor=_S2_BACKOFF_FACTOR,
                  status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET", "POST"),
                  respect_retry_after_header=True)
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def _s2_throttle():
    """Hold each Semantic Scholar request at least one second after the last."""
    wait = _S2_MIN_REQUEST_GAP - (time.time() - _s2_last_request[0])
    if wait > 0:
        time.sleep(wait)
    _s2_last_request[0] = time.time()


def _s2_headers():
    key = os.environ.get("S2_API_KEY")
    return {"x-api-key": key} if key else {}


def _fetch_s2_search(keywords, limit):
    """Raises on any HTTP or transport failure, so a failure is never cached.

    This is the endpoint that answered 429 on the first attempt almost every
    time; the retry policy in :func:`_s2_session` is what turns that into an
    answer, and caching an unretried failure as "no papers" would make that
    outage permanent.
    """
    session = _s2_session()
    _s2_throttle()
    resp = session.get(
        f"{_S2_GRAPH_API}/paper/search",
        params={"query": keywords, "limit": limit, "fields": _S2_PAPER_FIELDS},
        headers=_s2_headers(),
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("data", [])


def query_semantic_scholar(keywords, max_results=20):
    """Keyword search on Semantic Scholar. Returns list[dict] aligned with PubMed format."""
    if not keywords or not isinstance(keywords, str) or keywords.strip() == "":
        return []
    limit = min(max_results, 100)
    try:
        data = retrieval_cache.cached(
            "SemanticScholar",
            {"endpoint": "paper/search", "query": keywords, "limit": limit,
             "fields": _S2_PAPER_FIELDS},
            lambda: _fetch_s2_search(keywords, limit))
    except Exception as e:
        logging.warning(f"Semantic Scholar keyword search failed: {e}")
        return []

    publications = []
    for paper in data:
        pmid = (paper.get("externalIds") or {}).get("PubMed")
        authors = [a.get("name", "") for a in (paper.get("authors") or [])]
        pub = {
            "Title": paper.get("title") or "N/A",
            "Authors": authors,
            "Abstract": paper.get("abstract") or "N/A",
            "Journal": paper.get("venue") or "N/A",
            "Publication Date": str(paper.get("year") or "N/A"),
            "PMID": pmid or "N/A",
            "Source": "SemanticScholar",
            "CitationCount": paper.get("citationCount") or 0,
            "S2_PaperId": paper.get("paperId"),
        }
        publications.append(pub)

    publications = [p for p in publications if p["Abstract"] != "N/A"]
    return publications


def _fetch_s2_snippets(query, limit):
    """Raises on failure, so a failure is never cached."""
    session = _s2_session()
    _s2_throttle()
    resp = session.get(
        f"{_S2_GRAPH_API}/snippet/search",
        params={"query": query, "limit": limit},
        headers=_s2_headers(),
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json().get("data", [])


def query_semantic_scholar_snippets(query, max_results=10):
    """Snippet search on Semantic Scholar (requires S2_API_KEY).
    Returns list of snippet dicts with paper metadata."""
    if not query or not isinstance(query, str) or query.strip() == "":
        return []
    if not _s2_headers().get("x-api-key"):
        logging.warning("S2_API_KEY not set; snippet search unavailable.")
        return []
    limit = min(max_results, 100)
    try:
        items = retrieval_cache.cached(
            "SemanticScholar",
            {"endpoint": "snippet/search", "query": query, "limit": limit},
            lambda: _fetch_s2_snippets(query, limit))
    except Exception as e:
        logging.warning(f"Semantic Scholar snippet search failed: {e}")
        return []

    results = []
    for item in items:
        snippet_text = ""
        if item.get("snippet"):
            snippet_text = item["snippet"].get("text", "")
        paper = item.get("paper", {})
        pmid = (paper.get("externalIds") or {}).get("PubMed")
        results.append({
            "snippet": snippet_text,
            "Title": paper.get("title") or "N/A",
            "Abstract": paper.get("abstract") or "N/A",
            "PMID": pmid or "N/A",
            "S2_PaperId": paper.get("paperId"),
            "Year": paper.get("year"),
            "CitationCount": paper.get("citationCount") or 0,
        })
    return results

def _fetch_pubmed_by_id(pubmed_id):
    """Raises on failure, so a failure is never cached."""
    from Bio import Entrez

    Entrez.email = "test@gmail.com"
    Entrez.tool = "PubMedQueryTool"
    with Entrez.efetch(db="pubmed", id=pubmed_id, rettype="medline",
                       retmode="text") as fetch_handle:
        return fetch_handle.read()


def query_pubmed_by_id(pubmed_id):
    from Bio import Medline
    from io import StringIO

    if not pubmed_id or not isinstance(pubmed_id, str):
        print(f"Invalid PubMed ID: {pubmed_id}")
        return None

    try:
        records_text = retrieval_cache.cached(
            "PubMed", {"endpoint": "efetch", "id": str(pubmed_id)},
            lambda: _fetch_pubmed_by_id(pubmed_id))

        records = list(Medline.parse(StringIO(records_text or "")))
        if not records:
            return None

        record = records[0]
        pub_info = {
            "Title": record.get("TI", "N/A"),
            "Authors": record.get("AU", []),
            "Abstract": record.get("AB", "N/A"),
            "Journal": record.get("JT", "N/A"),
            "Publication Date": record.get("DP", "N/A"),
            "PMID": record.get("PMID", pubmed_id),
            "Citation": record.get("SO", "N/A"),
            "Source": "PubMed",
        }

        return pub_info

    except Exception as e:
        print(f"Error querying PubMed ID {pubmed_id}: {e}")
        return None

# opentargets graphql 
# Schema reference: https://api.platform.opentargets.org/api/v4/graphql/schema
# API refernce: https://platform-docs.opentargets.org/data-access/graphql-api
import requests
import json

OT_GRAPHQL_URL = "https://api.platform.opentargets.org/api/v4/graphql"


def search_target_protein(protein):
    query = """
    query Search($queryString: String!) {
      search(queryString: $queryString) {
        hits {
          id
          entity
          name
        }
      }
    }
    """
    response = requests.post(
        OT_GRAPHQL_URL,
        json={"query": query, "variables": {"queryString": protein}}
    ).json()

    hits = response.get("data", {}).get("search", {}).get("hits", [])

    for hit in hits:
        if hit["entity"] == "target" and hit["name"].lower() == protein.lower():
            return hit["id"]

    for hit in hits:
        if hit["entity"] == "target":
            return hit["id"]

    return None


def query_target_description(ensembl_id):
    query = """
    query TargetProfileQuery($ensgId: String!) {
      target(ensemblId: $ensgId) {
        functionDescriptions
      }
    }
    """
    response = requests.post(
        OT_GRAPHQL_URL,
        json={"query": query, "variables": {"ensgId": ensembl_id}}
    ).json()

    if "errors" in response:
        raise ValueError(f"GraphQL error: {response['errors']}")

    descriptions = response.get("data", {}).get("target", {}).get("functionDescriptions", [])
    return descriptions[0] if descriptions else None

def query_target_known_drugs(ensembl_id, page_size=20):
    query = """
    query KnownDrugsQuery($ensgId: String!, $cursor: String, $freeTextQuery: String, $size: Int!) {
      target(ensemblId: $ensgId) {
        knownDrugs(cursor: $cursor, freeTextQuery: $freeTextQuery, size: $size) {
          count
          cursor
          rows {
            phase
            status
            urls {
              name
              url
            }
            disease {
              id
              name
            }
            drug {
              id
              name
              mechanismsOfAction {
                rows {
                  actionType
                  targets {
                    id
                  }
                }
              }
            }
            drugType
            mechanismOfAction
          }
        }
      }
    }
    """

    all_rows = []
    cursor = None

    while True:
        variables = {
            "ensgId": ensembl_id,
            "cursor": cursor,
            "freeTextQuery": "",
            "size": page_size
        }

        response = requests.post(OT_GRAPHQL_URL, json={"query": query, "variables": variables}).json()

        if "errors" in response:
            raise ValueError(f"GraphQL error: {response['errors']}")

        known_drugs = response.get("data", {}).get("target", {}).get("knownDrugs", {})
        rows = known_drugs.get("rows", [])
        all_rows.extend(rows)

        cursor = known_drugs.get("cursor")
        if not cursor:
            break  # No more pages

    return all_rows

def query_target_bibliography(ensembl_id):
    query = """
    query SimilarEntitiesQuery(
      $id: String!,
      $ids: [String!] = [],
      $startYear: Int = null,
      $startMonth: Int = null,
      $endYear: Int = null,
      $endMonth: Int = null,
      $cursor: String = null
    ) {
      target(ensemblId: $id) {
        literatureOcurrences(
          additionalIds: $ids,
          cursor: $cursor,
          startYear: $startYear,
          startMonth: $startMonth,
          endYear: $endYear,
          endMonth: $endMonth
        ) {
          count
          filteredCount
          earliestPubYear
          cursor
          rows {
            pmid
            pmcid
            publicationDate
          }
        }
      }
    }
    """

    variables = {
        "id": ensembl_id,
        "ids": [],
        "startYear": None,
        "startMonth": None,
        "endYear": None,
        "endMonth": None,
        "cursor": None
    }

    response = requests.post(
        OT_GRAPHQL_URL,
        json={"query": query, "variables": variables}
    ).json()

    if "errors" in response:
        raise ValueError(f"GraphQL error: {response['errors']}")

    rows = response.get("data", {}).get("target", {}).get("literatureOcurrences", {}).get("rows", [])
    return rows


def query_target_associated_diseases(ensembl_id, page_size=100):
    query = """
    query TargetAssociationsQuery(
        $id: String!,
        $index: Int!,
        $size: Int!,
        $sortBy: String!,
        $enableIndirect: Boolean!,
        $datasources: [DatasourceSettingsInput!],
        $rowsFilter: [String!],
        $facetFilters: [String!],
        $entitySearch: String!
    ) {
      target(ensemblId: $id) {
        id
        approvedSymbol
        associatedDiseases(
          page: {index: $index, size: $size},
          orderByScore: $sortBy,
          enableIndirect: $enableIndirect,
          datasources: $datasources,
          Bs: $rowsFilter,
          facetFilters: $facetFilters,
          BFilter: $entitySearch
        ) {
          count
          rows {
            disease {
              id
              name
            }
            score
            datasourceScores {
              id
              score
            }
          }
        }
      }
    }
    """

    datasources = [
        {"id": ds_id, "weight": 1, "propagate": True, "required": False}
        for ds_id in [
            "gwas_credible_sets", "gene_burden", "eva", "genomics_england",
            "gene2phenotype", "uniprot_literature", "uniprot_variants", "orphanet",
            "clingen", "cancer_gene_census", "intogen", "eva_somatic", "cancer_biomarkers",
            "chembl", "crispr_screen", "crispr", "slapenrich", "progeny", "reactome",
            "sysbio", "europepmc", "expression_atlas", "impc", "ot_crispr_validation",
            "ot_crispr", "encore"
        ]
    ]
    # Special weights
    for d in datasources:
        if d["id"] in {"slapenrich", "progeny", "sysbio", "europepmc", "expression_atlas", "impc", "ot_crispr", "ot_crispr_validation", "encore"}:
            d["weight"] = 0.5 if d["id"] not in {"europepmc", "expression_atlas", "impc"} else 0.2

    all_rows = []
    page_index = 0
    total_count = None

    while True:
        variables = {
            "id": ensembl_id,
            "index": page_index,
            "size": page_size,
            "sortBy": "score",
            "enableIndirect": False,
            "datasources": datasources,
            "rowsFilter": [],
            "facetFilters": [],
            "entitySearch": ""
        }

        response = requests.post(OT_GRAPHQL_URL, json={"query": query, "variables": variables}).json()

     
        if "errors" in response:
            raise ValueError(f"GraphQL error: {response['errors']}")

        data = response.get("data", {}).get("target", {}).get("associatedDiseases", {})
        rows = data.get("rows", [])
        all_rows.extend(rows)

        total_count = data.get("count", 0)
        if len(all_rows) >= total_count:
            break

        page_index += 1

    return all_rows


# ── Open Targets: clinical drug candidates for a target ───────────────────────
# The field list is part of the cache key. A schema change that silently drops a
# field would otherwise be answered from a corpus built against the old one --
# and the previous version of this module asked for `knownDrugs`, which the API
# no longer has, so this is not hypothetical.
_OT_DRUG_FIELDS = ("maxClinicalStage|drug{id,name,drugType,"
                   "mechanismsOfAction{uniqueActionTypes,rows{actionType,"
                   "mechanismOfAction}}}|diseases{disease{id,name}}")

_OT_DRUG_QUERY = """
query DrugCandidates($ensgId: String!) {
  target(ensemblId: $ensgId) {
    id
    approvedSymbol
    drugAndClinicalCandidates {
      count
      rows {
        maxClinicalStage
        drug {
          id
          name
          drugType
          mechanismsOfAction {
            uniqueActionTypes
            rows { actionType mechanismOfAction }
          }
        }
        diseases { disease { id name } }
      }
    }
  }
}
"""


def _fetch_target_drug_candidates(ensembl_id):
    """One Open Targets call. Raises on any failure, so nothing is cached.

    A GraphQL error is a failure, not an answer. Storing one would put "this
    target has no drugs" in the corpus permanently -- the same silent
    degradation an outage stored as a result would cause.
    """
    response = requests.post(
        OT_GRAPHQL_URL,
        json={"query": _OT_DRUG_QUERY, "variables": {"ensgId": ensembl_id}},
        timeout=30)
    response.raise_for_status()
    payload = response.json()
    if payload.get("errors"):
        raise ValueError(f"Open Targets GraphQL error: {payload['errors']}")
    if "data" not in payload:
        raise ValueError(f"Open Targets returned no data block: {payload}")
    target = (payload.get("data") or {}).get("target")
    if target is None:
        # A target the platform does not know is a real answer: no candidates.
        return []
    rows = ((target.get("drugAndClinicalCandidates") or {}).get("rows")) or []
    out = []
    for row in rows:
        drug = row.get("drug") or {}
        if not (drug.get("id") and drug.get("name")):
            continue
        mechanisms = drug.get("mechanismsOfAction") or {}
        actions = [str(a).strip() for a in
                   (mechanisms.get("uniqueActionTypes") or []) if str(a).strip()]
        # `diseases` carries null entries for indications the platform could not
        # resolve; they are absences, not diseases.
        indications = [
            {"id": d["disease"]["id"], "name": d["disease"].get("name") or ""}
            for d in (row.get("diseases") or [])
            if (d or {}).get("disease") and (d["disease"] or {}).get("id")]
        out.append({
            "drug_id": drug["id"],
            "drug_name": drug["name"],
            "drug_type": drug.get("drugType") or "",
            "max_clinical_stage": row.get("maxClinicalStage") or "",
            "action_types": actions,
            "mechanisms": [r.get("mechanismOfAction") or "" for r in
                           (mechanisms.get("rows") or [])],
            "indications": indications,
            "target_symbol": target.get("approvedSymbol") or "",
        })
    return out


def query_target_drug_candidates(ensembl_id):
    """Clinical drug candidates acting on `ensembl_id`, from Open Targets.

    Returns list[dict] carrying the direction (``action_types``) and the stage
    (``max_clinical_stage``) the platform reports, plus the indications the
    drug is studied or approved for. Those three are what makes a drug edge a
    directed, quantified, cross-disease relation rather than a bare adjacency --
    which is the whole reason the topological projection can carry it.

    An empty list is returned for an unknown target and for a failure alike;
    the difference is that a failure is not cached, so a later run retries it.
    """
    ensembl_id = str(ensembl_id or "").strip()
    if not ensembl_id:
        return []
    try:
        return retrieval_cache.cached(
            "OpenTargets",
            {"endpoint": "graphql/drugAndClinicalCandidates",
             "ensembl_id": ensembl_id, "fields": _OT_DRUG_FIELDS},
            lambda: _fetch_target_drug_candidates(ensembl_id))
    except Exception as exc:
        logging.warning(f"Open Targets drug candidates failed for "
                        f"{ensembl_id}: {exc}")
        return []
