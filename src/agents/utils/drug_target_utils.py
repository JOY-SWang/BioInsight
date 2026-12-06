import html
import re
from collections import defaultdict


DRUG_CATEGORY_KEYWORDS = {
  "Synaptic Mod.": [
    "synap", "neuro", "axon", "vesicle", "transmitter", "acetylcholin",
    "glutamat", "dopamin", "seroton",
  ],
  "Anti-inflammatory": [
    "interleukin", "cytokine", "immun", "inflam", "complement",
    "tumor necrosis", "interferon", "lymphocyte", "macrophage",
  ],
  "Metabolic/Lipid": [
    "lipid", "cholesterol", "lipoprotein", "metabolic", "triglyceride",
    "apolipoprotein", "glucose", "insulin", "adipose",
  ],
  "Anti-fibrotic": [
    "collagen", "fibros", "matrix", "elastin", "fibroblast",
    "extracellular matrix", "laminin", "connective",
  ],
}


GENERIC_DRUG_CATEGORIES = {"", "Exploratory target biology", "Targeted Therapy"}


MECHANISM_AXES = [
  {
    "name": "Inflammation, cytokine signaling, and immune regulation",
    "keywords": [
      "immune", "immun", "inflamm", "cytokine", "interleukin", "tumor necrosis",
      "interferon", "complement", "chemokine", "leukocyte", "lymphocyte",
      "macrophage", "t cell", "b cell",
    ],
    "context": (
      "This axis can support inflammation-focused target validation and comparison "
      "with immune-modulating therapeutic contexts when the disease setting makes "
      "that clinically relevant."
    ),
  },
  {
    "name": "Neuroimmune, synaptic, and neuronal signaling",
    "keywords": [
      "neuro", "neuron", "synap", "axon", "dopamine", "serotonin",
      "acetylcholin", "glutamate", "brain", "vesicle", "neurotrans",
    ],
    "context": (
      "This axis provides a pathway-level context for neuronal or neuroimmune "
      "mechanisms, but it does not by itself identify a neuropsychiatric or "
      "neurologic treatment strategy."
    ),
  },
  {
    "name": "Vascular remodeling, extracellular matrix, and tissue structure",
    "keywords": [
      "vascular", "vessel", "angiogenesis", "endothelial", "extracellular",
      "matrix", "collagen", "laminin", "fibrosis", "fibroblast", "remodel",
      "platelet", "coagulation",
    ],
    "context": (
      "This axis can help interpret remodeling, vascular, or matrix-related "
      "disease biology and can prioritize follow-up assays around tissue-level "
      "mechanisms."
    ),
  },
  {
    "name": "Metabolic, lipid, endocrine, and stress-response biology",
    "keywords": [
      "metabolic", "metabolism", "lipid", "cholesterol", "lipoprotein",
      "glucose", "insulin", "adipose", "endocrine", "stress", "oxidative",
      "mitochond",
    ],
    "context": (
      "This axis can place candidate proteins into metabolic or endocrine-stress "
      "contexts, which is useful for hypothesis generation and guideline-aware "
      "comparison without implying medication choice."
    ),
  },
  {
    "name": "Cell trafficking, secretion, endoplasmic-reticulum biology, and proteostasis",
    "keywords": [
      "traffick", "transport", "vesicle", "secret", "endocyt", "lysosome",
      "autophagy", "endoplasmic", "unfolded protein", "proteostasis",
      "protein processing",
    ],
    "context": (
      "This axis highlights cell-state and protein-handling mechanisms that may "
      "explain why circulating protein signals converge across multiple pathways."
    ),
  },
  {
    "name": "Barrier, epithelial, host-response, and microbial-interaction biology",
    "keywords": [
      "barrier", "epithelial", "mucosal", "gut", "host", "infection",
      "microbial", "microbiome", "pathogen",
    ],
    "context": (
      "This axis is most useful as a contextual clue for barrier or host-response "
      "biology and should be treated as mechanistic interpretation, not clinical "
      "direction."
    ),
  },
  {
    "name": "Receptor, ligand, growth-factor, and intracellular signaling",
    "keywords": [
      "receptor", "ligand", "kinase", "growth factor", "signal", "signaling",
      "jak", "stat", "mapk", "wnt", "tgf",
    ],
    "context": (
      "This axis can identify signaling neighborhoods where targetability may be "
      "more plausible, especially when combined with drug-gene or literature evidence."
    ),
  },
]


def _safe_text(value) -> str:
  if value is None:
    return ""
  return str(value).strip()


def _escape(value) -> str:
  return html.escape(_safe_text(value), quote=True)


def _parse_float(value):
  if value is None:
    return None
  text = str(value).strip()
  if not text:
    return None
  text = text.replace(",", "")
  text = text.replace("×", "e").replace("x", "e")
  text = re.sub(r"10\s*[\^−-]\s*(\d+)", r"1e-\1", text)
  try:
    return float(text)
  except ValueError:
    match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    if match:
      try:
        return float(match.group(0))
      except ValueError:
        return None
  return None


def _parse_pvalue(value):
  return _parse_float(value)


def _field_from_js(text: str, field: str) -> str:
  match = re.search(rf"\b{re.escape(field)}\s*:\s*'([^']*)'", text)
  if match:
    return match.group(1)
  match = re.search(rf'\b{re.escape(field)}\s*:\s*"([^"]*)"', text)
  if match:
    return match.group(1)
  return ""


def _number_field_from_js(text: str, field: str):
  match = re.search(rf"\b{re.escape(field)}\s*:\s*([-+]?\d*\.?\d+)", text)
  if not match:
    return None
  try:
    return float(match.group(1))
  except ValueError:
    return None


def _bool_field_from_js(text: str, field: str):
  match = re.search(rf"\b{re.escape(field)}\s*:\s*(true|false)", text, re.IGNORECASE)
  if not match:
    return None
  return match.group(1).lower() == "true"


def classify_drug_category(protein_info: dict) -> str:
  desc = _safe_text(protein_info.get("desc", "")).lower()
  for label, keywords in DRUG_CATEGORY_KEYWORDS.items():
    if any(keyword in desc for keyword in keywords):
      return label
  return "Exploratory target biology"


def parse_network_evidence(drug_nodes=None, edges=None) -> dict:
  """Extract drug-category, drug–target, and retained PPI evidence from v3 graph elements."""
  drug_nodes = drug_nodes or []
  edges = edges or []
  nodes_by_id = {}

  for node in drug_nodes:
    if isinstance(node, dict):
      data = node.get("data", node)
      node_id = _safe_text(data.get("id"))
      if not node_id:
        continue
      nodes_by_id[node_id] = {
        "id": node_id,
        "name": _safe_text(data.get("name")),
        "subtype": _safe_text(data.get("subtype")),
        "record_source": _safe_text(data.get("record_source")),
        "approved": bool(data.get("approved")),
        "score": _parse_float(data.get("score")),
      }
      continue

    text = str(node)
    node_id = _field_from_js(text, "id")
    if not node_id:
      continue
    nodes_by_id[node_id] = {
      "id": node_id,
      "name": _field_from_js(text, "name"),
      "subtype": _field_from_js(text, "subtype"),
      "record_source": _field_from_js(text, "record_source"),
      "approved": bool(_bool_field_from_js(text, "approved")),
      "score": _number_field_from_js(text, "score"),
    }

  category_by_gene = {}
  pharmaco_by_gene = defaultdict(list)
  ppi_degree = defaultdict(int)
  ppi_partners = defaultdict(list)
  ppi_edge_count = 0

  for edge in edges:
    if isinstance(edge, dict):
      data = edge.get("data", edge)
      source = _safe_text(data.get("source"))
      target = _safe_text(data.get("target"))
      edge_type = _safe_text(data.get("edge_type"))
      score = _parse_float(data.get("score"))
    else:
      text = str(edge)
      source = _field_from_js(text, "source")
      target = _field_from_js(text, "target")
      edge_type = _field_from_js(text, "edge_type")
      score = _number_field_from_js(text, "score")

    if not source or not target:
      continue

    if edge_type == "drug_cat":
      drug = nodes_by_id.get(target) or nodes_by_id.get(source)
      gene = source if target in nodes_by_id else target
      if drug and gene:
        category_by_gene[gene] = drug.get("name") or "Drug category"
    elif edge_type == "pharmaco":
      drug = nodes_by_id.get(target) or nodes_by_id.get(source)
      gene = source if target in nodes_by_id else target
      if drug and gene:
        pharmaco_by_gene[gene].append({
          "name": drug.get("name") or drug.get("id"),
          "approved": bool(drug.get("approved")),
          "source": drug.get("record_source") or "",
          "score": drug.get("score"),
        })
    elif edge_type == "ppi":
      ppi_edge_count += 1
      ppi_degree[source] += 1
      ppi_degree[target] += 1
      if score is not None:
        ppi_partners[source].append({"gene": target, "score": score})
        ppi_partners[target].append({"gene": source, "score": score})

  for gene, drugs in pharmaco_by_gene.items():
    seen = set()
    unique = []
    for drug in sorted(drugs, key=lambda d: (not d.get("approved"), -float(d.get("score") or 0), d.get("name", ""))):
      key = _safe_text(drug.get("name")).lower()
      if key in seen:
        continue
      seen.add(key)
      unique.append(drug)
    pharmaco_by_gene[gene] = unique

  for gene, partners in ppi_partners.items():
    partners.sort(key=lambda p: (-float(p.get("score") or 0), p.get("gene", "")))

  return {
    "category_by_gene": category_by_gene,
    "pharmaco_by_gene": dict(pharmaco_by_gene),
    "ppi_degree": dict(ppi_degree),
    "ppi_partners": dict(ppi_partners),
    "ppi_edge_count": ppi_edge_count,
  }


def _pathway_names_for_gene(gene: str, info: dict, pathways: list[dict]) -> list[str]:
  pathway_by_id = {_safe_text(pw.get("id")): pw for pw in pathways or []}
  names = []
  for pid in info.get("pathway_ids") or []:
    pw = pathway_by_id.get(pid)
    if pw and pw.get("name"):
      names.append(_safe_text(pw.get("name")))
  for pw in pathways or []:
    if gene in (pw.get("proteins") or []) and pw.get("name"):
      names.append(_safe_text(pw.get("name")))
  return list(dict.fromkeys(name for name in names if name))


def _statistical_score(hr_float, p_value) -> int:
  score = 0
  if p_value is not None:
    if p_value <= 5e-8:
      score += 3
    elif p_value <= 1e-5:
      score += 2
    elif p_value <= 0.05:
      score += 1
  try:
    delta = abs(float(hr_float) - 1.0)
  except (TypeError, ValueError):
    delta = 0.0
  if delta >= 1.5:
    score += 2
  elif delta >= 0.5:
    score += 1
  return score


def _targetability_tier(score: int, drugs: list[dict], category: str, lit_count: int, pathway_hits: int) -> str:
  has_approved = any(d.get("approved") for d in drugs)
  has_drug = bool(drugs)
  has_specific_category = category not in GENERIC_DRUG_CATEGORIES
  if has_approved and score >= 6:
    return "Higher translational evidence"
  if has_drug and score >= 5:
    return "Moderate translational evidence"
  if has_specific_category and lit_count > 0 and pathway_hits > 0:
    return "Moderate mechanistic targetability signal"
  return "Exploratory hypothesis"


def build_drug_target_evidence(
    disease_name: str,
    pathways: list[dict] | None,
    proteins: dict | None,
    drug_nodes=None,
    edges=None,
    top_n: int = 6,
) -> dict:
  """Build a conservative, structured evidence package for clinical implication writing."""
  pathways = pathways or []
  proteins = proteins or {}
  network = parse_network_evidence(drug_nodes=drug_nodes, edges=edges)
  pharmaco_by_gene = network["pharmaco_by_gene"]
  category_by_gene = network["category_by_gene"]
  ppi_degree = network["ppi_degree"]

  candidates = []
  for gene, info in proteins.items():
    hr_float = _parse_float(info.get("hr_float"))
    if hr_float is None:
      hr_float = _parse_float(info.get("hr_val")) or 1.0
    p_value = _parse_pvalue(info.get("pval_str"))
    lit_count = int(info.get("lit_count") or 0)
    pathway_hits = int(info.get("pathway_hits") or 0)
    drugs = pharmaco_by_gene.get(gene, [])
    category = category_by_gene.get(gene) or classify_drug_category(info)
    pathway_names = _pathway_names_for_gene(gene, info, pathways)
    degree = int(ppi_degree.get(gene) or 0)

    score = _statistical_score(hr_float, p_value)
    if lit_count >= 3:
      score += 2
    elif lit_count > 0:
      score += 1
    if pathway_hits >= 2:
      score += 2
    elif pathway_hits > 0:
      score += 1
    if any(d.get("approved") for d in drugs):
      score += 3
    elif drugs:
      score += 2
    if category not in GENERIC_DRUG_CATEGORIES:
      score += 1
    if degree >= 3:
      score += 1

    evidence_tags = []
    evidence_tags.append(f"HR={_safe_text(info.get('hr_val') or hr_float)}; P={_safe_text(info.get('pval_str') or 'not reported')}")
    if lit_count:
      evidence_tags.append(f"{lit_count} PubMed reference{'s' if lit_count != 1 else ''} extracted from displayed sections")
    if pathway_hits:
      evidence_tags.append(f"{pathway_hits} displayed pathway link{'s' if pathway_hits != 1 else ''}")
    if drugs:
      approved = [d["name"] for d in drugs if d.get("approved")]
      if approved:
        evidence_tags.append("Recorded approved drug link: " + ", ".join(approved[:3]))
      else:
        evidence_tags.append("Recorded drug–target link: " + ", ".join(d["name"] for d in drugs[:3]))
    if degree:
      evidence_tags.append(f"retained PPI degree {degree}")

    candidates.append({
      "gene": gene,
      "description": _safe_text(info.get("desc")),
      "hr": _safe_text(info.get("hr_val") or hr_float),
      "p_value": _safe_text(info.get("pval_str") or ""),
      "lit_count": lit_count,
      "pathway_hits": pathway_hits,
      "pathways": pathway_names[:5],
      "drug_category": category,
      "drug_targets": drugs[:4],
      "ppi_degree": degree,
      "score": score,
      "tier": _targetability_tier(score, drugs, category, lit_count, pathway_hits),
      "evidence_tags": evidence_tags,
    })

  candidates.sort(
    key=lambda c: (
      -c["score"],
      -len(c["drug_targets"]),
      -c["lit_count"],
      -c["pathway_hits"],
      c["gene"],
    )
  )

  axes = collect_mechanism_axes(pathways, proteins, candidates[:max(top_n, 1)])
  return {
    "disease_name": disease_name,
    "candidate_targets": candidates[:top_n],
    "mechanism_axes": axes,
    "evidence_scope": {
      "protein_count": len(proteins),
      "displayed_pathway_count": len(pathways),
      "retained_ppi_edge_count": network["ppi_edge_count"],
      "drug_target_gene_count": sum(1 for drugs in pharmaco_by_gene.values() if drugs),
    },
    "clinical_caution": (
      "BioInsight provides hypothesis-generation support only. The drug and pathway "
      "annotations summarize retained statistical, literature, pathway, drug–target, and "
      "network evidence; they do not constitute clinical treatment recommendations, "
      "prescribing guidance, or proof of efficacy. Any guideline discussion should be "
      "read as contextual comparison with clinical-practice literature, not as a "
      "recommendation to use or avoid a therapy."
    ),
  }


def collect_mechanism_axes(pathways: list[dict], proteins: dict, candidates: list[dict]) -> list[dict]:
  axes = []
  for axis in MECHANISM_AXES:
    pathway_hits = []
    protein_hits = []
    for pw in pathways or []:
      text = " ".join([
        _safe_text(pw.get("name")),
        _safe_text(pw.get("summary")),
        _safe_text(pw.get("context")),
        _safe_text(pw.get("source")),
      ]).lower()
      if any(keyword in text for keyword in axis["keywords"]):
        pathway_hits.append(_safe_text(pw.get("name")))
    for cand in candidates:
      info = proteins.get(cand["gene"], {}) if proteins else {}
      text = " ".join([
        cand["gene"],
        _safe_text(cand.get("description")),
        _safe_text(info.get("desc")),
        _safe_text(cand.get("drug_category")),
      ]).lower()
      if any(keyword in text for keyword in axis["keywords"]):
        protein_hits.append(cand["gene"])
    pathway_hits = list(dict.fromkeys(p for p in pathway_hits if p))
    protein_hits = list(dict.fromkeys(p for p in protein_hits if p))
    if pathway_hits or protein_hits:
      axes.append({
        "name": axis["name"],
        "pathways": pathway_hits[:4],
        "proteins": protein_hits[:6],
        "context": axis["context"],
      })
  return axes[:5]


def _format_drug_list(drugs: list[dict]) -> str:
  if not drugs:
    return ""
  parts = []
  for drug in drugs:
    label = _safe_text(drug.get("name"))
    if not label:
      continue
    details = [s for s in [drug.get("source"), "approved" if drug.get("approved") else None] if s]
    if details:
      label += " (" + ", ".join(details) + ")"
    parts.append(label)
  return ", ".join(parts)


def _category_context_text(category: str) -> str:
  category = _safe_text(category).rstrip(".")
  if category in GENERIC_DRUG_CATEGORIES:
    return "No specific drug-category class was inferred from the retained protein definition."
  return f"Keyword-derived category context: {category}."


def render_drug_target_summary_html(evidence: dict, *, include_title: bool = False) -> str:
  candidates = evidence.get("candidate_targets") or []
  axes = evidence.get("mechanism_axes") or []
  scope = evidence.get("evidence_scope") or {}
  title = "<h2>Drug Target / Clinical Implication Summary</h2>\n" if include_title else ""

  if not candidates:
    candidate_html = (
      "<p>No candidate target summary could be generated because no protein-level "
      "evidence was available in the supplied data structure.</p>"
    )
  else:
    rows = []
    for cand in candidates:
      drugs = _format_drug_list(cand.get("drug_targets") or [])
      if not drugs:
        drugs = "No drug–target link retained in this view."
      category = _safe_text(cand.get("drug_category"))
      drugs += " " + _category_context_text(category)
      pathway_text = ", ".join(cand.get("pathways") or [])
      if pathway_text:
        pathway_text = f" Associated pathways include {pathway_text}."
      evidence_text = "; ".join(cand.get("evidence_tags") or [])
      combined_evidence = evidence_text
      if pathway_text:
        combined_evidence = (combined_evidence.rstrip(".") + ". " + pathway_text.strip()).strip()
      rows.append(
        "<tr>"
        f"<td><strong>{_escape(cand.get('gene'))}</strong><br><span class=\"clinical-muted\">{_escape(cand.get('description'))}</span></td>"
        f"<td>{_escape(combined_evidence)}</td>"
        f"<td>{_escape(drugs)}</td>"
        f"<td>{_escape(cand.get('tier'))}</td>"
        "</tr>"
      )
    candidate_html = (
      "<table class=\"candidate-table\">"
      "<thead><tr><th>Protein</th><th>Evidence used</th><th>Drug / targetability evidence</th><th>Interpretation status</th></tr></thead>"
      "<tbody>"
      + "".join(rows)
      + "</tbody></table>"
    )

  if axes:
    axis_items = []
    for axis in axes:
      support = []
      if axis.get("pathways"):
        support.append("pathways: " + ", ".join(axis["pathways"]))
      if axis.get("proteins"):
        support.append("candidate proteins: " + ", ".join(axis["proteins"]))
      axis_items.append(
        "<li>"
        f"<strong>{_escape(axis.get('name'))}</strong><br>"
        f"<span>{_escape('; '.join(support) or 'supported by retained pathway text')}</span><br>"
        f"<span class=\"clinical-muted\">{_escape(axis.get('context'))}</span>"
        "</li>"
      )
    axes_html = "<ul class=\"axis-list\">" + "".join(axis_items) + "</ul>"
  else:
    axes_html = (
      "<p>No higher-level therapeutic mechanism axis was inferred from the retained "
      "pathway names, summaries, or protein definitions.</p>"
    )

  scope_text = (
    f"This summary uses {int(scope.get('protein_count') or 0)} protein records, "
    f"{int(scope.get('displayed_pathway_count') or 0)} displayed pathway sections, "
    f"{int(scope.get('retained_ppi_edge_count') or 0)} retained protein-association edges, "
    f"and recorded drug–target links for {int(scope.get('drug_target_gene_count') or 0)} "
    f"gene{'s' if int(scope.get('drug_target_gene_count') or 0) != 1 else ''}. "
  )

  return (
    title
    + "<div class=\"clinical-summary\">"
    + "<h3>Candidate drug targets</h3>"
    + f"<p>{_escape(scope_text)}</p>"
    + candidate_html
    + "<h3>Drug/pathway-level therapeutic context</h3>"
    + axes_html
    + "<h3>Clinical-practice caution</h3>"
    + f"<div class=\"clinical-caution\">{_escape(evidence.get('clinical_caution'))}</div>"
    + "</div>"
  )


def render_drug_target_summary_markdown(evidence: dict) -> str:
  candidates = evidence.get("candidate_targets") or []
  axes = evidence.get("mechanism_axes") or []
  scope = evidence.get("evidence_scope") or {}
  lines = [
    "## Drug Target / Clinical Implication Summary",
    "",
    "### Candidate drug targets",
    "",
    (
      f"This summary uses {int(scope.get('protein_count') or 0)} protein records, "
      f"{int(scope.get('displayed_pathway_count') or 0)} displayed pathway sections, "
      f"{int(scope.get('retained_ppi_edge_count') or 0)} retained protein-association edges, "
      f"and recorded drug–target links for {int(scope.get('drug_target_gene_count') or 0)} genes. "
    ),
    "",
  ]
  if candidates:
    lines.extend([
      "| Protein | Evidence used | Drug / targetability evidence | Interpretation status |",
      "| --- | --- | --- | --- |",
    ])
    for cand in candidates:
      drugs = _format_drug_list(cand.get("drug_targets") or [])
      if not drugs:
        drugs = "No drug–target link retained in this view."
      category = _safe_text(cand.get("drug_category"))
      drugs += " " + _category_context_text(category)
      evidence_text = "; ".join(cand.get("evidence_tags") or [])
      if cand.get("pathways"):
        evidence_text = (
          evidence_text.rstrip(".")
          + ". Associated pathways include "
          + ", ".join(cand["pathways"])
          + "."
        ).strip()
      lines.append(
        f"| {cand.get('gene', '')} | {evidence_text} | {drugs} | {cand.get('tier', '')} |"
      )
  else:
    lines.append("No candidate target summary could be generated because no protein-level evidence was supplied.")

  lines.extend(["", "### Drug/pathway-level therapeutic context", ""])
  if axes:
    for axis in axes:
      support = []
      if axis.get("pathways"):
        support.append("pathways: " + ", ".join(axis["pathways"]))
      if axis.get("proteins"):
        support.append("candidate proteins: " + ", ".join(axis["proteins"]))
      lines.append(
        f"- {axis.get('name')}: {'; '.join(support) or 'supported by retained pathway text'}. "
        f"{axis.get('context')}"
      )
  else:
    lines.append("No higher-level therapeutic mechanism axis was inferred from the retained evidence.")

  lines.extend([
    "",
    "### Clinical-practice caution",
    "",
    evidence.get("clinical_caution", ""),
  ])
  return "\n".join(lines).strip() + "\n"
