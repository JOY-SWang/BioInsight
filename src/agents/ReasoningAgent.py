from .Agent import *
from .utils.reasoning_utils import *
from .utils.query_utils import summarize_ppi_data
from .utils.drug_target_utils import build_drug_target_evidence
from .prompts.reasoning_prompt_templates import *

import os
import json
import re
import uuid

__init__ = """"""


def _extract_json_blob(raw_response: str):
  """Pull the first JSON object/array out of an LLM response (fenced or bare)."""
  if not raw_response:
    return None
  text = str(raw_response).strip()
  if "```json" in text:
    text = text.split("```json", 1)[1].split("```", 1)[0].strip()
  elif "```" in text:
    # generic fenced block
    parts = text.split("```")
    if len(parts) >= 2:
      cand = parts[1]
      if cand.lstrip().startswith("json"):
        cand = cand.lstrip()[4:]
      text = cand.strip()
  # bare object / array
  if not (text.startswith("{") or text.startswith("[")):
    m = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", text)
    if m:
      text = m.group(1)
  return text


def _loads_json_lenient(blob: str):
  """json.loads with a few common LLM repairs; raises JSONDecodeError on failure."""
  try:
    return json.loads(blob)
  except json.JSONDecodeError:
    # trailing commas before } or ]
    repaired = re.sub(r",\s*([}\]])", r"\1", blob)
    # smart quotes
    repaired = repaired.replace("\u201c", '"').replace("\u201d", '"').replace("\u2019", "'")
    return json.loads(repaired)


def _parse_llm_json(raw_response, fallback=None):
  """
  Parse LLM JSON safely. On failure return ``fallback`` (or a structured
  pathway-like dict built from the raw text when fallback is None).
  """
  blob = _extract_json_blob(raw_response)
  if blob:
    try:
      return _loads_json_lenient(blob)
    except (json.JSONDecodeError, TypeError, ValueError) as e:
      print(f"Warning: failed to parse LLM JSON ({e}); using fallback")
  if fallback is not None:
    return fallback
  # Default pathway-shaped fallback so run.py can call .get(...)
  text = (raw_response or "").strip()
  return {
    "description": text[:500] if text else "",
    "explanation": text,
    "citations": [],
  }


def _with_revision(prompt, revision_note):
  """Append evidence-continuity gate feedback to a prompt.

  A rejected artifact is returned to this agent for a revision rather than
  silently repaired, so the corrective points are appended verbatim to the
  original prompt and the response format is left unchanged.
  """
  if not revision_note:
    return prompt
  return f"{prompt}\n\n# REQUIRED CORRECTIONS\n{revision_note}\n"


class ReasoningAgent(Agent):
  def __init__(self, model, **kwargs):
    super().__init__("ReasoningAgent", model, **kwargs)
    
  def get_agent_info(self):
    info = """
    - Objective: Analyze the queried results, and write each part of document.
    - Task:
        - Reason and summarize for each enriched biological pathway
            - Overview: How many overlapping proteins with this pathway? Mention there is a figure for the PPI network.
            - Key proteins: Highlight the key proteins with functions that relevant with this disease.
              - If there is a cluster of proteins function together, introduce the cluster together.
            - Summary: Summarize the pathway with a few sentences.
        - Build structured drug-target and clinical implication evidence for WritingAgent.
    """
    for line in info.split("\n"):
      print("|", line)
    return info
  
  def generate_ppi_info(self, proteins_list, query_agent, img_dir="results/imgs"):
    extracted_ppi_data, single_protein = query_agent.act("PPI", {"target_proteins": proteins_list})
    ppi_summary = summarize_ppi_data(proteins_list, extracted_ppi_data)
    if extracted_ppi_data is None:
        return len(proteins_list), None, None, None, ppi_summary
    filename = f"{img_dir}/{uuid.uuid4()}.png"
    protein_list = extracted_ppi_data["protein1"].tolist() + extracted_ppi_data["protein2"].tolist() + (single_protein or [])
    protein_list = list(set(protein_list))
    web_url = None
    if protein_list:
      image_path, web_url = generate_string_network_image_and_link_to_webpage(protein_list, filename)
      filename = filename.replace(img_dir, "imgs")
    else:
      filename = None
    if not web_url:
      web_url = None
    return len(proteins_list), extracted_ppi_data, filename, web_url, ppi_summary
  
########################################################
########### Pathway-Disease Analysis ###################
########################################################

  def generate_pathway_section_overview(self, pathway_infos, disease_name, revision_note=""):
    formatted_pathways = format_pathways(pathway_infos)
    prompt = pathway_overview_prompt_template.format(formatted_pathways=formatted_pathways, disease_name=disease_name)
    return self.t2t_generate(_with_revision(prompt, revision_note), pathway_overview_sys_tempalte)
  
  def generate_pathway_overview_tbl(self, pathway_infos):
    if pathway_infos is None:
      return None
    return pathway_overview_tbl(pathway_infos)

  def generate_supporting_evidence_tbl(self, evidence_infos):
    if evidence_infos is None:
      return None
    return supporting_evidence_tbl(evidence_infos)
  
  def generate_pathway_analysis(self, disease_name, pathway_info, publication_info, revision_note=""):
    prompt = pathway_reasoning_prompt_template.format(disease_name=disease_name, pathway_info=pathway_info, publication_info=publication_info)
    raw_response = self.t2t_generate(_with_revision(prompt, revision_note), pathway_reasoning_sys_tempalte)
    parsed = _parse_llm_json(raw_response)
    if isinstance(parsed, dict):
      parsed.setdefault("description", "")
      parsed.setdefault("explanation", "")
      parsed.setdefault("citations", [])
      return parsed
    # unexpected shape
    return {
      "description": str(parsed)[:500],
      "explanation": str(parsed),
      "citations": [],
    }
  
  def generate_gap_resolution(self, disease_name, gap_description, gap_context,
                              publications, revision_note="", records=None,
                              length="four", template="records", account=False,
                              source_note="", draft="", account_rules="items"):
    """Interpret a packet retrieved for one unresolved question.

    ``records`` are typed evidence records beside the publications. Only the
    BioInsight-1k adapter supplies them; without them the prompt is the one the
    pipeline has always used. The rest applies only when records are supplied:
    ``length`` is a key of ``RECORDS_LENGTHS``; ``template="uniform"`` renders
    ``records`` -- which then hold the publications too -- as one list with one
    citation form; ``account`` asks for a decision on every item, which only
    the uniform template supports, under the rules ``account_rules`` names in
    ``ACCOUNTING_RULES`` ("items", as arms C and CP ran; "statements", as the
    statement-level gate reads them).
    """
    fields = dict(
      disease_name=disease_name,
      gap_description=gap_description,
      gap_context=gap_context or "No further context was recorded.",
      publication_info=format_publications(publications),
    )
    if template == "handoff":
      prompt = gap_resolution_handoff_prompt_template.format(
        disease_name=disease_name,
        gap_description=gap_description,
        source_note=source_note,
        draft=draft,
        instructions=gap_context,
      )
      system = gap_resolution_uniform_sys_tempalte
    elif records and template == "uniform":
      rules, field = ACCOUNTING_RULES[account_rules]
      prompt = gap_resolution_uniform_prompt_template.format(
        evidence_info=format_records(records), evidence_count=len(records),
        length=RECORDS_LENGTHS[length],
        accounting_rules=(rules.format(n=len(records),
                                       string_scores=string_scores_line(records))
                          if account else ""),
        accounting_field=field if account else "",
        **fields)
      system = gap_resolution_uniform_sys_tempalte
    elif records:
      prompt = gap_resolution_records_prompt_template.format(
        record_info=format_records(records), length=RECORDS_LENGTHS[length],
        **fields)
      system = gap_resolution_records_sys_tempalte
    else:
      prompt = gap_resolution_prompt_template.format(**fields)
      system = gap_resolution_sys_tempalte
    raw_response = self.t2t_generate(_with_revision(prompt, revision_note), system)
    parsed = _parse_llm_json(
      raw_response,
      fallback={"resolution": raw_response or "", "resolved": False,
                "citations": [], "evidence_assessment": [],
                "certainty": "low", "gaps": []},
    )
    if isinstance(parsed, dict):
      parsed.setdefault("resolution", "")
      parsed.setdefault("resolved", False)
      parsed.setdefault("citations", [])
      return parsed
    return {"resolution": str(parsed), "resolved": False, "citations": [],
            "evidence_assessment": [], "certainty": "low", "gaps": []}

########################################################
########### Function Enrichment Analysis ###############
########################################################

  def generate_cluster_function_analysis(self, extracted_ppi_data, disease_name, query_agent, ppi_summary=None, revision_note=""):
    clusters = query_agent.act("Cluster", {"extracted_ppi_data": extracted_ppi_data})
    cluster_functions = {}
    if clusters is None:
      return None, None
    if len(clusters) != 0:
      for cluster in clusters:
        cluster_name = "-".join(cluster)
        functions = query_agent.act("Function_Records", {"target_proteins": cluster})
        if functions is None:
          continue
        cluster_set = set(cluster)
        if extracted_ppi_data is not None and not extracted_ppi_data.empty:
          cluster_edges = extracted_ppi_data[
            extracted_ppi_data["protein1"].isin(cluster_set) &
            extracted_ppi_data["protein2"].isin(cluster_set)
          ]
        else:
          cluster_edges = extracted_ppi_data
        cluster_ppi_summary = summarize_ppi_data(cluster, cluster_edges)
        prompt = cluster_function_reasoning_prompt_template.format(
          formatted_proteins_functions=format_proteins_functions(functions),
          ppi_network_summary=format_ppi_summary(cluster_ppi_summary),
          ppi_edge_evidence=format_ppi_knowledge_entries(cluster_edges.head(20) if cluster_edges is not None else None),
          disease_name=disease_name
        )
        raw_response = self.t2t_generate(_with_revision(prompt, revision_note), cluster_function_reasoning_sys_tempalte)
        parsed = _parse_llm_json(
          raw_response,
          fallback={"explanation": raw_response or "", "citations": []},
        )
        cluster_functions[cluster_name] = parsed
    return clusters, cluster_functions
  
  def generate_protein_function_analysis(self, proteins_list, disease_name, query_agent, revision_note="", function_records=None):
    # Full records carry the organism qualifier and the PubMed identifiers the
    # citation instructions refer to. The orchestrator may supply them so the
    # same records back both the prompt and the gate's validation context.
    functions = function_records
    if functions is None:
      functions = query_agent.act("Function_Records", {"target_proteins": proteins_list})
    if functions is None:
      return None
    prompt = protein_function_reasoning_prompt_template.format(formatted_proteins_functions=format_proteins_functions(functions), disease_name=disease_name)
    raw_response = self.t2t_generate(_with_revision(prompt, revision_note), protein_function_reasoning_sys_tempalte)
    return _parse_llm_json(
      raw_response,
      fallback={"explanation": raw_response or "", "citations": []},
    )    
  def summarize_function_enrichment(self, protein_count, ppi_filename, ppi_web_url, protein_functions, cluster_functions, ppi_summary=None):
    response = {
      "protein_count": protein_count,
      "ppi_filename": ppi_filename,
      "ppi_web_url": ppi_web_url,
      "ppi_summary": ppi_summary or {},
      "cluster_function": {
        "chunks": [],
        "citations": [],
        "keys": []
      },
      "protein_function": {
        "chunks": [],
        "citations": [],
        # The entry index each chunk came from. The claim a chunk renders is
        # identified by that index, and carrying it here means the report
        # assembly does not have to assume the two iterations stayed in step.
        "indices": [],
        "keys": []
      }
    }
    if cluster_functions:
      for cluster_name, cluster_function in cluster_functions.items():
        response["cluster_function"]["keys"].append(cluster_name)
        if isinstance(cluster_function, dict):
          response["cluster_function"]["chunks"].append(cluster_function.get("explanation", ""))
          response["cluster_function"]["citations"].append(cluster_function.get("citations", []))
        else:
          response["cluster_function"]["chunks"].append(str(cluster_function))
          response["cluster_function"]["citations"].append([])
    if protein_functions and type(protein_functions) == dict:
      for entry_index, (protein_name, protein_function) in enumerate(protein_functions.items()):
        response["protein_function"]["indices"].append(entry_index)
        response["protein_function"]["keys"].append(protein_name)
        if isinstance(protein_function, dict):
          response["protein_function"]["chunks"].append(protein_function.get("explanation", ""))
          response["protein_function"]["citations"].append(protein_function.get("citations", []))
        else:
          response["protein_function"]["chunks"].append(str(protein_function))
          response["protein_function"]["citations"].append([])
    return response

  def generate_drug_target_evidence(self, disease_name, pathways, proteins, drug_nodes=None, edges=None, top_n=6):
    return build_drug_target_evidence(
      disease_name=disease_name,
      pathways=pathways,
      proteins=proteins,
      drug_nodes=drug_nodes,
      edges=edges,
      top_n=top_n,
    )
    
  def act(self, reasoning_type, configs):
    if reasoning_type == "PPI_Analysis":
      proteins_list = configs.get("proteins_list", [])
      disease_name = configs.get("disease_name", "")
      query_agent = configs.get("query_agent", None)
      img_dir = configs.get("img_dir", "results/imgs")
      if query_agent is None:
        return None
      protein_count, extracted_ppi_data, filename, web_url, ppi_summary = self.generate_ppi_info(proteins_list, query_agent, img_dir)
      if extracted_ppi_data is None:
        return protein_count, extracted_ppi_data, filename, web_url, ppi_summary
      return protein_count, extracted_ppi_data, filename, web_url, ppi_summary
    elif reasoning_type == "Protein_Function_Analysis":
      proteins_list = configs.get("proteins_list", [])
      disease_name = configs.get("disease_name", "")
      query_agent = configs.get("query_agent", None)
      if query_agent is None:
        return None
      protein_functions = self.generate_protein_function_analysis(
        proteins_list, disease_name, query_agent,
        revision_note=configs.get("revision_note", ""),
        function_records=configs.get("function_records"))
      return protein_functions
    elif reasoning_type == "Cluster_Function_Analysis":
      extracted_ppi_data = configs.get("extracted_ppi_data", None)
      ppi_summary = configs.get("ppi_summary", None)
      disease_name = configs.get("disease_name", "")
      query_agent = configs.get("query_agent", None)
      if query_agent is None:
        return None
      clusters, cluster_functions = self.generate_cluster_function_analysis(extracted_ppi_data, disease_name, query_agent, ppi_summary=ppi_summary, revision_note=configs.get("revision_note", ""))
      return clusters, cluster_functions
    elif reasoning_type == "Function_Enrichment_Analysis":
      protein_count = configs.get("protein_count", 0)
      ppi_filename = configs.get("ppi_filename", None)
      ppi_web_url = configs.get("ppi_web_url", None)
      ppi_summary = configs.get("ppi_summary", None)
      protein_functions = configs.get("protein_functions", None)
      cluster_functions = configs.get("cluster_functions", None)
      return self.summarize_function_enrichment(protein_count, ppi_filename, ppi_web_url, protein_functions, cluster_functions, ppi_summary=ppi_summary)
    elif reasoning_type == "Drug_Target_Evidence":
      disease_name = configs.get("disease_name", "")
      pathways = configs.get("pathways", [])
      proteins = configs.get("proteins", {})
      drug_nodes = configs.get("drug_nodes", [])
      edges = configs.get("edges", [])
      top_n = configs.get("top_n", 6)
      return self.generate_drug_target_evidence(
        disease_name, pathways, proteins,
        drug_nodes=drug_nodes, edges=edges, top_n=top_n)
    elif reasoning_type == "Pathway_Section_Overview":
      pathway_infos = configs.get("pathway_infos", None)
      disease_name = configs.get("disease_name", None)
      return self.generate_pathway_section_overview(
          pathway_infos, disease_name,
          revision_note=configs.get("revision_note", ""))
    elif reasoning_type == "Pathway_Overview_Tbl":
      pathway_infos = configs.get("pathway_infos", None)
      return self.generate_pathway_overview_tbl(pathway_infos)
    elif reasoning_type == "Supporting_Evidence_Tbl":
      evidence_infos = configs.get("evidence_infos", None)
      return self.generate_supporting_evidence_tbl(evidence_infos)
    elif reasoning_type == "Pathway_Analysis":
      disease_name = configs.get("disease_name", None)
      pathway_info = configs.get("pathway_info", None)
      publication_info = configs.get("publication_info", None)
      return self.generate_pathway_analysis(disease_name, pathway_info, publication_info, revision_note=configs.get("revision_note", ""))
    elif reasoning_type == "Gap_Resolution":
      return self.generate_gap_resolution(
        configs.get("disease_name", ""),
        configs.get("gap_description", ""),
        configs.get("gap_context", ""),
        configs.get("publications", []),
        revision_note=configs.get("revision_note", ""),
        records=configs.get("records"),
        length=configs.get("length", "four"),
        template=configs.get("template", "records"),
        account=configs.get("account", False),
        source_note=configs.get("source_note", ""),
        draft=configs.get("draft", ""),
        account_rules=configs.get("account_rules", "items"))
