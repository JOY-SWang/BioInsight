"""WorkspaceAgent: the mechanism layer of a disease workspace, read from R.

R narrates the literature while S is built, and D projects S* exactly. Neither one
groups the report's findings into mechanisms. This agent does. It reads the
narrative report R (``<stem>_v1.html``), or the pathway sections of D's interactive
report, and returns the mechanism layer of a BioInsight workspace: the annotated
report sentences (units), axes and mechanisms, typed evidence links with the
sentences behind them, therapeutic implications, research questions, the units it
excluded, and the conflicts it kept.

The model reads; code decides everything else. The parser keeps each sentence
verbatim with only the PubMed ids cited inside it. Stage A annotates every cited or
limitation sentence of one report section per call; stage B builds the map in one
call. The evidence gate of ``workspace/curate_v1.py`` checks each answer and
returns a rejected one with "# REQUIRED CORRECTIONS", the revision pattern of
``WrittingAgent._with_revision``. Evidence types, primary-study counts, references
and rescue flags are computed from the units when ``workspace/build_data.py``
applies the curation, never taken from the model.

That gate is not ``agents/gate.py``. ``agents/gate.py`` is the stateless gate of the
four stages that build S and R; the curation gate checks a reading of R against
R's own sentences, allows up to ``max_revisions`` revisions (default 1), and keeps
its verdicts inside the curation it returns (``gate.calls``).

Prompts and answers are cached in ``workdir`` by prompt digest, so a rerun asks the
model only for what changed, and an answer to an older prompt is set aside rather
than reused.

In a run (``run.py``), after S* and R:

  agent = WorkspaceAgent(model)
  curation = agent.act("Workspace_Curation", {
      "v1_path": ".../Alzheimer_disease_v1.html",
      "protein_records": protein_records,   # run.py's {symbol: {desc, hr_val, ...}}
      "pathway_rows": pathway_rows,         # the analysed rows of top_pathways (native, intersections)
      "disease_id": "alzheimer_disease",
      "disease_name": "Alzheimer's disease",
      "workdir": ".../cache/workspace_curation",
      "out": ".../Alzheimer_disease.curation.json",
  })

``workspace/build_data.py`` then applies ``<stem>.curation.json`` to the workspace it
builds from the same run folder, if the gate passed and the report's SHA-256 still
matches. The portable HTML reader is rendered by ``workspace/standalone.py``.
"""
from .Agent import *

import json
import os
import sys

# Import curation the same way as build_data.py so both see the same gate classes.
_WORKSPACE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace")
if _WORKSPACE_DIR not in sys.path:
  sys.path.insert(0, _WORKSPACE_DIR)
import curate_v1 as C  # noqa: E402

__init__ = """"""

GateFailed = C.GateFailed
Pending = C.Pending

TASK = "Workspace_Curation"
BACKEND = "biorelay-pipeline"


def _hazard_ratio(record):
  """The hazard ratio of a run.py protein record, or None when the CSV did not give one.

  run.py's ``hr_float`` falls back to 1.0 for an unreadable value, which would show
  a protein with no reported direction as neither raised nor lowered. The curation
  reads ``hr_val``, the text before the confidence interval, instead.
  """
  for key in ("hr", "HR", "hazard_ratio", "hr_val"):
    value = record.get(key)
    if value is None or value == "":
      continue
    try:
      return float(str(value).split("[")[0].strip())
    except ValueError:
      return None
  return None


def base_from_run(protein_records=None, pathway_rows=(), disease_id=None, disease_name=None,
                  proteins=None):
  """The part of a workspace the parser reads, built from a run's own inputs.

  ``protein_records`` is run.py's ``{symbol: {desc, hr_val, ...}}``; ``proteins``
  (symbols or dicts) may be given instead or as well. ``pathway_rows`` are the
  top_pathways rows whose sections R wrote (``native``, ``intersections``). The
  membership comes from the enrichment the run made, so a pathway section's proteins
  are never guessed from its text.
  """
  listed = []
  seen = set()
  for symbol, record in (protein_records or {}).items():
    record = record or {}
    listed.append({"id": str(symbol).strip(),
                   "name": record.get("desc") or record.get("name"),
                   "hr": _hazard_ratio(record)})
    seen.add(str(symbol).strip())
  for p in proteins or []:
    symbol = p if isinstance(p, str) else (p.get("id") or p.get("gene") or p.get("symbol"))
    if symbol and str(symbol).strip() not in seen:
      listed.append(p if isinstance(p, dict) else {"id": str(symbol).strip()})
      seen.add(str(symbol).strip())
  return C.minimal_base(listed, list(pathway_rows or []), disease_id, disease_name)


def curation_paths(result_dir, stem):
  """R and its curation in a run folder: ``<stem>_v1.html`` and ``<stem>.curation.json``."""
  return (os.path.join(result_dir, f"{stem}_v1.html"),
          os.path.join(result_dir, f"{stem}.curation.json"))


def curation_is_current(curation_path, source_path):
  """True when a curation that passed its gate was made from this very report."""
  try:
    with open(curation_path, encoding="utf-8") as handle:
      curation = json.load(handle)
  except (OSError, ValueError):
    return False
  if not os.path.exists(source_path):
    return False
  return ((curation.get("gate") or {}).get("status") == "passed"
          and (curation.get("source") or {}).get("sha256") == C._sha256(source_path))


def curate_run(agent, result_dir, stem, *, disease_id=None, disease_name=None, protein_records=None,
               proteins=None, pathway_rows=(), cache_dir=None, max_revisions=1, force=False, log=None):
  """Curate the R of one run folder and leave the outcome there; never raises for a gate or model failure.

  Writes ``<stem>.curation.json`` beside R when the gate passes, and
  ``cache/curation_status.json`` in every case. A curation that already passed on
  this R is kept unless ``force``. One made from an earlier R is moved to
  ``<stem>.curation.stale.json`` rather than left beside the new report:
  build_data.py would refuse it on the SHA-256, but a reader of the folder would
  not know that it describes another report. Returns the status dict.
  """
  log = log or print
  cache_dir = cache_dir or os.path.join(result_dir, "cache")
  v1_path, out = curation_paths(result_dir, stem)
  status = {"report": os.path.basename(v1_path), "curation": os.path.basename(out),
            "model": agent.model_name}
  if not os.path.exists(v1_path):
    status.update(status="no_report", message=f"{os.path.basename(v1_path)} not found")
    log(status["message"])
  elif not force and curation_is_current(out, v1_path):
    status.update(status="kept")
    log(f"{os.path.basename(out)} already passed its gate on this report; kept")
  else:
    if os.path.exists(out):
      stale = out[:-len(".curation.json")] + ".curation.stale.json"
      os.replace(out, stale)
      log(f"an earlier curation is set aside as {os.path.basename(stale)}")
    try:
      curation = agent.act(TASK, {
          "v1_path": v1_path, "protein_records": protein_records, "proteins": proteins,
          "pathway_rows": list(pathway_rows or ()), "disease_id": disease_id, "disease_name": disease_name,
          "workdir": os.path.join(cache_dir, "workspace_curation"), "max_revisions": max_revisions,
          "out": out, "log": log})
    except GateFailed as failure:
      status.update(status="gate_failed", message=str(failure))
      log("the curation still fails its gate, so this run has no mechanism layer; the prompts and "
          "answers are in cache/workspace_curation/")
    except Exception as failure:  # what the run already made is on disk; this must not undo it
      status.update(status="error", message=f"{type(failure).__name__}: {failure}")
      log(f"curation stopped: {status['message']}")
    else:
      layer = curation["map"]
      status.update(status="passed", calls=len(curation["gate"]["calls"]), counts={
          "units": len(curation["units"]), "axes": len(layer["axes"]), "mechanisms": len(layer["mechanisms"]),
          "links": len(layer["evidence"]), "implications": len(layer["implications"]), "gaps": len(layer["gaps"]),
          "conflicts": len(layer["conflicts"]), "excluded": len(layer["excluded"])})
      n = status["counts"]
      log(f"{n['units']} units -> {n['axes']} axes, {n['mechanisms']} mechanisms, {n['links']} links, "
          f"{n['gaps']} gaps, {n['conflicts']} conflicts kept -> {os.path.basename(out)}")
  os.makedirs(cache_dir, exist_ok=True)
  with open(os.path.join(cache_dir, "curation_status.json"), "w", encoding="utf-8") as handle:
    json.dump(status, handle, indent=2)
  return status


class WorkspaceAgent(Agent):
  def __init__(self, model, **kwargs):
    super().__init__("WorkspaceAgent", model, **kwargs)

  def get_agent_info(self):
    info = """
    - Objectives:
      - Turn the narrative report R into the mechanism layer of a BioInsight workspace.
      - Keep conflicting findings, study conditions and open questions; never merge them into one chain.
    - Tasks:
      - Workspace_Curation: units, axes, mechanisms, typed evidence links, implications, research gaps
        and conflicts, each answer checked by the curation gate
    """
    for line in info.split("\n"):
      print("|", line)
    return info

  def curation_call(self, prompt, system):
    """One model call of the curation. Named, so llm_usage.jsonl attributes it here."""
    return self.t2t_generate(prompt, system)

  def curate_workspace(self, source_path, base=None, workdir=None, max_revisions=1, out=None,
                       source_format="v1", supplements=(), log=None):
    """Run stage A (one call per report section) and stage B (one call) through the curation gate.

    ``source_format`` "v1" reads the narrative report; "v3" reads the pathway sections
    of the interactive report and needs ``base`` to be the workspace JSON that
    build_data.py made from the same run (names, cohort, references). ``supplements``
    is a list of (v3 path, label) whose literature sections extend a thin v1.

    Raises GateFailed when an answer still fails after ``max_revisions`` corrections.
    The prompts and answers stay in ``workdir`` either way.
    """
    log = log or (lambda message: print("|", message))
    if source_format == "v3":
      if not base or not base.get("references"):
        raise ValueError("a v3 source needs base: the workspace JSON build_data.py made from the same run")
      pack = C.parse_v3_source(source_path, base)
    elif source_format == "v1":
      pack = C.parse_source(source_path, base)
    else:
      raise ValueError("WorkspaceAgent: unknown source format %s" % source_format)
    for path, label in supplements or ():
      C.parse_supplement(pack, path, label, base)
    for warning in pack["warnings"]:
      log("warning: " + warning)
    workdir = workdir or os.path.join(os.path.dirname(os.path.abspath(source_path)), "cache", "workspace_curation")
    generate = C.cached_generate(self.curation_call, workdir)
    curation = C.curate(pack, generate, max_revisions=max_revisions, log=log,
                        model=self.model_name, backend=BACKEND)
    if out:
      C.write_json(out, curation)
    return curation

  def act(self, task, configs):
    if task != TASK:
      raise ValueError("WorkspaceAgent: unknown task %s" % task)
    base = configs.get("base")
    if base is None and configs.get("base_path"):
      with open(configs["base_path"], encoding="utf-8") as f:
        base = json.load(f)
    if base is None:
      base = base_from_run(configs.get("protein_records"), configs.get("pathway_rows") or configs.get("pathways") or (),
                           configs.get("disease_id"), configs.get("disease_name"), proteins=configs.get("proteins"))
    if configs.get("v3_path"):
      source_path, source_format = configs["v3_path"], "v3"
    else:
      source_path, source_format = configs["v1_path"], "v1"
    return self.curate_workspace(source_path, base, workdir=configs.get("workdir"),
                                 max_revisions=configs.get("max_revisions", 1), out=configs.get("out"),
                                 source_format=source_format, supplements=configs.get("supplements") or (),
                                 log=configs.get("log"))
