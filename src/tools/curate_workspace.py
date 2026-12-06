#!/usr/bin/env python3
"""Curate the R of runs that already exist: the mechanism layer, read by WorkspaceAgent (costs LLM).

run.py does this as its last step unless ``--curation off``. This tool does it for a
run folder made before that step existed, made with it off, or whose curation
failed:

    python tools/curate_workspace.py --results-dir results_<name> --model gpt-5.4
    python tools/curate_workspace.py --results-dir results_<name> --disease alzheimer depression
    python tools/curate_workspace.py --results-dir results_<name> --parse-only   # no model call

Per run folder it reads ``<stem>_v1.html`` (R), the input CSV ``test_data/<stem>.csv``
(symbols, names and hazard ratios) and ``cache/top_pathways.csv`` (the membership of
the pathway sections R wrote), and writes ``<stem>.curation.json`` beside R and
``cache/curation_status.json``. The model calls append to the run's own
``cache/llm_usage.jsonl`` as ``WorkspaceAgent.curation_call``, so
``tools/llm_cost.py`` reports them apart from the S*/R calls. Prompts and answers
are cached in ``cache/workspace_curation/``: a rerun asks only for what changed, and
a curation that already passed on the same R is kept unless ``--force``.

Another model provider, a copy-and-paste pass, the interactive report as the source
(``--v3``) or a supplementary report: ``workspace/curate_v1.py`` directly.
"""

from __future__ import annotations

import argparse
import ast
import csv
import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from agents import disease_names  # noqa: E402
from agents import WorkspaceAgent as workspace  # noqa: E402

DEFAULT_TEST_DATA = SRC.parent / "test_data"

# top_pathways.csv carries each term's retrieved publications in one cell; R1's
# Alzheimer run has cells past the csv module's 131,072-character default, which
# stopped this tool on the first row of a real run (build_data.py sets the same).
csv.field_size_limit(10 ** 9)


def _norm(text):
    return os.path.splitext(text)[0].lower().replace("_", "").replace(" ", "").replace("'", "")


def run_folders(results_dir, wanted=()):
    """(folder, stem) for every run folder holding a v1 report, filtered loosely by ``wanted``."""
    found = []
    for folder in sorted(Path(results_dir).iterdir()):
        if not folder.is_dir():
            continue
        reports = sorted(folder.glob("*_v1.html"))
        if not reports:
            continue
        stem = reports[0].name[:-len("_v1.html")]
        keys = (_norm(folder.name), _norm(stem))
        if wanted and not any(w in k or k in w for w in map(_norm, wanted) for k in keys):
            continue
        found.append((folder, stem))
    return found


def read_protein_records(csv_path):
    """run.py's protein records from an input CSV: {symbol: {desc, hr_val}}."""
    records = {}
    with open(csv_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            symbol = str(row.get("Protein") or "").strip()
            if symbol:
                hr_raw = str(row.get("HR[95%CI]") or "").strip()
                records[symbol] = {"desc": str(row.get("Protein_definition") or "").strip(),
                                   "hr_val": hr_raw.split("[")[0].strip()}
    return records


def _members(cell):
    if isinstance(cell, (list, tuple)):
        return [str(x) for x in cell]
    text = str(cell or "").strip()
    try:
        value = ast.literal_eval(text)
        if isinstance(value, (list, tuple, set)):
            return [str(x) for x in value]
    except (ValueError, SyntaxError):
        pass
    return [x for x in (t.strip(" '\"") for t in text.strip("[]").split(",")) if x]


def read_pathway_rows(top_pathways_csv, limit):
    """The rows whose sections R wrote: the first ``limit`` of cache/top_pathways.csv."""
    rows = []
    with open(top_pathways_csv, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if len(rows) >= limit:
                break
            rows.append({"native": row.get("native"), "intersections": _members(row.get("intersections"))})
    return rows


def _disease_name(stem):
    try:
        return disease_names.name(stem + ".csv")
    except KeyError:
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--results-dir", help="a results directory written by run.py")
    source.add_argument("--report", type=Path, help="curate exactly this *_v1.html from a run")
    parser.add_argument("--disease", nargs="*", default=(), help="only these run folders (loose match on folder or report name)")
    parser.add_argument("--test-data", default=str(DEFAULT_TEST_DATA), help="folder with the input CSVs (default: %(default)s)")
    parser.add_argument("--model", default="gpt-5.4", help="the model WorkspaceAgent uses (default: %(default)s)")
    parser.add_argument("--max-revisions", type=int, choices=(0, 1), default=1, help="corrections per curation call (default: %(default)s)")
    parser.add_argument("--pathway-sections", type=int, default=12,
                        help="how many top_pathways rows R wrote sections for; run.py's PATHWAY_SECTIONS (default: %(default)s)")
    parser.add_argument("--force", action="store_true", help="curate again even where a passing curation of the same R exists")
    parser.add_argument("--parse-only", action="store_true", help="parse each R and report what would be annotated; no model call")
    args = parser.parse_args(argv)

    if args.report is not None:
        if not args.report.is_file() or not args.report.name.endswith("_v1.html"):
            parser.error("--report must name an existing *_v1.html")
        folders = [(args.report.parent, args.report.name.removesuffix("_v1.html"))]
    else:
        folders = run_folders(args.results_dir, args.disease)
    if not folders:
        print(f"no run folder with a *_v1.html under {args.results_dir}"
              + (f" matching {list(args.disease)}" if args.disease else ""))
        return 1

    agent = None
    failed = 0
    for folder, stem in folders:
        print(f"-| {folder.name} ({stem}_v1.html)")
        csv_path = Path(args.test_data) / f"{stem}.csv"
        records = read_protein_records(csv_path) if csv_path.exists() else {}
        if not records:
            print(f"   --| {csv_path.name} not found in {args.test_data}: proteins come from the pathway rows only, "
                  f"without names or hazard ratios")
        top = folder / "cache" / "top_pathways.csv"
        rows = read_pathway_rows(top, args.pathway_sections) if top.exists() else []
        if not rows:
            print("   --| cache/top_pathways.csv not found: pathway members are read from the report text")
        proteins = list(dict.fromkeys(list(records) + [g for r in rows for g in r["intersections"]]))
        if args.parse_only:
            base = workspace.base_from_run(records, rows, folder.name, _disease_name(stem), proteins=proteins)
            pack = workspace.C.parse_source(str(folder / f"{stem}_v1.html"), base)
            cued = sum(1 for s in pack["sections"] for x in s["sentences"] if x["cue"])
            calls = sum(1 for s in pack["sections"] if any(x["cue"] for x in s["sentences"]))
            print(f"   --| {len(pack['sections'])} sections, {cued} sentences to annotate in {calls} stage-A call(s) "
                  f"+ 1 stage-B call, {len(pack['refs'])} references, {len(pack['warnings'])} warning(s)")
            for warning in pack["warnings"]:
                print(f"       warning: {warning}")
            continue
        if agent is None:
            agent = workspace.WorkspaceAgent(model=args.model)
        os.environ["BIOINSIGHT_USAGE_LOG"] = str(folder / "cache" / "llm_usage.jsonl")
        status = workspace.curate_run(
            agent, str(folder), stem, disease_id=folder.name, disease_name=_disease_name(stem),
            protein_records=records, proteins=proteins, pathway_rows=rows,
            cache_dir=str(folder / "cache"), max_revisions=args.max_revisions, force=args.force,
            log=lambda message: print(f"   --| {message}"))
        failed += status["status"] not in ("passed", "kept")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
