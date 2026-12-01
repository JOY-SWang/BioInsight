#!/bin/sh
# Run every stage with the same Python interpreter and paths from this checkout.
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec "${PYTHON:-python}" - "$repo" "$@" <<'PY'
import argparse
import fcntl
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

repo = Path(sys.argv.pop(1))
src = repo / "src"
sys.path.insert(0, str(src))
from agents import checkpoint, disease_names
from workspace.build_data import DISEASES
from workspace.standalone import render_workspace

parser = argparse.ArgumentParser(prog="gainState.sh",
    description="Build the reports and interactive mechanism workspace for one disease.")
parser.add_argument("--disease", default="alzheimer", help="disease ID or unique CSV name prefix (default: alzheimer)")
parser.add_argument("--output", type=Path, default=Path("results"), help="parent output directory (default: ./results)")
parser.add_argument("--model", default="gpt-5.4", help="model for inference and mechanism curation")
parser.add_argument("--resume", action="store_true", help="continue a previous run in the same output directory")
args = parser.parse_args()

name = args.disease.lower().strip()
matches = [d for d in DISEASES if name and
           (name == d["id"] or d["csv"].lower().startswith(name) or disease_names.folder(d["csv"]).startswith(name))]
if len(matches) != 1:
    parser.error("choose one disease: " + ", ".join(d["id"] for d in DISEASES))
cfg = matches[0]
csv = repo / "test_data" / cfg["csv"]
if not csv.is_file():
    parser.error(f"Missing test_data/{csv.name}. Only the Alzheimer example is bundled. "
                 "Supply the disease CSV and its matching cohort row to run this disease.")
if not shutil.which("node"):
    parser.exit(1, "Install Node.js for the workspace build, then run gainState.sh again.\n")

root = args.output.resolve()
if (root / checkpoint.GENERATION_RECORD).exists():
    parser.error(f"{root} is a frozen generation. Choose a new --output directory.")
folder = root / disease_names.folder(csv)
folder.mkdir(parents=True, exist_ok=True)
# The OS releases the lock even when an inference process is killed.
lock = (folder / ".gainState.lock").open("a")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    parser.exit(1, f"Another run is using {folder}.\n")
if not args.resume and any(p.name != ".gainState.lock" for p in folder.iterdir()):
    parser.error(f"{folder} already contains a run. Use --resume or choose another --output.")

def stage(script, *options):
    try:
        subprocess.run([sys.executable, src / script, *options], cwd=folder, check=True,
                       pass_fds=(lock.fileno(),))
    except subprocess.CalledProcessError as error:
        sys.exit(f"{script} failed (exit {error.returncode}). Results are in {folder}.")

cache = folder / "cache"
v1 = folder / f"{csv.stem}_v1.html"
v2 = folder / f"{csv.stem}_v2.html"
v3 = folder / f"{csv.stem}_v3_auto.html"
workspace_page = folder / "workspace.html"
# On resume the underlying reports can be replaced before a new map is ready.
workspace_page.unlink(missing_ok=True)
stage("run.py", "--disease", csv.stem, "--result-dir", root, "--curation", "off",
      "--model", args.model, *(["--resume"] if args.resume else []))
entry = checkpoint.load(cache)
if not entry or not entry.get("complete") or not v1.is_file():
    sys.exit(f"Inference did not finish. Inspect {cache} and rerun with --resume.")
state_path = cache / "state.json"
if not json.loads(state_path.read_text(encoding="utf-8"))["attributes"].get("report_r2"):
    sys.exit("This state has no finalized R2. Use a new output directory for a fresh run.")
stage("generate_v3.py", "--csv", csv, "--v1", v1, "--out", v3, "--state", state_path)
stage("tools/curate_workspace.py", "--report", v1, "--test-data", csv.parent, "--model", args.model)

# Publish the portable reader only after D and the gated curation of this R1 have merged.
with tempfile.TemporaryDirectory(dir=cache) as tmp:
    build = folder / "workspace"
    stage("workspace/build_data.py", "--results", root, "--only", cfg["id"],
          "--out", build, "--tmp", Path(tmp) / "extract")
    stage("workspace/validate.py", "--data", build)
    data = json.loads((build / "diseases" / (cfg["id"] + ".json")).read_text(encoding="utf-8"))
    html = render_workspace(data, v1.name, v2.name, v3.name)
    page = Path(tmp) / "workspace.html"
    page.write_text(html, encoding="utf-8")
    page.replace(workspace_page)
print(f"\nReport:    {v2}\nWorkspace: {workspace_page}")
PY
