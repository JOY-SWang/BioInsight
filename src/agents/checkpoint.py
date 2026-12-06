"""Where a run got to, recorded so that a resumed run is still one run.

S* is written once, at the very end. Everything before that lives in memory, so
a run killed in its third hour loses the whole evidence state while the
literature it retrieved survives in the corpus cache: the cheap half of a run is
durable and the expensive half is not. This module makes the expensive half
durable too.

Writing the state down is the easy part. The hard part is that a resumed run has
to be *one* run -- S*, the gate log, the synthesis journal and the draft all
describing the same evidence. Three ways that breaks, and what is done about
each:

* **A chimera.** Resuming onto a state built by different code, different inputs
  or a different pathway ranking mixes two generations, and nothing about the
  result looks wrong: the report still renders and the numbers still print. So a
  checkpoint carries the identity of what produced it, and a resume that does not
  match is refused rather than repaired.

* **Orphan log entries.** A section that was gated and journalled just before the
  run died is in the append-only logs but not in the checkpointed state. Redoing
  it would journal its section twice -- so a replay would assemble the section
  twice -- and count its verdict twice. So the checkpoint records how many lines
  each log held when it was taken, and a resume rewinds them to exactly that.

* **A half-written checkpoint.** Written to a temporary file and renamed, so a
  kill leaves either the previous checkpoint whole or the new one whole.

One log is deliberately not rewound. ``llm_usage.jsonl`` records what was spent,
and a resume does not un-spend it. The discarded calls stay in the file and a
marker line says where the discarded stretch began, so the cost stays true while
the artifact record stays consistent.

A superseded generation is moved aside rather than deleted, for the same reason
the corpus never caches a failure: this pipeline's subject is evidence loss, and
quietly overwriting the record of an earlier run is exactly that.

Pure standard library.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

SCHEMA_VERSION = 1

CHECKPOINT = "checkpoint.json"
GATE_LOG = "gate_log.jsonl"
JOURNAL = "synthesis_journal.jsonl"
USAGE_LOG = "llm_usage.jsonl"

# Logs that describe the artifact. They must agree with S* line for line, so a
# resume rewinds them to the checkpoint.
REWOUND_LOGS = (GATE_LOG, JOURNAL)
# Logs that describe what was spent. Rewinding one would claim money back that
# was really paid, so they are only ever appended to.
KEPT_LOGS = (USAGE_LOG,)

# What is moved aside when a run starts over in a directory that already holds a
# generation. The regenerated inputs (the CSVs) and the rendered HTML are left:
# they are overwritten wholesale, which is visible, rather than appended to,
# which is not.
SUPERSEDED = ("checkpoint.json", "state.json", "gate_stats.json",
              GATE_LOG, JOURNAL, USAGE_LOG, "report_r2_inputs.json")
SUPERSEDED_GLOBS = ("report_draft_*.md",)

# Stage markers. Pathway sections are marked individually because they are the
# unit of work the loop can skip; everything else is coarse.
OVERVIEW = "overview"
UNASSIGNED = "unassigned"
FOLLOWUP = "followup"
INTRODUCTION = "introduction"


GENERATION_RECORD = "GENERATION.json"


class Designated(Exception):
    """A run aimed at a results directory that is a designated generation."""


def refuse_designated(results_dir):
    """Refuse to write into a generation the paper's numbers come from.

    A designated generation is frozen: its evaluation outputs were computed from
    exactly these files. A run landing in it does not fail visibly. A disease
    whose folder name it shares is started over, its S* and logs moved aside,
    and the others appear as new folders beside the old ones, so the directory
    then holds two generations and every tool globbing it reads both.
    """
    record = Path(results_dir) / GENERATION_RECORD
    if record.exists():
        raise Designated(
            f"{results_dir} is a designated generation ({GENERATION_RECORD} "
            f"is present) and is not written into; pass a new --result-dir")


def pathway_marker(native):
    """The marker for one pathway section, by the term's source-native id."""
    return f"pathway:{native}"


class Inconsistent(Exception):
    """A resume that would not reproduce one run. Never repaired silently."""


# ── identity ─────────────────────────────────────────────────────────────────

_PIPELINE_FINGERPRINT = None


def _source_files():
    root = Path(__file__).resolve().parents[1]
    files = [root / "run.py"]
    for sub in ("agents", "agents/utils", "agents/prompts"):
        directory = root / sub
        if directory.is_dir():
            files.extend(directory.glob("*.py"))
    return sorted(set(files))


def pipeline_fingerprint():
    """A digest of the code that produces S.

    Deliberately sensitive to every source change: a comment
    edited between two halves of a run invalidates the checkpoint even though
    nothing about the evidence changed. That direction is the cheap one. A false
    mismatch costs the hours a run had already spent; a false match puts two
    code generations in one S* and no later check can tell.
    """
    global _PIPELINE_FINGERPRINT
    if _PIPELINE_FINGERPRINT is None:
        root = Path(__file__).resolve().parents[1]
        digest = hashlib.sha256()
        for path in _source_files():
            try:
                relative = path.relative_to(root).as_posix()
            except ValueError:
                relative = path.name
            digest.update(relative.encode("utf-8") + b"\x00")
            try:
                digest.update(path.read_bytes())
            except OSError:
                digest.update(b"<unreadable>")
            digest.update(b"\x00")
        _PIPELINE_FINGERPRINT = digest.hexdigest()[:32]
    return _PIPELINE_FINGERPRINT


def _digest(payload):
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def inputs_fingerprint(disease, proteins, arm, drug_context_mode,
                       max_iterations, max_requests_per_iteration,
                       level=None, n_control=None, n_case=None,
                       model="gpt-5.4", evidence_requests=None):
    """A digest of what this run was asked to do.

    The gate arm, the drug-context mode and the model are in here because a run
    of one setting must never continue into another: the whole point of an
    ablation is that the arms differ, and a state half built under VLC and half
    under V, or half under gpt-5.4 and half under gpt-5.5, would be attributed
    to neither.
    """
    payload = {
        "disease": str(disease),
        "proteins": sorted(str(p).strip() for p in (proteins or [])),
        "arm": str(arm),
        "drug_context_mode": str(drug_context_mode),
        "max_iterations": max_iterations,
        "max_requests_per_iteration": max_requests_per_iteration,
        "level": level,
        "n_control": n_control,
        "n_case": n_case,
        "model": str(model),
    }
    # Only when set, so a fingerprint from before the budget existed still matches.
    if evidence_requests is not None:
        payload["evidence_requests"] = evidence_requests
    return _digest(payload)


def _packet_ids(publications):
    ids = []
    for item in publications or []:
        if isinstance(item, dict):
            ids.append(str(item.get("PMID", "") or item.get("pmid", "")))
        else:
            ids.append(str(item))
    return sorted(i for i in ids if i)


def plan_fingerprint(top_pathways):
    """A digest of the ranking, and of the packet each ranked term carries.

    Planning makes no model call, so a rerun over a warm corpus reproduces it --
    but g:Profiler is live and the corpus can be topped up between runs. Either
    would reorder the sections, or hand the same section different literature,
    and the resumed run would then be reasoning over one plan on top of a state
    built from another. Recording the packets rather than only the order is what
    makes a corpus top-up visible here.
    """
    if top_pathways is None:
        return _digest([])
    try:
        rows = top_pathways.to_dict(orient="records")
    except AttributeError:
        rows = list(top_pathways)
    return _digest([[str(row.get("native", "")),
                     _packet_ids(row.get("validated_publications"))]
                    for row in rows])


def usable(entry, identity):
    """Whether ``entry`` may be resumed onto, given the identity of this run.

    Only the keys present in ``identity`` are compared, so the caller can check
    what it knows before planning and the rest after. Returns ``(ok, reason)``;
    the reason is meant to be printed.
    """
    if not entry:
        return False, "no checkpoint"
    if entry.get("schema") != SCHEMA_VERSION:
        return False, (f"checkpoint schema {entry.get('schema')!r} was written "
                       f"by another version of this module")
    recorded = entry.get("identity") or {}
    labels = {
        "inputs": "the run's inputs (disease, proteins, gate arm, budgets)",
        "pipeline": "the pipeline source",
        "plan": "the pathway ranking or the literature its packets carry",
    }
    for key, value in identity.items():
        if key not in recorded:
            return False, f"checkpoint records no {key} fingerprint"
        if recorded[key] != value:
            return False, f"{labels.get(key, key)} changed since the checkpoint"
    return True, ""


# ── the append-only logs ─────────────────────────────────────────────────────

def _line_count(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return sum(1 for _ in handle)
    except OSError:
        return 0


def log_positions(cache_dir):
    """How many lines each append-only log holds right now."""
    cache_dir = Path(cache_dir)
    return {name: _line_count(cache_dir / name)
            for name in REWOUND_LOGS + KEPT_LOGS}


def rewind_logs(cache_dir, positions):
    """Cut the artifact logs back to the checkpoint, and report what was cut.

    A log shorter than the checkpoint recorded cannot be rewound to it: the
    entries S* was checkpointed alongside are gone, and appending to what is
    left would produce a log that skips them without saying so. That is refused.
    """
    cache_dir = Path(cache_dir)
    dropped = {}
    for name in REWOUND_LOGS:
        path = cache_dir / name
        want = int((positions or {}).get(name, 0))
        have = _line_count(path)
        if have < want:
            raise Inconsistent(
                f"{name} holds {have} lines but the checkpoint was taken at "
                f"{want}; the entries S* was saved with are missing, so this "
                f"checkpoint cannot be resumed onto")
        if have > want:
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
            _atomic_write(path, "".join(lines[:want]))
            dropped[name] = have - want
    return dropped


def mark_resume(cache_dir, stage, positions):
    """Record in the usage log that what follows a point was thrown away.

    The calls before the marker were paid for and are left in place. Without the
    marker a cost report would present the discarded stretch as part of the run
    that produced the report, which is the one thing about a resume that is not
    recoverable from the artifact.
    """
    cache_dir = Path(cache_dir)
    path = cache_dir / USAGE_LOG
    want = int((positions or {}).get(USAGE_LOG, 0))
    have = _line_count(path)
    if have <= want:
        return 0
    entry = {"event": "resume", "stage": str(stage),
             "discarded_calls": have - want,
             "discarded_from_line": want + 1}
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
    except OSError as exc:
        print(f"Warning: could not mark the resume in {path}: {exc}")
    return have - want


def rotate(cache_dir):
    """Move a previous generation aside; return where it went, or None.

    Called when a run starts over in a directory that already holds one. The
    append-only logs are the reason this exists: left in place they would be
    appended to, and one file would then hold two runs' verdicts with nothing
    marking the seam.
    """
    cache_dir = Path(cache_dir)
    if not cache_dir.is_dir():
        return None
    present = [p for p in (cache_dir / name for name in SUPERSEDED)
               if p.exists()]
    for pattern in SUPERSEDED_GLOBS:
        present.extend(sorted(cache_dir.glob(pattern)))
    if not present:
        return None
    index = 1
    while (cache_dir / f"superseded-{index:03d}").exists():
        index += 1
    destination = cache_dir / f"superseded-{index:03d}"
    destination.mkdir(parents=True)
    for path in present:
        os.replace(path, destination / path.name)
    return destination


# ── the checkpoint itself ────────────────────────────────────────────────────

def _atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w", dir=path.parent, prefix=path.stem, suffix=".tmp",
        delete=False, encoding="utf-8")
    try:
        with handle:
            handle.write(text)
        os.replace(handle.name, path)
    except OSError:
        try:
            os.unlink(handle.name)
        except OSError:
            pass
        raise


def save(cache_dir, state, draft, done, identity, extras=None, complete=False):
    """Write the checkpoint: the state, the draft, and where both came from.

    The log positions are read here rather than passed in, so what is recorded
    is what the logs actually hold at the moment the state is saved.
    """
    payload = {
        "schema": SCHEMA_VERSION,
        "complete": bool(complete),
        "done": list(done or []),
        "identity": dict(identity or {}),
        "logs": log_positions(cache_dir),
        "version": getattr(state, "version", 0),
        "draft": draft or "",
        "extras": dict(extras or {}),
        "state": state.to_dict(),
    }
    path = Path(cache_dir) / CHECKPOINT
    try:
        _atomic_write(path, json.dumps(payload, default=str))
    except OSError as exc:
        # A checkpoint that cannot be written must not stop a run that is
        # otherwise producing a report.
        print(f"Warning: could not write checkpoint {path}: {exc}")
        return None
    return path


def load(cache_dir):
    """The checkpoint in this directory, or None if there is not a whole one."""
    path = Path(cache_dir) / CHECKPOINT
    try:
        with open(path, encoding="utf-8") as handle:
            entry = json.load(handle)
    except (OSError, ValueError):
        return None
    return entry if isinstance(entry, dict) and "state" in entry else None
