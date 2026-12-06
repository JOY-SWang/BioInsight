"""What the narrative projector was given, recorded so it can be given again.

R is a projection of the finalized evidence state, and the projector-capability
arm asks what changes when only the projector changes. Answering that needs the
Synthesis stage re-run against a *frozen* input -- not a second pipeline run,
which would vary retrieval, ranking and reasoning at the same time and leave the
comparison unable to attribute anything.

The gate log records verdicts, not inputs, so it cannot support a replay. This
journal records the inputs: every Synthesis call's payload, in order, plus the
text carried into the draft verbatim from upstream stages. A replay reads it,
substitutes the model, and reassembles R by the same rule the pipeline used.

Two things it deliberately does not do:

* **It does not record outputs.** A replay that could read the original answer
  would be free to drift toward it. The journal holds the question only.
* **It does not journal Reasoning or Search.** Those produce the state; they are
  upstream of the projector. Journaling them would invite a "replay" that
  silently varies what is being projected, which is the confound the arm exists
  to avoid.

The assembly roles are explicit rather than positional, because the replay has
to reproduce the draft exactly and a rule inferred from ordering breaks the
first time the pipeline grows a stage:

``seed``    the revision whose output *replaces* the draft assembled so far
``append``  a per-pathway revision whose output is appended
``carried`` text taken verbatim from upstream, not re-projected
``final``   the introduction, which sees the finished draft
"""

from __future__ import annotations

import json
from pathlib import Path

SEED = "seed"
APPEND = "append"
CARRIED = "carried"
FINAL = "final"

ROLES = (SEED, APPEND, CARRIED, FINAL)


class SynthesisJournal:
    """Append-only record of what the Synthesis stage was asked to produce."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self._entries = []

    # -- writing ---------------------------------------------------------
    def record_call(self, task, role, configs, subject="", artifact_id=""):
        """Record one agent call: the task, its payload, and its assembly role."""
        if role not in ROLES:
            raise ValueError(f"unknown assembly role {role!r}; expected one of "
                             f"{ROLES}")
        self._append({
            "kind": "call",
            "task": task,
            "role": role,
            "subject": subject,
            "artifact_id": artifact_id,
            "configs": configs,
        })

    def record_carried(self, name, text):
        """Record text that enters the draft without passing through a model.

        Follow-up sections come from Reasoning. They belong to the state, not to
        the projector, so a replay must carry them across unchanged -- and must
        be able to see that it did.
        """
        self._append({
            "kind": "carried",
            "task": name,
            "role": CARRIED,
            "text": text or "",
        })

    def _append(self, entry):
        self._entries.append(entry)
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, default=str) + "\n")
        except OSError as exc:
            # A journal that cannot be written must not stop a run that is
            # otherwise producing a report.
            print(f"Warning: could not append to synthesis journal "
                  f"{self.path}: {exc}")

    def restore(self):
        """Read back the entries already in this journal's file.

        The gate log does the same on a resume and for the same reason: the two
        append-only records of what a run produced have to describe the whole
        run, not the part of it that happened after the resume. Nothing reads
        ``entries`` during a run today, which is precisely why this is here --
        the day something does, it must not quietly report over half a run.

        Skip a truncated final line left by an interrupted run.
        """
        if self.path is None or not self.path.exists():
            return 0
        restored = 0
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                self._entries.append(json.loads(line))
            except ValueError:
                continue
            restored += 1
        return restored

    # -- reading ---------------------------------------------------------
    @property
    def entries(self):
        return list(self._entries)
