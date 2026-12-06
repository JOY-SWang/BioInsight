"""The drug layer, as the narrative writer is handed it.

S* holds a drug layer -- each clinical candidate acting on a disease-associated
protein, with the direction of that action, its clinical stage, and the diseases
it is approved for or studied in. Until this module, nothing routed that layer
to the writer: in every Synthesis input of the five-disease run, 1 of the 499
drugs arrhythmia's state holds appeared at all. So when the expressiveness
analysis found that R retains no three- or four-hop drug path, the finding had
two explanations and could not tell them apart -- a narrative cannot carry these
relations, or it was never given them.

This module removes the second explanation. For each pathway section it derives,
from S*, the drug edges on that pathway's member proteins, and hands them to the
writer beside the draft -- not inside it, because the coherence pass is told to
change no content, and a drug passage folded into the draft would be retained or
dropped by that instruction rather than by the writer's capacity.

One derivation, three readers: run.py hands it to the writer and the synthesis
journal records it; tools/replay_r.py injects the same thing into a recorded
journal, so a variant can be tried at replay cost; tools/beta_analysis.py reads
back exactly which paths the writer received and uses them as its denominator.

Three modes:

  off       nothing is handed over, and the journal records that it was not
  given     the relations are provided; the writer may use them
  required  the relations are provided and the writer is asked to state them

Only ``required`` answers the capacity question. ``given`` measures what a writer
does with material it is not asked to use, which is a different finding.

Pure standard library.
"""

from __future__ import annotations

MODE_OFF = "off"
MODE_GIVEN = "given"
MODE_REQUIRED = "required"
MODES = (MODE_OFF, MODE_GIVEN, MODE_REQUIRED)

# Display budgets for what one pathway section is handed. Declared in
# agents/budgets.py, which points here, so the number reported is the number
# applied.
DRUG_CONTEXT_BUDGET = 12
DRUG_CONTEXT_INDICATIONS = 3

APPROVED = 4


def term_curie_for_native(state, native):
    """The term entity S* holds under a source-native identifier, or None."""
    native = str(native or "")
    for curie, entity in state.entities.items():
        if str((entity.attributes or {}).get("native", "")) == native:
            return curie
    return None


def paths_for_term(state, term_curie, max_edges=DRUG_CONTEXT_BUDGET,
                   max_indications=DRUG_CONTEXT_INDICATIONS):
    """The drug edges on a term's member proteins, best-evidenced first.

    Returns ``(kept, cut)``: the edges within the budget, as plain dicts, and
    the ``DRUG|GENE`` keys the budget set aside -- so a section handed twelve of
    thirty edges says so, rather than looking like a pathway with twelve.

    Ranked by clinical stage, then drug and gene label, so the same state always
    hands the writer the same edges in the same order.
    """
    members = {g.curie for g in state.genes_for_term(term_curie)}
    rows = []
    for record in state.drug_targets.values():
        if record.object not in members:
            continue
        drug, gene = state.entity(record.subject), state.entity(record.object)
        if drug is None or gene is None:
            continue
        labels = []
        for c in record.indications:
            entity = state.entity(c)
            # Two identifiers can name one disease (a MONDO and an EFO record
            # for rheumatoid arthritis); the writer is handed the name once.
            if entity is not None and entity.label and entity.label not in labels:
                labels.append(entity.label)
        rows.append({
            "gene": gene.label,
            "drug": drug.label,
            "action_type": record.action_type or "",
            "max_phase": int(record.max_phase or 0),
            "stage": record.stage_label or "",
            "mechanism": record.mechanism or "",
            "indications": labels[:max_indications],
            "indications_total": int(record.indications_total or len(labels)),
        })
    rows.sort(key=lambda r: (-r["max_phase"], r["drug"], r["gene"]))
    kept = rows[:max_edges]
    cut = [f"{r['drug']}|{r['gene']}" for r in rows[max_edges:]]
    return kept, cut


def render(paths):
    """One line per edge, carrying the same hedge D's edges carry.

    An approved drug is listed as approved for its indications; anything short
    of approval as studied in them. The writer receives the qualification with
    the relation, so if R later calls a phase-2 candidate a treatment, the
    overstatement is R's and not the input's.
    """
    lines = []
    for p in paths:
        action = (p["action_type"] or "unspecified action").lower()
        stage = p["stage"] or "stage not reported"
        verb = "approved for" if p["max_phase"] >= APPROVED else "studied in"
        if p["indications"]:
            more = (f" (and {p['indications_total'] - len(p['indications'])} more)"
                    if p["indications_total"] > len(p["indications"]) else "")
            tail = f"; {verb}: {', '.join(p['indications'])}{more}"
        else:
            tail = "; no indication recorded"
        lines.append(f"- {p['drug']} — {action} of {p['gene']}; "
                     f"clinical stage {stage} (phase {p['max_phase']}){tail}.")
    return "\n".join(lines)


def configs_for(state, native, mode):
    """The fields a pathway section's Synthesis call receives, for one mode.

    Always records the mode, including ``off``: a journal entry that says
    nothing about the drug layer is indistinguishable from one written before
    the layer existed, and that ambiguity is what made the original analysis
    unreadable.
    """
    if mode not in MODES:
        raise ValueError(f"drug context mode must be one of {MODES}, got {mode!r}")
    if mode == MODE_OFF:
        return {"drug_context_mode": MODE_OFF}
    term = term_curie_for_native(state, native)
    kept, cut = paths_for_term(state, term) if term else ([], [])
    return {
        "drug_context_mode": mode,
        "drug_context": render(kept),
        # Exactly what the writer was handed, as labels -- the denominator the
        # expressiveness analysis measures R's retention against.
        "drug_context_paths": [[p["gene"], p["drug"], list(p["indications"])]
                               for p in kept],
        "drug_context_cut": cut,
    }


def inject(entries, state, mode, append_role="append"):
    """A journal's entries with every pathway section re-handed the drug layer.

    Only the per-pathway sections change; the seed and the introduction are
    returned as they were. The input list is not modified.
    """
    out = []
    for entry in entries:
        if entry.get("kind", "call") == "call" and entry.get("role") == append_role:
            entry = dict(entry)
            configs = {k: v for k, v in dict(entry.get("configs") or {}).items()
                       if not k.startswith("drug_context")}
            configs.update(configs_for(state, entry.get("subject"), mode))
            entry["configs"] = configs
        out.append(entry)
    return out
