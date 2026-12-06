"""Per-projection retention obligations.

Eq. 5 applies one conjunction V AND L AND C at every stage, which leaves the
legitimate lossiness of the two projections undefined. R and D are lossy in
different directions: a narrative projection is supposed to consolidate several
findings into a readable passage, and a topological one is supposed to discard
narrative order. Under one undifferentiated conjunction, "R collapsed a
dimension" is neither a violation nor compliance -- it is undefined, and
undefined behaviour cannot be falsified.

An obligation states, per projection, three things:

  ``may_omit``      a dimension the projection is free not to render. An absence
                    there is recorded, not failed.
  ``must_carry``    a dimension every item of which must appear, unless a
                    declared display budget accounts for the absence.
  ``must_preserve`` per dimension, the fields that must be identical to the
                    state's for every item the projection DOES render.

That turns "channels survive into D but collapse in R" from an observation into
the satisfaction or the violation of a stated invariant. It is also what gives
the boundary-placement claim its content: if every boundary enforced the same
thing, "where the boundary sits matters" would assert nothing.

``unprojected`` is the honest exception. A dimension listed there is not derived
from S* at all -- the projection retrieves it independently -- so an item it
renders that S* does not hold is a declared divergence rather than an
introduction. Recording it is what keeps the claim that R and D are two
projections of one state from being asserted more broadly than it is true.

Pure stdlib, so the gate can import it.
"""

from dataclasses import dataclass, field

__all__ = [
    "Retention", "OBLIGATIONS", "DIMENSIONS", "obligation_for",
    "retention_report",
]

# The dimensions of S* a projection can carry or drop.
CLAIMS = "claims"
PUBLICATIONS = "publications"
TERMS = "terms"
INTERACTIONS = "interactions"
DRUG_TARGETS = "drug_targets"
MEMBERSHIPS = "memberships"
NARRATIVE_ORDER = "narrative_order"
DIMENSIONS = (CLAIMS, PUBLICATIONS, TERMS, INTERACTIONS, DRUG_TARGETS,
              MEMBERSHIPS, NARRATIVE_ORDER)


@dataclass(frozen=True)
class Retention:
    """What one projection may drop, and what it must carry unaltered."""

    stage: str
    task: str                       # "*" matches any task of the stage
    may_omit: frozenset = frozenset()
    must_carry: frozenset = frozenset()
    must_preserve: dict = field(default_factory=dict)
    unprojected: frozenset = frozenset()
    note: str = ""

    def omissible(self, dimension):
        """Whether an item of this dimension may be absent without failing.

        A dimension the projection does not derive from S* is omissible by
        construction: coverage of records the projection never reads is not
        something it can be held to. Fidelity still applies to whatever it does
        render and happens to coincide with a record the state holds.
        """
        return dimension in self.may_omit or dimension in self.unprojected

    def required(self, dimension):
        return dimension in self.must_carry and dimension not in self.unprojected

    def preserved_fields(self, dimension):
        return tuple(self.must_preserve.get(dimension, ()))


OBLIGATIONS = (
    # --- R, the narrative projection ---------------------------------------
    Retention(
        stage="Synthesis", task="RevisionCoherence",
        may_omit=frozenset({CLAIMS, INTERACTIONS, DRUG_TARGETS, MEMBERSHIPS,
                            NARRATIVE_ORDER}),
        must_carry=frozenset({PUBLICATIONS, TERMS}),
        must_preserve={CLAIMS: ("certainty", "qualifiers")},
        note="A coherence pass rewrites a draft in place. It may consolidate "
             "several findings into one passage -- that is what it is for -- but "
             "it may not drop evidence the draft already carried, and whatever "
             "it does render must state the same certainty and qualifiers the "
             "state records.",
    ),
    Retention(
        stage="Synthesis", task="Finalize_Report",
        may_omit=frozenset({CLAIMS, INTERACTIONS, DRUG_TARGETS, MEMBERSHIPS,
                            NARRATIVE_ORDER}),
        must_carry=frozenset({PUBLICATIONS, TERMS}),
        must_preserve={CLAIMS: ("certainty", "qualifiers")},
        note="A final formatting pass, like the coherence pass: it rewrites a "
             "draft in place and may not drop what the draft carried.",
    ),
    Retention(
        stage="Synthesis", task="*",
        may_omit=frozenset({CLAIMS, PUBLICATIONS, TERMS, INTERACTIONS,
                            DRUG_TARGETS, MEMBERSHIPS, NARRATIVE_ORDER}),
        must_carry=frozenset(),
        must_preserve={CLAIMS: ("certainty", "qualifiers")},
        note="A generative section -- an introduction, a section overview -- "
             "carries a subset of the state by construction. Coverage is not "
             "required of it; fidelity of what it does render still is.",
    ),
    # --- D, the topological projection --------------------------------------
    Retention(
        stage="Visualization", task="*",
        may_omit=frozenset({CLAIMS, NARRATIVE_ORDER}),
        must_carry=frozenset({TERMS}),
        must_preserve={INTERACTIONS: ("evidence_channels", "interaction_type"),
                       DRUG_TARGETS: ("action_type", "max_phase")},
        note="D discards narrative order by construction and renders no claim "
             "prose. Its interaction layer is projected from S* rather than "
             "retrieved again, so an edge it renders that S* does not hold is "
             "an introduction, not a declared divergence. The channels and the "
             "interaction type derived from them must be identical: a "
             "functional association may not arrive in the interface as a "
             "physical interaction. This is what the declaration is for -- "
             "while the layer was retrieved independently, 86% of the edges "
             "shared with S* arrived carrying a narrower channel set than S* "
             "recorded, and a fifth of them were retyped from physical to "
             "functional. A run with no finalized state has nothing to project "
             "from and will fail here, which is the correct signal.\n\n"
             "The drug layer is held to the same rule, and its preserved "
             "attributes are the direction of effect and the clinical stage. "
             "Those two are what make a drug edge more than an adjacency: "
             "rendering an inhibitor as a bare association, or a phase-1 "
             "candidate at the same weight as an approved drug, changes what "
             "the edge asserts. R may omit this layer entirely; D may not "
             "alter it. That asymmetry is the claim, so it is declared here "
             "rather than argued.\n\n"
             "Pathway membership is held to it as well: every protein-pathway "
             "edge D draws must be a participates_in S* holds. It carries no "
             "qualifier to preserve, so the rule is presence -- nothing drawn "
             "that S* lacks, nothing S* holds between two drawn nodes left out. "
             "This layer went unchecked until an offline audit of the frozen "
             "interfaces found one edge with no record behind it: a protein "
             "attached to a pathway because the narrative mentioned a cell type "
             "that shares its symbol.",
    ),
)

_DEFAULT = Retention(
    stage="*", task="*",
    may_omit=frozenset(DIMENSIONS),
    must_carry=frozenset(),
    must_preserve={},
    note="No obligation is declared for this projection, so nothing is required "
         "of it beyond the checks every stage runs.",
)


def obligation_for(stage, task):
    """The most specific declared obligation for one projection artifact."""
    for candidate in OBLIGATIONS:
        if candidate.stage == stage and candidate.task == task:
            return candidate
    for candidate in OBLIGATIONS:
        if candidate.stage == stage and candidate.task == "*":
            return candidate
    return _DEFAULT


def retention_report():
    """Every declared obligation, for the run record and the paper."""
    return [
        {"stage": o.stage, "task": o.task,
         "may_omit": sorted(o.may_omit),
         "must_carry": sorted(o.must_carry),
         "must_preserve": {k: list(v) for k, v in sorted(o.must_preserve.items())},
         "unprojected": sorted(o.unprojected),
         "note": o.note}
        for o in OBLIGATIONS
    ]
