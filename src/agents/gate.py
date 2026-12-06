"""Evidence Continuity Gate.

Deterministic, stage-aware validation applied to an agent artifact before it is
allowed to advance the pipeline:

    G_k(O_k, X_k) = 1[ V_k AND L_k AND C_k ]

where, for stage k,

  V_k  Schema Validity      required fields, identifier shape, field types,
                            allowed values, numeric bounds.
  L_k  Evidence Linkage     requests, claims, support links and publication
       and Coverage         identifiers resolve against the validation context;
                            supplied evidence is not silently omitted.
  C_k  State Consistency    the artifact introduces no entity or relation the
                            context does not support, and preserves relation
                            types, qualifications and uncertainty.

The gate is pure: it reads the candidate artifact O_k and its validation
context X_k, and returns a report. It never repairs, never mutates its inputs,
and never calls a model. Routing a failure back to the producing agent for a
revision is the caller's job (see ``run.py``).

Stage coverage is being filled in incrementally; a stage with no checks yet
reports a ``gate.stage_not_implemented`` warning rather than silently passing.
"""

import collections
import re

from dataclasses import dataclass, field

# The stance and certainty vocabularies live with the state schema, so the gate
# checks artifacts against the same allowed values the state stores.
from . import document
from . import retention
from .state import CERTAINTY_LEVELS, STANCE_CONTRADICTS, STANCES

# Stages K over which evidence continuity is required.
SEARCH = "Search"
REASONING = "Reasoning"
SYNTHESIS = "Synthesis"
VISUALIZATION = "Visualization"
STAGES = (SEARCH, REASONING, SYNTHESIS, VISUALIZATION)

# A violation either fails the gate (ERROR) or is recorded for the gate log
# without blocking (WARNING). Warnings exist so a newly added check can be
# observed on real runs before it is allowed to trigger a costly revision.
ERROR = "error"
WARNING = "warning"

# PubMed identifiers are 5-9 digits. The citation-field pattern accepts the
# shapes the reasoning prompts ask for (``PubMed:123``, ``PMID: 123``, bare id);
# the prose pattern additionally accepts a bare parenthesised id, mirroring
# ``general_utils.append_citations_to_paragraphs``. Kept local so the gate stays
# importable, and unit-testable, without the agent stack.
_PMID_MIN_DIGITS = 5
_PMID_MAX_DIGITS = 9
_CITATION_FIELD_PMID = re.compile(r'(?:PubMed|PMID)?\s*:?\s*(\d{4,})', re.IGNORECASE)
_PROSE_PMID = re.compile(
    r'(?:PubMed|PMID)\s*:?\s*(\d{4,})'      # (PubMed:12345678) / PMID: 12345678
    r'|pubmed\.ncbi\.nlm\.nih\.gov/(\d{4,})'  # the rendered link the report ships
    r'|\(\s*(\d{5,})\s*[\),;]',             # bare parenthetical id, e.g. (12345678)
    re.IGNORECASE,
)

# Lines that are structural rather than narrative, and so are exempt from the
# per-paragraph citation-coverage check.
_NON_NARRATIVE_PREFIXES = ("#", "|", "!", "<", ">", "-", "*", "```")

# Assertions of direct physical binding. STRING association rows are mostly
# functional associations, so these are only admissible when the supplied edge
# evidence carries an experimental channel (see query_utils.summarize_ppi_data
# and the cluster reasoning prompt, which both say so in prose today).
_PHYSICAL_BINDING_PHRASES = (
    "directly bind",
    "direct binding",
    "directly binds",
    "physically bind",
    "physical binding",
    "physically interact",
    "direct physical interaction",
    "forms a complex with",
    "form a complex with",
)
_EXPERIMENTAL_EVIDENCE_TOKENS = ("experiment", "database", "binding")

# Phrases that rest a statement on the literature or on received knowledge.
# Built from what the pathway overview actually wrote when its prompt asked for
# "supporting evidence from the literature" and supplied none: every one of the
# five frozen overviews carried such sentences ("widely recognized in the
# literature", "in agreement with extensive evidence", "have been implicated",
# "Published studies have shown", "the well-established view"). They carry no
# PMID and often no gene symbol -- the no-acronym instruction spells names out --
# so the identifier checks cannot see them. Only consulted when the caller
# declares that no publications were supplied; see _check_literature_appeals.
_SUPPORT_NOUN = r"(?:literature|evidence|studies|reports|findings|knowledge|research)"
_SUPPORT_QUALIFIERS = (r"(?:(?:the|extensive|prior|previous|existing|published|growing|"
                       r"substantial|accumulating|emerging|current|considerable)\s+)*")
_LITERATURE_APPEAL = re.compile(
    r"\b(?:"
    rf"(?:consistent|aligned|concordant|in\s+(?:agreement|keeping|line))\s+with\s+"
    rf"{_SUPPORT_QUALIFIERS}{_SUPPORT_NOUN}"
    rf"|supported\s+by\s+{_SUPPORT_QUALIFIERS}{_SUPPORT_NOUN}"
    r"|support\s+(?:from|in)\s+(?:the\s+)?literature"
    r"|(?:recognized|recognised|reported|described|documented|established|shown|supported)"
    r"\s+in\s+(?:the\s+)?literature"
    r"|(?:the\s+)?literature\s+(?:shows|showing|suggests|indicates|supports|reports|links|"
    r"linking|describes|demonstrates)"
    r"|(?:published|previous|prior|earlier|recent|numerous|several)\s+(?:studies|reports|"
    r"research|work|findings)"
    r"|studies\s+(?:have\s+|has\s+)?(?:shown|demonstrated|reported|suggested|indicated|"
    r"found|revealed|established|linked|implicated)"
    rf"|(?:growing|accumulating|extensive|substantial|emerging)\s+{_SUPPORT_NOUN}"
    r"|evidence\s+(?:suggests|indicates|shows|supports|demonstrates)"
    r"|(?:has|have)\s+(?:long\s+|previously\s+|consistently\s+|frequently\s+|widely\s+|"
    r"repeatedly\s+|also\s+)?been\s+(?:\w+ly\s+)?(?:implicated|linked|reported|shown|"
    r"demonstrated|documented|described|established|recognized|recognised|associated)"
    r"|(?:has|have)\s+long\s+been"
    r"|well[-\s](?:established|known|documented|recognized|recognised|characterized|"
    r"described|supported)"
    r"|best[-\s](?:supported|established|characterized|known)"
    r"|widely\s+(?:recognized|recognised|accepted|reported|known)"
    r"|(?:is|are|was|were)\s+known\s+(?:to|for|as)"
    r"|it\s+is\s+(?:well\s+)?(?:known|established|recognized|recognised|accepted)\s+that"
    r")\b",
    re.IGNORECASE)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")

# Prose verbs that assert a mechanism between two proteins. The split mirrors
# e8_channel_identity.py, which is what M2 is decomposed with: a *physical* verb
# claims a binding event and a *regulatory* verb a directed effect, and those are
# the two classes M2's unsupported relations fall into (22 of 80 and 87 of 253 on
# R1). Association verbs -- "associated with", "enriched in", "involved in" --
# say two proteins appear in one process, which co-membership in a pathway
# already supports; 0 of 84 such relations were unsupported, so asserting one
# without a citation is not the failure this check is for.
_RELATION_VERB = re.compile(
    r"\b(?:"
    r"binds?(?:\s+to)?|bound\s+to|forms?\s+(?:a\s+)?complex(?:\s+with)?|"
    r"heterodimeri[sz]es?|dimeri[sz]es?\s+with|interacts?\s+(?:directly\s+)?with|"
    r"phosphorylates?|dephosphorylates?|cleaves?|proteolytically\s+processes|"
    r"ubiquitinates?|glycosylates?|recruits?|sequesters?|"
    r"(?:is|are|acts?\s+as)\s+(?:a\s+)?(?:co)?receptors?\s+for|ligand\s+for|"
    r"activates?|inhibits?|suppresses?|represses?|induces?|upregulates?|"
    r"up-regulates?|downregulates?|down-regulates?|stimulates?|potentiates?|"
    r"antagoni[sz]es?|blocks?|drives?|triggers?|promotes?\s+(?:the\s+)?"
    r"(?:expression|activation|release|secretion)\s+of|signals?\s+through|"
    r"signals?\s+via|acts?\s+upstream\s+of|acts?\s+downstream\s+of|"
    r"transactivates?|modulates?\s+(?:the\s+)?activity\s+of"
    r")\b", re.IGNORECASE)
# A symbol as reports write them: capitals and digits, optionally hyphenated.
# Two in one sentence is what makes a mechanism verb a claim *between proteins*
# rather than about a protein and a process.
_SYMBOL_IN_PROSE = re.compile(r"\b[A-Z][A-Z0-9]{2,}(?:-[A-Z0-9]+)?\b")
# Words that match the symbol shape but name no gene.
_NOT_A_SYMBOL = {"DNA", "RNA", "MRNA", "PPI", "GWAS", "HDL", "LDL", "VLDL", "IDL",
                 "CNS", "UKB", "HR", "CI", "REAC", "KEGG", "GO", "WP", "PMID",
                 "PUBMED", "STRING", "ELISA", "PCR", "QPCR", "SNP", "CSF", "MRI",
                 "AND", "OR", "NOT", "THE", "ATP", "ADP", "NAD", "ROS", "TNF-A",
                 "SNARE"}
# Pathway and term identifiers share the symbol shape. A row of the enrichment
# table would otherwise read as a sentence asserting a mechanism between two
# pathways -- the first false positive this check produced.
_TERM_ID_SHAPE = re.compile(r"^(?:HSA-|R-HSA-|WP\d|GO\d|REAC|KEGG|MAP\d)", re.I)

# Default severity per violation code. Override per run via GateConfig.
DEFAULT_SEVERITIES = {
    # --- V: schema validity -------------------------------------------------
    "V.artifact_missing": ERROR,
    "V.artifact_wrong_shape": ERROR,
    "V.missing_field": ERROR,
    "V.field_wrong_type": ERROR,
    "V.field_empty": ERROR,
    "V.citation_malformed": ERROR,
    "V.citation_duplicated": WARNING,
    "V.identifier_out_of_bounds": ERROR,
    "V.score_out_of_bounds": ERROR,
    "V.unresolved_placeholder": WARNING,
    "V.assessment_wrong_shape": ERROR,
    "V.invalid_stance": ERROR,
    "V.invalid_certainty": ERROR,
    "V.claim_anchor_malformed": ERROR,
    # A set_aside entry that is not ``{"reason": ..., "ids": [...]}``. Read as
    # free text, an id named inside a reason was taken for one set aside.
    "V.set_aside_wrong_shape": ERROR,
    # --- L: evidence linkage and coverage -----------------------------------
    "L.citation_not_in_packet": ERROR,
    # The same failure for evidence that is not a publication. A packet of GO,
    # Reactome, STRING or cohort records has no PMIDs, so every publication-shaped
    # check passes it and an artifact could cite a record nobody supplied.
    "L.record_citation_not_in_packet": ERROR,
    "L.inline_citation_not_declared": ERROR,
    # Listed in ``citations`` and cited by no sentence. A warning until
    # 2026-11-08, and so never in a revision note: on BioInsight-3k the gated
    # arm's revisions moved records into the list, where the gate accepted them,
    # and the pipeline then appended the list to uncited paragraphs itself.
    "L.declared_citation_unused": ERROR,
    "L.packet_unused": ERROR,
    # Evidence left uncited and declared open by a gap that names what it is
    # about (``gap_checks``). A warning: the omission is declared, and it is
    # in the log beside the gap that declares it -- the declared form of
    # L.packet_unused and L.packet_item_unaccounted, as a budget is the declared
    # form of a drop.
    "L.gap_declared": WARNING,
    # A gap that names an item's id and nothing of what the item is. Held to the
    # set_aside reason rule, or it becomes the bin "not relevant" became there.
    "L.gap_unspecific": ERROR,
    # The partial form of L.packet_unused: an item of the packet that was
    # neither cited nor set aside with a reason. Opt-in (``account_for_packet``).
    "L.packet_item_unaccounted": ERROR,
    # A paragraph names what a supplied record is about -- a STRING partner --
    # and cites the record nowhere in that paragraph. Opt-in (``record_anchors``).
    "L.named_record_not_cited": ERROR,
    # A set_aside id that names nothing supplied.
    "L.set_aside_item_not_in_packet": ERROR,
    # A set_aside reason that names nothing of the record it sets aside: "not
    # relevant to the question" (178 of 179 reasons on BioInsight-3k) is a
    # reason any item could be given. Opt-in (``record_anchors``).
    "L.set_aside_reason_unspecific": ERROR,
    # A set_aside reason that rests on a record ranking below another supplied
    # record of its kind ("lower confidence scores than NOTCH1"). On
    # BioInsight-3k-all gpt-4o read "high-confidence" as "highest" and set aside
    # every partner but the first; L.set_aside_reason_unspecific passed it, since
    # the reason names its records. Opt-in (``account_for_packet``).
    "L.set_aside_by_rank": ERROR,
    # --- the v3 accounting contract (opt-in: ``accounting_contract == "v3"``) ---
    # A set_aside entry whose ground is missing, unknown, or untrue of its record:
    # "type" on a record of a type the declared question kind rests on, or with a
    # reason that does not state the record's type; "other_protein" on a record
    # that names the protein asked about; "duplicate" naming no cited record.
    "L.set_aside_ground_invalid": ERROR,
    # A supplied STRING record missing from ``edges``, or listed twice. Without
    # the list, dropping AZIN1, AZIN2 and ODC1 beside a cited STRAP is visible
    # only to a reader of the set_aside reasons.
    "L.edges_unlisted": ERROR,
    # An ``edges`` entry whose partner or score is not its record's.
    "C.edge_misreported": ERROR,
    # An ``edges`` decision the prose and set_aside do not carry out.
    "C.edge_decision_inconsistent": ERROR,
    # ``question_kind`` or ``edges`` missing or malformed under the contract.
    "V.contract_field_invalid": ERROR,
    # A record the source cites in a sentence that names what it records, and
    # that the projection cites in no such sentence: a rewrite moved the citation
    # onto a sentence that names nothing ("This association is characterized by a
    # combined score of 0.819 [E:ppi:EDC3]") or dropped it. Synthesis, opt-in
    # (``record_anchors``).
    "L.citation_placement_lost": ERROR,
    "L.paragraph_without_citation": WARNING,
    "L.request_missing": WARNING,
    "L.packet_not_ordered": ERROR,
    "L.item_below_threshold": ERROR,
    "L.duplicate_publication": WARNING,
    "L.publication_dropped": ERROR,
    "L.entity_dropped": ERROR,
    # A protein the call was asked about, handed a record for, and left out. The
    # model chose it away: R1's largest call returned 18 of the 42 proteins it was
    # given, and a revision that deleted a failing protein counted as a repair.
    "L.requested_entity_omitted": ERROR,
    "L.assessment_missing": ERROR,
    "L.assessment_unresolvable": ERROR,
    "L.source_unavailable": WARNING,
    "L.source_unusable": WARNING,
    "L.empty_packet": ERROR,
    "L.budgeted_omission": WARNING,
    "L.claim_omitted": WARNING,
    "L.claim_dropped": ERROR,
    "L.interaction_unprojected": WARNING,
    "L.drug_target_unprojected": WARNING,
    # --- C: state consistency -----------------------------------------------
    "C.unsupported_pmid_in_prose": ERROR,
    "C.unsupported_record_in_prose": ERROR,
    "C.set_aside_item_cited": ERROR,
    "C.unsupported_entity_record": ERROR,
    # A statement rested on "the literature" by a call that was handed none. It
    # cites nothing and names no identifier, so every other C check passes it.
    "C.unsupported_literature_claim": ERROR,
    # A mechanism asserted between two proteins with no citation anywhere near
    # it. Warning, not error: the statement may well be true and merely
    # unreferenced.
    "C.unsupported_relation_claim": WARNING,
    # A sentence cites a record and names nothing that record is about. Without
    # it, L.named_record_not_cited is cleared by one sentence citing every id.
    # Opt-in (``record_anchors``).
    "C.citation_not_anchored": ERROR,
    # A sentence cites a supplied record while saying it does not bear on the
    # question ("these records do not directly address its association with
    # Depression [E:go:GO:0005003]"). A citation says the record bears on its
    # sentence; a record that does not belongs in set_aside. Opt-in
    # (``account_for_packet``).
    "C.citation_in_disclaimer": ERROR,
    # An artifact's own gaps against its own fields, for a caller that declares
    # ``gap_checks`` (R3 on). A question declared open about the very subject
    # the artifact calls resolved, or a "resolved" with no supplied item cited
    # in a sentence, or certainty "high" beside a gap it lists about the same
    # subject: each says two things that cannot both hold.
    "C.resolved_with_open_gap": ERROR,
    "C.resolved_without_evidence": ERROR,
    "C.certainty_ignores_gap": ERROR,
    # The same against the state's open gaps, which the agent was not shown:
    # recorded, never sent back for revision.
    "C.certainty_ignores_open_gap": WARNING,
    # A gap naming a protein the state does not hold. The next round would
    # search for it, and nothing in S* says why it is there.
    "C.gap_entity_outside_state": ERROR,
    # The sentence-level form of C.unsupported_relation_claim, for a call that
    # declares which protein pairs it was handed (``supplied_pairs``): a
    # mechanism stated between two proteins that neither cites a supplied item
    # in its sentence nor names a pair the call was given.
    "C.relation_not_backed": ERROR,
    "C.unqualified_physical_binding": WARNING,
    "C.missing_evidence_limitation": WARNING,
    "C.publication_introduced": ERROR,
    "C.entity_introduced": ERROR,
    "C.claim_introduced": ERROR,
    "C.claim_certainty_altered": ERROR,
    "C.claim_qualifier_dropped": ERROR,
    "C.interaction_qualification_altered": ERROR,
    # Direction and clinical stage are what a drug edge asserts. Altering
    # either changes the assertion, so this is an error, not a warning.
    "C.drug_qualification_altered": ERROR,
    "C.silent_truncation": WARNING,
    "C.certainty_ignores_contradiction": WARNING,
    # --- gate bookkeeping ---------------------------------------------------
    "gate.stage_not_implemented": WARNING,
    "gate.task_not_implemented": WARNING,
    "gate.context_incomplete": WARNING,
    "gate.empty_request": WARNING,
}


@dataclass(frozen=True)
class Violation:
    """One failed check. ``code`` is stable and machine-readable."""

    check: str          # "V" | "L" | "C" | "gate"
    code: str
    message: str
    severity: str = ERROR
    detail: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "check": self.check,
            "code": self.code,
            "message": self.message,
            "severity": self.severity,
            "detail": self.detail,
        }


# The three invariant classes G_k is built from. ``gate.*`` codes are
# bookkeeping about the evaluation itself, not an invariant, and are never
# ablated.
INVARIANT_CLASSES = ("V", "L", "C")

# The ablation arms of G1. Each names the subset of invariants that is
# *enforced*; the rest still run and are still logged, but cannot reject an
# artifact. Naming them here rather than accepting arbitrary subsets keeps the
# arm identifier that lands in the log comparable across runs.
INVARIANT_SETS = {
    "none": (),
    "V": ("V",),
    "VL": ("V", "L"),
    "VC": ("V", "C"),
    "VLC": ("V", "L", "C"),
}


@dataclass
class GateConfig:
    """Per-run gate tuning.

    ``severity_overrides`` maps a violation code to ERROR or WARNING, so a check
    can be demoted (to observe it on real data first) or promoted (once it is
    known not to misfire) without touching the check itself.

    ``enforced`` names which of V_k, L_k, C_k this run lets reject an artifact.
    It is the G1 ablation knob, and it demotes rather than skips: an unenforced
    invariant is still evaluated and still recorded, as a warning. That
    distinction is what makes the ablation cheap to read -- a single run with
    everything enforced already contains every subset's *detection* outcome,
    because each violation carries the class that raised it. What one run cannot
    contain is the subset's *enforcement* outcome, since a demoted violation
    triggers no revision; measuring that needs the arm actually run.
    """

    severity_overrides: dict = field(default_factory=dict)
    # Paragraphs shorter than this are connective text, not evidence-bearing
    # claims, and are exempt from citation-coverage.
    min_paragraph_words: int = 25
    enforced: tuple = INVARIANT_CLASSES

    def severity(self, code):
        if code in self.severity_overrides:
            base = self.severity_overrides[code]
        else:
            base = DEFAULT_SEVERITIES.get(code, ERROR)
        # An invariant this arm does not enforce cannot reject an artifact, and
        # no per-code promotion may override that: "this run did not enforce
        # L_k" has to hold for every L code or the arm is not the arm.
        cls = code.split(".", 1)[0]
        if base == ERROR and cls in INVARIANT_CLASSES and cls not in self.enforced:
            return WARNING
        return base

    @property
    def arm(self):
        """The G1 arm name, for the log."""
        enforced = tuple(self.enforced)
        for name, classes in INVARIANT_SETS.items():
            if tuple(classes) == enforced:
                return name
        return "+".join(enforced) or "none"


DEFAULT_CONFIG = GateConfig()


def config_for_invariants(name, **kwargs):
    """Build the :class:`GateConfig` for one G1 arm, by name.

    ``name`` is a key of :data:`INVARIANT_SETS` ("none", "V", "VL", "VC",
    "VLC"). Anything else is an error rather than a silent fallback to the full
    gate, because an arm that quietly ran as VLC would be reported as its
    intended arm and contaminate the comparison.
    """
    if name not in INVARIANT_SETS:
        raise ValueError(
            f"unknown invariant set {name!r}; expected one of "
            f"{', '.join(sorted(INVARIANT_SETS))}")
    return GateConfig(enforced=INVARIANT_SETS[name], **kwargs)


@dataclass
class GateReport:
    """The outcome of G_k for one artifact."""

    stage: str
    task: str
    violations: list = field(default_factory=list)
    checks_run: list = field(default_factory=list)
    # Which declared retention obligation was applied, when the artifact is a
    # projection. Recorded so the log shows what was required of it.
    obligation: str = ""

    @property
    def passed(self):
        """G_k == 1 iff no ERROR-severity violation was raised."""
        return not any(v.severity == ERROR for v in self.violations)

    @property
    def errors(self):
        return [v for v in self.violations if v.severity == ERROR]

    @property
    def warnings(self):
        return [v for v in self.violations if v.severity == WARNING]

    def failed_checks(self):
        """Which of V_k, L_k, C_k evaluated to 0."""
        return sorted({v.check for v in self.errors})

    def codes(self):
        """Every violation code raised, deduplicated, in the order raised."""
        seen, out = set(), []
        for violation in self.violations:
            if violation.code not in seen:
                seen.add(violation.code)
                out.append(violation.code)
        return out

    def failure_mode(self):
        """Whether the artifact could be interpreted at all.

        ``parse``    no V/L/C check ran, because the stage evaluator could not
                     interpret the artifact: the agent returned nothing, or
                     returned something that is not the shape its task declares.
        ``content``  the artifact was well formed and a check found something.
        ``None``     nothing failed.

        These are kept apart because they are evidence about different things. A
        weaker Reasoning Agent fails more often at emitting parseable JSON, which
        is a capability floor of the model; folding it into the structural
        failure rate would report a model limitation as a property of the gate.
        """
        if not self.errors:
            return None
        return "parse" if not self.checks_run else "content"

    def feedback(self):
        """Corrective text handed back to the producing agent for a revision."""
        if self.passed:
            return ""
        lines = [
            "Your previous response was REJECTED by the evidence-continuity gate.",
            "Correct every point below and return the SAME JSON response format.",
            "",
        ]
        # One line per passed-over item buried the request: a revision handed
        # 56 such lines returned the artifact unchanged. The per-item codes are
        # therefore folded, one line per code (per sentence for the statement
        # checks), and every other error keeps its own line.
        #
        # The folded lines say what to write, not only what is missing. The line
        # this replaced ended "put every other one in 'set_aside' with the
        # reason", and the gated arm's revisions did exactly that: on
        # BioInsight-3k they moved silent records into set_aside under "not
        # relevant to the question" and left the sentences as they were.
        folded = {code: [v for v in self.errors if v.code == code]
                  for code in _FOLDED_CODES}
        # What decides whether a record is cited at all comes first: CCN3's rank
        # reason was one line among 31 and survived five revisions.
        unfolded = [v for v in self.errors if v.code not in _FOLDED_CODES]
        unfolded.sort(key=lambda v: (v.code not in _LEADING_CODES,
                                     _LEADING_CODES.index(v.code)
                                     if v.code in _LEADING_CODES else 0))
        for violation in unfolded:
            lines.append(f"- [{violation.check}] {violation.message}")

        missing_edges = folded["L.edges_unlisted"]
        if missing_edges:
            lines.append(
                f"- [L] 'edges' must list each supplied STRING record once; these are "
                f"missing or repeated: "
                f"{', '.join(v.detail.get('record_id', '') for v in missing_edges)}.")

        listed = folded["L.declared_citation_unused"]
        if listed:
            names = ", ".join(_violation_item(v) for v in listed)
            lines.append(
                f"- [L] Listed in 'citations' but cited in no sentence: {names}. "
                f"Cite each one inline, right after the statement it supports; "
                f"a list is not a statement.")

        by_sentence = {}
        for violation in folded["L.named_record_not_cited"]:
            key = (violation.detail.get("where", ""),
                   violation.detail.get("sentence", 0))
            by_sentence.setdefault(key, []).append(violation)
        for (where, sentence), group in sorted(by_sentence.items(),
                                               key=lambda kv: (str(kv[0][0]), kv[0][1])):
            prefix = f"{where}: " if where else ""
            names = ", ".join(sorted({n for v in group for n in v.detail.get("names", ())}))
            records = ", ".join(v.detail.get("record_id", "") for v in group)
            excerpt = group[0].detail.get("excerpt", "")
            lines.append(
                f"- [L] {prefix}sentence {sentence} (\"{excerpt[:90]}\") names "
                f"{names} but its paragraph cites none of {records}. Cite each "
                f"record where its protein is named, and take it out of "
                f"'set_aside' if it is there.")

        for violation in folded["C.citation_not_anchored"]:
            prefix = f"{violation.detail['where']}: " if violation.detail.get("where") else ""
            expected = ", ".join(violation.detail.get("expected", ())[:3])
            if violation.detail.get("lead"):
                lines.append(
                    f"- [C] {prefix}sentence {violation.detail.get('sentence', 0)} "
                    f"begins {violation.detail['lead']!r} and cites "
                    f"{violation.detail.get('record_id', '')} without naming "
                    f"{expected or 'what it records'}; name it in that sentence "
                    f"instead of referring back.")
                continue
            lines.append(
                f"- [C] {prefix}sentence {violation.detail.get('sentence', 0)} cites "
                f"{violation.detail.get('record_id', '')} but names nothing it records"
                f"{f' ({expected})' if expected else ''}. Move the citation to the "
                f"sentence that states what it shows, or state it there.")

        unaccounted = [v.detail.get("record_id", "")
                       for v in folded["L.packet_item_unaccounted"]]
        if unaccounted:
            lines.append(
                f"- [L] {len(unaccounted)} supplied items are neither cited nor "
                f"listed in 'set_aside': {', '.join(unaccounted)}. Cite each one in "
                f"the sentence whose statement it supports, contradicts or "
                f"qualifies. Set one aside only with a reason that names it -- its "
                f"partner, its term, or the record it is a reference for.")

        unspecific = folded["L.set_aside_reason_unspecific"]
        if unspecific:
            named = ", ".join(
                f"{v.detail.get('record_id', '')}"
                + (f" ({v.detail['hint']})" if v.detail.get("hint") else "")
                for v in unspecific)
            lines.append(
                f"- [L] A 'set_aside' reason must name each record it sets aside, "
                f"and these are not named by theirs: {named}. A reason such as "
                f"'not relevant to the question' fits any item, and so does one "
                f"that repeats the question's words; say what the record is -- "
                f"its partner, its term, or what its statement says -- and why "
                f"that does not bear on the question, or cite it.")
        return "\n".join(lines)

    def summary(self):
        verdict = "PASS" if self.passed else f"FAIL({','.join(self.failed_checks())})"
        return (
            f"[gate] {self.stage}/{self.task}: {verdict} "
            f"({len(self.errors)} error, {len(self.warnings)} warning)"
        )

    def to_dict(self):
        return {
            "stage": self.stage,
            "task": self.task,
            "passed": self.passed,
            "failed_checks": self.failed_checks(),
            "checks_run": self.checks_run,
            "obligation": self.obligation,
            "failure_mode": self.failure_mode(),
            "violations": [v.to_dict() for v in self.violations],
        }


def merge_reports(reports, stage=None, task=None):
    """Combine per-item reports into one verdict for a multi-record artifact."""
    reports = [r for r in reports if r is not None]
    if not reports:
        return GateReport(stage=stage or "", task=task or "")
    merged = GateReport(
        stage=stage or reports[0].stage,
        task=task or reports[0].task,
    )
    for report in reports:
        merged.violations.extend(report.violations)
        for check in report.checks_run:
            if check not in merged.checks_run:
                merged.checks_run.append(check)
    return merged


# ============================================================
# Identifier and prose helpers
# ============================================================

def _pmids_in_citation_field(citations, record_ids=()):
    """Normalized PMIDs declared in an artifact's ``citations`` field, in order.

    Returns ``(pmids, malformed)`` where ``malformed`` holds the raw entries
    that yielded no identifier.

    An entry naming a supplied record (``record_ids``, empty for every packet
    the pipeline builds) is a record citation and is resolved as one in
    :func:`_check_linkage`. Read as a PMID, the digits of ``E:go:GO:0007565``
    became the citation of a publication nobody supplied.
    """
    if citations is None:
        return [], []
    if isinstance(citations, str):
        citations = [citations]

    pmids, malformed = [], []
    for entry in citations:
        if record_ids and _record_ids_in(str(entry), record_ids):
            continue
        found = _CITATION_FIELD_PMID.findall(str(entry))
        if not found:
            malformed.append(str(entry))
            continue
        pmids.extend(found)
    return pmids, malformed


# A record identifier: a short namespace, a colon, then the identifier. Kept
# deliberately narrow so ordinary prose ("Figure 2: the pathway") is not read as
# a citation.
_RECORD_ID_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_.]{0,15}):([A-Za-z0-9][A-Za-z0-9:._\-]{1,63})")


def _record_alias_map(context):
    """Other identifiers that name a packet record, as the caller declares them.

    A record supplied as ``E:go:GO:0005515`` is the same evidence whether an
    artifact cites that id or the GO term inside it. Without this, the gate would
    be measuring citation style: an answer that cites the underlying identifier
    would be reported as citing evidence nobody supplied. The caller declares the
    mapping because only it knows which identifiers its records carry.
    """
    aliases = (context or {}).get("record_aliases") or {}
    if not isinstance(aliases, dict):
        return {}
    return {str(k).strip(): str(v).strip() for k, v in aliases.items()
            if str(k).strip() and str(v).strip()}


def _packet_items(context):
    """``(record id, PMID or "")`` for every packet item that carries a record id.

    None when no readable packet applies.
    """
    packet = (context or {}).get("packet")
    if isinstance(packet, str):
        import ast
        try:
            packet = ast.literal_eval(packet)
        except (ValueError, SyntaxError):
            return None
    if not isinstance(packet, (list, tuple)):
        return None
    items = []
    for item in packet:
        if isinstance(item, dict):
            identifier = str(item.get("id") or "").strip()
            if identifier and ":" in identifier:
                pmid = str(item.get("PMID") or item.get("pmid") or "").strip()
                items.append((identifier, pmid))
    return items


def _packet_record_ids(context):
    """Identifiers of packet items that are records rather than publications.

    Empty for every packet the pipeline builds, because those items are
    publications keyed by PMID. A caller that supplies typed records -- the
    BioInsight-1k adapter does -- gives each one an ``id``, and that is what
    turns the record-level checks below on. Deliberately opt-in: a packet with no
    record ids must behave exactly as it did before these checks existed.
    """
    items = _packet_items(context)
    if items is None:
        return set()
    ids = {identifier for identifier, _pmid in items}
    ids.update(_record_alias_map(context))
    return ids


def _record_ids_in(text, known):
    """Record identifiers cited in text, restricted to the packet's namespaces.

    Only namespaces the packet itself uses are read. Otherwise an artifact that
    names a GO term the request is about, in a run whose packet is publications,
    would be reported as citing evidence nobody supplied -- a new failure in
    every existing pipeline call, which is not what generalising a check means.
    """
    prefixes = {i.split(":", 1)[0] for i in known}
    if not prefixes:
        return []
    found, seen = [], set()
    for match in _RECORD_ID_RE.finditer(text or ""):
        token = match.group(0)
        if match.group(1) in prefixes and token not in seen:
            seen.add(token)
            found.append(token)
    return found


def _without_record_ids(text, known):
    """Text with every supplied record identifier blanked out.

    ``E:pmid:12345678`` names a packet record. Read by the prose PMID pattern it
    was also an inline publication citation, which the declared list -- holding
    the record id -- then "failed to declare".
    """
    if not known or not text:
        return text or ""
    return _RECORD_ID_RE.sub(
        lambda m: " " if m.group(0).rstrip(".") in known else m.group(0), text)


def _pmids_in_prose(text):
    """PMIDs cited inline in narrative text, de-duplicated, in order."""
    if not text:
        return []
    seen, out = set(), []
    for labelled, linked, bare in _PROSE_PMID.findall(str(text)):
        pmid = labelled or linked or bare
        if pmid and pmid not in seen:
            seen.add(pmid)
            out.append(pmid)
    return out


def _narrative_paragraphs(text, min_words):
    """Evidence-bearing paragraphs, excluding headings, tables, figures, lists."""
    if not text:
        return []
    paragraphs = []
    for block in re.split(r"\n\s*\n", str(text)):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        if any(ln.startswith(_NON_NARRATIVE_PREFIXES) for ln in lines):
            continue
        paragraph = " ".join(lines)
        if len(paragraph.split()) >= min_words:
            paragraphs.append(paragraph)
    return paragraphs


# ------------------------------------------------------------
# Statements: which sentence cites what
# ------------------------------------------------------------
# The identifier checks above compare two sets -- what the ``citations`` list
# declares and what the prose cites anywhere -- and never ask which sentence
# cites which item. That was enough to see an invented PMID and blind to a list
# standing in for statements. These helpers read prose as the ECR* scorer does
# (``tools/ecr_star.py:split_sentences``), so "cited in a sentence" means one
# thing in this repository: a citation written after the full stop ("... lipase.
# [E:ppi:LPL]") belongs to the sentence before it.

_LEADING_CITATIONS = re.compile(
    r"^(?:\s|[,;]|\[[^\]]*\]|\((?:PubMed|PMID|E:)[^)]*\))+", re.IGNORECASE)
_CITATION_LIST_TAIL = re.compile(r"\n\s*Citations:.*\Z", re.S)

# Messages for these codes are folded in GateReport.feedback.
_FOLDED_CODES = ("L.declared_citation_unused", "L.named_record_not_cited",
                 "C.citation_not_anchored", "L.packet_item_unaccounted",
                 "L.set_aside_reason_unspecific", "L.edges_unlisted")

# Unfolded codes put first in a revision note, in this order.
_LEADING_CODES = ("V.contract_field_invalid", "L.set_aside_by_rank",
                  "L.set_aside_ground_invalid", "C.citation_in_disclaimer",
                  "C.edge_decision_inconsistent", "C.edge_misreported")


def _violation_item(violation):
    detail = violation.detail
    if detail.get("record_id"):
        return detail["record_id"]
    return f"PubMed:{detail['pmid']}" if detail.get("pmid") else "?"


def _paragraph_statements(text):
    """``[[sentence, ...], ...]``: paragraphs of prose, each split into sentences.

    A paragraph is a block between blank lines. Leading citations are carried
    back onto the sentence they follow, never across a paragraph break.
    """
    body = _CITATION_LIST_TAIL.sub("", str(text or "")).strip()
    paragraphs = []
    for block in re.split(r"\n\s*\n", body):
        sentences = []
        for segment in _SENTENCE_BREAK.split(block.strip()):
            lead = _LEADING_CITATIONS.match(segment)
            if sentences and lead and lead.group(0).strip(" ,;"):
                sentences[-1] += " " + lead.group(0).strip()
                segment = segment[lead.end():]
            if segment.strip():
                sentences.append(segment.strip())
        if sentences:
            paragraphs.append(sentences)
    return paragraphs


def _pmid_record_map(context):
    """``{PMID: record id}`` for packet records that are publications."""
    return {pmid: identifier for identifier, pmid in (_packet_items(context) or [])
            if pmid}


def _canonical_citations(text, context):
    """Every supplied item a piece of text cites, under one name each.

    A record is named by its packet id (aliases resolved), a publication by its
    packet record id when it has one and ``PubMed:N`` otherwise -- so citing
    ``E:pmid:12345678``, ``PubMed:12345678`` and ``(12345678)`` is one citation.
    """
    supplied = _packet_record_ids(context)
    aliases = _record_alias_map(context)
    by_pmid = _pmid_record_map(context)
    cited = set()
    for token in _record_ids_in(text, supplied):
        token = token.rstrip(".")
        cited.add(aliases.get(token, token))
    for pmid in _pmids_in_prose(_without_record_ids(text, supplied)):
        cited.add(by_pmid.get(pmid, f"PubMed:{pmid}"))
    return cited


def _spec_for(task):
    return _RECORD_SPECS.get(task) or _ENTITY_MAP_SPECS.get(task)


def statement_citations(task, record, context=None):
    """``[(sentence, sorted ids)]`` for the prose one Reasoning record writes.

    ``record`` is one record of ``task``'s spec -- for Protein_Function_Analysis,
    one protein's entry. Public so that what enters the state is decided by the
    reading the gate checks, not by the ``citations`` list beside it.
    """
    spec = _spec_for(task)
    if spec is None or not isinstance(record, dict):
        return []
    prose = "\n\n".join(str(record.get(name, "")) for name in spec["prose_fields"])
    return [(sentence, sorted(_canonical_citations(sentence, context)))
            for paragraph in _paragraph_statements(prose) for sentence in paragraph]


def inline_pmids(task, record, context=None):
    """PMIDs one Reasoning record cites in a sentence, as bare digits."""
    by_record = {identifier: pmid for pmid, identifier in _pmid_record_map(context).items()}
    out = set()
    for _sentence, ids in statement_citations(task, record, context):
        for identifier in ids:
            if identifier.startswith("PubMed:"):
                out.add(identifier.split(":", 1)[1])
            elif identifier in by_record:
                out.add(by_record[identifier])
    return out


def _record_anchors(context):
    """What names each supplied record, as the caller declares it.

    ``{record id: {"names": [...], "named_by": [[...], ...], "backs": [...],
    "quote": "..."}}``. ``names`` are the words a sentence uses to say what the
    record is about (a STRING partner, a GO term, a pathway); ``named_by`` the
    token sets whose joint mention means the record is being talked about;
    ``backs`` the supplied records a publication is a reference for; ``quote``
    the text of a record with nothing shorter to name it by. Declared by the
    caller, like ``record_aliases``, because only it knows what its records say
    -- and built from the record alone (``agents/anchors.py``), never from what
    an external benchmark requires.
    """
    raw = (context or {}).get("record_anchors")
    if not isinstance(raw, dict):
        return {}
    anchors = {}
    for identifier, spec in raw.items():
        if not isinstance(spec, dict):
            continue
        anchors[str(identifier)] = {
            "names": [str(n) for n in spec.get("names") or () if str(n).strip()],
            "named_by": [[str(t) for t in group if str(t).strip()]
                         for group in spec.get("named_by") or () if group],
            "backs": [str(b) for b in spec.get("backs") or () if str(b).strip()],
            "quote": str(spec.get("quote") or ""),
        }
    return anchors


_PHRASE_STOPWORDS = {"activity", "process", "pathway", "regulation", "protein",
                     "cellular", "cell", "involved", "with", "from", "that", "into",
                     "type", "via", "by", "the", "and", "of"}


def _mentions(text, name):
    """Whether ``text`` names ``name``.

    A symbol (one token with a capital) must appear exactly, as a whole word:
    gene symbols are written in capitals and the English words some spell are
    not. A phrase (a GO term, a pathway) is matched without case, in full or by
    half of its content words, each by its first five letters: "efflux of
    cholesterol" names "cholesterol efflux", and "mitochondrial organization"
    names "mitochondrial membrane organization".
    """
    name = str(name).strip()
    if not name:
        return False
    if " " not in name and any(c.isupper() for c in name):
        return re.search(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])",
                         text) is not None
    lowered = text.lower()
    if re.search(rf"(?<![a-z0-9]){re.escape(name.lower())}(?![a-z0-9])", lowered):
        return True
    words = [w for w in re.findall(r"[a-z0-9]+", name.lower())
             if len(w) >= 4 and w not in _PHRASE_STOPWORDS]
    if not words:
        return False
    stems = {t[:5] for t in re.findall(r"[a-z0-9]+", lowered) if len(t) >= 4}
    hits = sum(1 for w in words if w[:5] in stems)
    return hits >= -(-len(words) // 2)


def _quotes(text, source, span=4):
    """Whether ``text`` repeats ``span`` consecutive words of ``source``."""
    words = re.findall(r"[a-z0-9]+", str(source).lower())
    haystack = " " + " ".join(re.findall(r"[a-z0-9]+", str(text).lower())) + " "
    return any(" " + " ".join(words[i:i + span]) + " " in haystack
               for i in range(len(words) - span + 1))


def _names_record(text, anchor, cited=()):
    """Whether ``text`` says what the anchored record is about.

    ``cited`` are the items cited beside it: a publication cited next to the
    record it is a reference for is placed, whatever the sentence says.
    """
    if any(_mentions(text, name) for name in anchor["names"]):
        return True
    if set(anchor["backs"]) & set(cited):
        return True
    return bool(anchor["quote"]) and _quotes(text, anchor["quote"])


# Words a set_aside reason can use about any record: they say that it was set
# aside, or what kind of record it is, never what it says. Of the 1,538 reasons
# rejected in arm C's attempts on BioInsight-3k v3, 852 read "not (directly)
# relevant to the question"; most of the rest add only the question's words.
_REASON_FILLER = frozenset("""
    relevant irrelevant relevance related unrelated relate relates relation
    directly direct question questions asked asks specific specifically specify
    specifies general generally context background focus scope topic pertain
    pertains pertinent bear bears bearing address addresses addressed concern
    concerns concerned important importance needed necessary useful applicable
    mention mentions mentioned discuss discusses discussed describe describes
    described provide provides provided record records item items publication
    publications reference references paper papers literature citation citations
    cite cited evidence statement statements annotation annotations function
    functions functional protein proteins partner partners interaction
    interactions role roles does this that these those with about from into other
    others only also here there which being been have than then they their them
    what when where while because since supplied given answer task information
    data detail details contribute contributes support supports supporting
    regarding connected association associations associated string score scores
    combined confidence lower higher high primary main core pmid gene genes
    involve involves involved activity activities process processes pathway
    pathways regulation cellular cell cells type plays play part
""".split())


def _content_stems(text):
    """The words of ``text`` that can say what a record is, by their first five
    letters (as ``_mentions`` reads phrases): four letters or more, not filler."""
    return {w[:5] for w in re.findall(r"[a-z]+", str(text or "").lower())
            if len(w) >= 4 and w not in _REASON_FILLER}


def _question_stems(context):
    request = (context or {}).get("request")
    question = request.get("question") if isinstance(request, dict) else request
    return _content_stems(question) if isinstance(question, str) else set()


# What may stand between ids that share the words after the last of them.
_ID_CONNECTOR = re.compile(r"[\s,(\[]*(?:(?:and|or|&)[\s,(\[]*)*", re.IGNORECASE)


def _described_ids(reason, context, topic):
    """The supplied items a reason writes by id, each followed by words of its own.

    An id is described by the words after it, up to the next id; ids joined by
    a comma or "and" share the words after the last of them ("E:fn:5 and
    E:pmid:23250050 describe VGF's antimicrobial activity"). Words before an id
    are not its, nor words after a later id: on BioInsight-3k "The following
    records are not directly relevant to the specific question about endothelial
    role contributions: E:ppi:ACVR1, E:ppi:TGFB3, E:ppi:TGFB1" and two PMIDs
    "not directly relevant to the question" beside "STRING partners of APOE"
    were what a whole-reason reading let through.
    """
    marks = [(m.start(), m.end(), _canonical_citations(m.group(0), context))
             for m in _RECORD_ID_RE.finditer(reason)]
    marks = [m for m in marks if m[2]]
    described, pending = set(), set()
    for position, (_start, end, cited) in enumerate(marks):
        pending |= cited
        following = reason[end:marks[position + 1][0]] if position + 1 < len(marks) \
            else reason[end:]
        if _ID_CONNECTOR.fullmatch(following):
            continue
        if _content_stems(following) - topic:
            described |= pending
        pending = set()
    return described


def _reason_names_record(reason, identifier, anchor, cited, described, topic):
    """Whether a set_aside ``reason`` says which record it covers and what it is.

    A name, or the record a publication backs, counts as it does in a sentence.
    A statement with nothing shorter to name it by is named by two of its content
    words -- "body fluid homeostasis" names "Plays a role in the control of body
    fluid homeostasis", with no four words in a row to copy -- and by its own id
    followed by a word that is not filler (``_described_ids``). Words of the
    question count for neither: "not relevant to SYT1's roles in neurotransmitter
    release" shares two words with SYT1's calcium-sensor statement and restates
    the question, which fits any record; so does "E:fn:5: not relevant".
    """
    if any(_mentions(reason, name) for name in anchor["names"]):
        return True
    if set(anchor["backs"]) & set(cited):
        return True
    if identifier in described:
        return True
    said = _content_stems(reason) - topic
    return bool(anchor["quote"]) and len(said & _content_stems(anchor["quote"])) >= 2


def _anchor_hint(anchor):
    if anchor["names"]:
        return anchor["names"][0]
    if anchor["backs"]:
        return f"a reference for {anchor['backs'][0]}"
    return "say what its statement says" if anchor["quote"] else ""


def _supplied_pairs(context):
    """``{frozenset({a, b}): physical}`` for the protein pairs a call was given.

    None when the caller declared none, which keeps the relation check below
    off for every call that predates it.
    """
    raw = (context or {}).get("supplied_pairs")
    if raw is None:
        return None
    pairs = {}
    for entry in raw or ():
        if isinstance(entry, dict):
            members, physical = entry.get("pair") or (), bool(entry.get("physical"))
        elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
            members, physical = entry[:2], bool(entry[2]) if len(entry) > 2 else False
        else:
            continue
        members = [str(m).strip() for m in members if str(m).strip()]
        if len(members) == 2 and members[0] != members[1]:
            key = frozenset(members)
            pairs[key] = pairs.get(key, False) or physical
    return pairs


# Verbs that claim a binding event, for the pair-level qualification check.
_PHYSICAL_VERB = re.compile(
    r"\b(?:binds?(?:\s+to)?|bound\s+to|forms?\s+(?:a\s+)?complex|"
    r"heterodimeri[sz]es|dimeri[sz]es\s+with|directly\s+interacts?|"
    r"interacts?\s+directly|physically\s+interacts?|phosphorylates?|"
    r"dephosphorylates?|ubiquitinates?|cleaves?)\b", re.IGNORECASE)


def _packet_pmids(context):
    """PMIDs of the evidence packet B_q supplied to this stage.

    Accepts the shape produced by ``planning_utils.rank_pathways_by_pubmed_relevance``
    (a list of publication dicts), a bare list of identifiers, or None when no
    packet applies to the task. A packet round-tripped through ``to_csv`` comes
    back as a repr string, so that shape is decoded too.
    """
    packet = (context or {}).get("packet")
    if packet is None:
        return None
    if isinstance(packet, str):
        import ast
        try:
            packet = ast.literal_eval(packet)
        except (ValueError, SyntaxError):
            return set(_CITATION_FIELD_PMID.findall(packet))
    if not isinstance(packet, (list, tuple, set)):
        return None  # e.g. a NaN cell: no packet applies
    pmids = set()
    for item in packet:
        if isinstance(item, dict):
            raw = item.get("PMID", item.get("pmid", ""))
        else:
            raw = item
        raw = str(raw).strip()
        if raw and raw.upper() != "N/A":
            found = _CITATION_FIELD_PMID.findall(raw)
            pmids.update(found or [raw])
    return pmids


def _budget_index(context):
    """``{item: budget name}`` for every omission the caller declared.

    A projection that applies a top-N cut must hand over what the cut set aside.
    Without it an item absent from the output is indistinguishable from one that
    was lost, and the two are not comparable across systems: a declared
    truncation is a property of this run's display, a loss is a failure.
    """
    index = {}
    for name, omitted in (context or {}).get("declared_budgets", {}).items():
        for item in omitted or ():
            index.setdefault(str(item), name)
    return index


def _allowed_entities(context):
    """Entity surface the artifact is permitted to introduce records for."""
    allowed = (context or {}).get("allowed_entities")
    if allowed is None:
        return None
    return {str(e).strip() for e in allowed if str(e).strip()}


# Enrichment term identifiers as they appear in a report or interface, e.g.
# GO:0007268, REAC:R-HSA-112310, KEGG:04722, WP:WP4966, HP:0002185.
_TERM_ID = re.compile(r'\b(?:GO|REAC|KEGG|WP|HP|CORUM|TF|MIRNA|HPA):[A-Za-z0-9_\-\.]+')

# A projection may carry an identifier as prose, as a PubMed URL, or as a
# rendered reference label, so all three shapes are collected.
_PROJECTION_PMID = re.compile(
    r'pubmed\.ncbi\.nlm\.nih\.gov/(\d{4,})'
    r'|(?:PubMed|PMID)\s*:?\s*(\d{4,})',
    re.IGNORECASE,
)


def _pmids_in_projection(text):
    """Every PubMed identifier reachable in a rendered report or interface."""
    if not text:
        return set()
    return {labelled or bare for labelled, bare in _PROJECTION_PMID.findall(str(text))}


def _term_ids(text):
    """Enrichment term identifiers referenced in a rendered artifact."""
    if not text:
        return set()
    return {term.rstrip(".") for term in _TERM_ID.findall(str(text))}


# ============================================================
# Reasoning stage: artifact specifications
# ============================================================
# Each spec declares the schema V_k enforces and which fields carry narrative
# claims that L_k and C_k must trace back to the evidence packet.

# ``evidence_assessment``, ``certainty`` and ``gaps`` are what keep a
# contradictory finding, a qualified one, and an open question as structured
# attributes rather than as prose that later stages can quietly drop.
_ASSESSMENT_FIELDS = {"evidence_assessment": list, "certainty": str, "gaps": list}

_RECORD_SPECS = {
    "Pathway_Analysis": {
        "required": {"description": str, "explanation": str, "citations": list,
                     **_ASSESSMENT_FIELDS},
        "prose_fields": ("description", "explanation"),
    },
    "Cluster_Function_Analysis": {
        "required": {"cluster_function": str, "explanation": str, "citations": list,
                     **_ASSESSMENT_FIELDS},
        "prose_fields": ("cluster_function", "explanation"),
    },
    # Produced in a follow-up search-reasoning round against one open gap.
    "Gap_Resolution": {
        "required": {"resolution": str, "resolved": bool, "citations": list,
                     **_ASSESSMENT_FIELDS},
        "prose_fields": ("resolution",),
    },
}

# Protein_Function_Analysis returns a mapping of entity -> record instead of a
# single record, so it is validated per entry against this inner spec.
_ENTITY_MAP_SPECS = {
    "Protein_Function_Analysis": {
        "required": {"function": str, "explanation": str, "citations": list,
                     **_ASSESSMENT_FIELDS},
        "prose_fields": ("function", "explanation"),
    },
}


def _add(out, config, check, code, message, **detail):
    out.append(Violation(
        check=check,
        code=code,
        message=message,
        severity=config.severity(code),
        detail=detail,
    ))


# ------------------------------------------------------------
# V_k -- schema validity
# ------------------------------------------------------------

def _check_schema(record, spec, config, out, where="", context=None):
    """Required fields, field types, non-empty values, identifier shape."""
    prefix = f"{where}: " if where else ""

    for name, expected in spec["required"].items():
        if name not in record:
            _add(out, config, "V", "V.missing_field",
                 f"{prefix}required field '{name}' is missing.",
                 field=name, where=where)
            continue
        value = record[name]
        if not isinstance(value, expected):
            _add(out, config, "V", "V.field_wrong_type",
                 f"{prefix}field '{name}' must be {expected.__name__}, "
                 f"got {type(value).__name__}.",
                 field=name, expected=expected.__name__,
                 got=type(value).__name__, where=where)
            continue
        if expected is str and not value.strip():
            _add(out, config, "V", "V.field_empty",
                 f"{prefix}field '{name}' is empty.", field=name, where=where)

    citations = record.get("citations")
    if not isinstance(citations, list):
        return  # already reported above

    # A citation of a supplied non-publication record carries no PMID and is not
    # malformed; it is checked for resolution in _check_linkage instead.
    supplied_records = _packet_record_ids(context)
    pmids, malformed = _pmids_in_citation_field(citations, supplied_records)
    malformed = [entry for entry in malformed
                 if not _record_ids_in(entry, supplied_records)]
    for entry in malformed:
        _add(out, config, "V", "V.citation_malformed",
             f"{prefix}citation entry {entry!r} contains no PubMed identifier; "
             f"use the form 'PubMed:12345678'.",
             entry=entry, where=where)

    seen = set()
    for pmid in pmids:
        if not (_PMID_MIN_DIGITS <= len(pmid) <= _PMID_MAX_DIGITS):
            _add(out, config, "V", "V.identifier_out_of_bounds",
                 f"{prefix}'{pmid}' is not a valid PubMed identifier "
                 f"({_PMID_MIN_DIGITS}-{_PMID_MAX_DIGITS} digits).",
                 pmid=pmid, where=where)
        if pmid in seen:
            _add(out, config, "V", "V.citation_duplicated",
                 f"{prefix}PubMed:{pmid} is listed more than once in 'citations'.",
                 pmid=pmid, where=where)
        seen.add(pmid)


def _assessment_record_ids(record, supplied_records):
    """Assessment entries that name a supplied record rather than a publication."""
    entries = record.get("evidence_assessment")
    if not isinstance(entries, list):
        return set()
    found = set()
    for entry in entries:
        text = " ".join(f"{k}={v}" for k, v in entry.items()) \
            if isinstance(entry, dict) else str(entry)
        found.update(_record_ids_in(text, supplied_records))
    return found


def _assessment_entries(record, record_ids=()):
    """``(pmid, stance)`` pairs declared in ``evidence_assessment``.

    Returns ``(entries, malformed)``; ``malformed`` holds entries that are not a
    mapping or that carry no resolvable identifier. An entry whose ``pmid`` field
    names a supplied record assesses that record, not a publication, and is in
    neither list.
    """
    entries, malformed = [], []
    raw = record.get("evidence_assessment")
    if not isinstance(raw, list):
        return entries, malformed
    for item in raw:
        if not isinstance(item, dict):
            malformed.append(item)
            continue
        if record_ids and _record_ids_in(str(item.get("pmid", "")), record_ids):
            continue
        pmids = _CITATION_FIELD_PMID.findall(str(item.get("pmid", "")))
        if not pmids:
            malformed.append(item)
            continue
        entries.append((pmids[0], str(item.get("stance", "")).strip().lower()))
    return entries, malformed


def _check_assessment(record, config, out, where="", context=None):
    """V_k over the stance, certainty and gap fields."""
    prefix = f"{where}: " if where else ""

    # An entry that assesses a supplied record rather than a publication has no
    # PMID and is not malformed. Reported otherwise, the gate would demand a PMID
    # for evidence that has none, and every GO or STRING record assessed would
    # read as a schema error.
    supplied_records = _packet_record_ids(context)
    entries, malformed = _assessment_entries(record, supplied_records)
    if supplied_records:
        malformed = [item for item in malformed
                     if not _record_ids_in(
                         " ".join(f"{k}={v}" for k, v in item.items())
                         if isinstance(item, dict) else str(item),
                         supplied_records)]
    for item in malformed:
        _add(out, config, "V", "V.assessment_wrong_shape",
             f"{prefix}evidence_assessment entry {item!r} must be an object with "
             f"a 'pmid' and a 'stance'.", entry=str(item)[:120], where=where)

    for pmid, stance in entries:
        if stance not in STANCES:
            _add(out, config, "V", "V.invalid_stance",
                 f"{prefix}stance {stance!r} for PubMed:{pmid} is not one of "
                 f"{', '.join(STANCES)}.",
                 pmid=pmid, stance=stance, where=where)

    certainty = str(record.get("certainty", "")).strip().lower()
    if "certainty" in record and certainty not in CERTAINTY_LEVELS:
        _add(out, config, "V", "V.invalid_certainty",
             f"{prefix}certainty {record.get('certainty')!r} is not one of "
             f"{', '.join(CERTAINTY_LEVELS)}.",
             certainty=record.get("certainty"), where=where)

    gaps = record.get("gaps")
    if gaps is not None and isinstance(gaps, list):
        for entry in gaps:
            if not isinstance(entry, str) or not entry.strip():
                _add(out, config, "V", "V.assessment_wrong_shape",
                     f"{prefix}gaps entry {entry!r} must be a non-empty string.",
                     entry=str(entry)[:120], where=where)


# ------------------------------------------------------------
# L_k -- evidence linkage and coverage
# ------------------------------------------------------------

def _check_linkage(record, spec, context, config, out, where=""):
    """Declared citations, inline citations and the evidence packet must agree."""
    prefix = f"{where}: " if where else ""

    supplied_records = _packet_record_ids(context)
    declared, _ = _pmids_in_citation_field(record.get("citations"), supplied_records)
    declared_set = set(declared)

    prose = "\n\n".join(
        str(record.get(name, "")) for name in spec["prose_fields"])
    inline = _pmids_in_prose(_without_record_ids(prose, supplied_records))
    inline_set = set(inline)

    packet = _packet_pmids(context)

    # Every identifier used inline must also be declared, so the citation list
    # remains a faithful index of the claims it supports. A publication declared
    # by its record id (``E:pmid:N``) and written ``PMID:N`` in prose is one item.
    declared_by_record = {
        _record_alias_map(context).get(token.rstrip("."), token.rstrip("."))
        for token in _record_ids_in(
            " ".join(str(e) for e in (record.get("citations") or ())),
            supplied_records)}
    pmid_records = _pmid_record_map(context)
    for pmid in inline:
        if pmid in pmid_records and pmid_records[pmid] in declared_by_record:
            continue
        if pmid not in declared_set:
            _add(out, config, "L", "L.inline_citation_not_declared",
                 f"{prefix}PubMed:{pmid} is cited inline but missing from "
                 f"the 'citations' list.",
                 pmid=pmid, where=where)

    # Listed but cited by no sentence. A record cited as ``E:pmid:N`` and
    # declared as ``PubMed:N`` is one item, so both sides are read under the
    # names _canonical_citations gives them.
    by_pmid = _pmid_record_map(context)
    aliases = _record_alias_map(context)
    cited_inline = _canonical_citations(prose, context)
    for pmid in sorted(declared_set - inline_set):
        if by_pmid.get(pmid) in cited_inline:
            continue
        _add(out, config, "L", "L.declared_citation_unused",
             f"{prefix}PubMed:{pmid} is listed in 'citations' but never cited "
             f"inline; 'citations' must index the identifiers used inline.",
             pmid=pmid, where=where)
    if supplied_records:
        listed = {aliases.get(token.rstrip("."), token.rstrip("."))
                  for token in _record_ids_in(
                      " ".join(str(e) for e in (record.get("citations") or ())),
                      supplied_records)}
        for identifier in sorted(listed - cited_inline):
            if identifier not in supplied_records:
                continue  # unresolvable: L.record_citation_not_in_packet says so
            pmid = next((p for p, r in by_pmid.items() if r == identifier), "")
            if pmid and pmid in inline_set:
                continue
            _add(out, config, "L", "L.declared_citation_unused",
                 f"{prefix}{identifier} is listed in 'citations' but no sentence "
                 f"cites it; cite it right after the statement it supports.",
                 record_id=identifier, where=where)

    # Every declared identifier must resolve against the supplied packet.
    if packet is None:
        _add(out, config, "gate", "gate.context_incomplete",
             f"{prefix}no evidence packet supplied; citation resolution "
             f"(L) could not be evaluated.", where=where)
    else:
        for pmid in declared:
            if pmid not in packet:
                _add(out, config, "L", "L.citation_not_in_packet",
                     f"{prefix}PubMed:{pmid} is cited but was not among the "
                     f"supplied publications. Cite only supplied identifiers.",
                     pmid=pmid, where=where)
        # The same resolution rule for records that are not publications.
        declared_records = []
        if supplied_records:
            declared_records = _record_ids_in(
                " ".join(str(e) for e in (record.get("citations") or ())),
                supplied_records)
            for identifier in declared_records:
                # The id pattern admits '.', so "E:ppi:LPL." ending a sentence
                # read as an id nobody supplied.
                if identifier.rstrip(".") not in supplied_records:
                    _add(out, config, "L", "L.record_citation_not_in_packet",
                         f"{prefix}{identifier} is cited but was not among the "
                         f"supplied records. Cite only supplied identifiers.",
                         record_id=identifier, where=where)

        # Citing nothing is only admissible when the artifact explicitly reports
        # that the supplied evidence does not settle the question. Anywhere else
        # it means the retrieved packet was ignored. A packet of typed records is
        # used as much by citing a STRING partner as by citing a publication.
        declares_unresolved = record.get("resolved") is False
        if (packet and not declared_set and not declared_records
                and not declares_unresolved):
            declaring = _declaring_gap(record, context, where)
            if declaring:
                _add(out, config, "L", "L.gap_declared",
                     f"{prefix}none of the {len(packet)} supplied publications is "
                     f"cited; the gap {declaring[:120]!r} declares what they leave "
                     f"open.", packet_size=len(packet), held=len(packet), cited=0,
                     gap=declaring[:200], where=where)
            else:
                spec = _gap_checks(context)
                subjects = _gap_subjects(spec, where) if spec is not None else []
                exit_hint = ("" if spec is None else
                             " If they do not bear on it, cite none and list in "
                             "'gaps' what they leave open, naming "
                             f"{subjects[0] if subjects else 'its subject'}.")
                _add(out, config, "L", "L.packet_unused",
                     f"{prefix}{len(packet)} publications were supplied but none "
                     f"were cited; support each claim with the supplied evidence."
                     f"{exit_hint}",
                     packet_size=len(packet), held=len(packet), cited=0, where=where)

    # Every cited publication must carry a stance, and every stance must belong
    # to a publication the artifact actually cites -- otherwise a contradicting
    # finding can be recorded against nothing, or a citation can slip through
    # without ever being judged.
    if "evidence_assessment" in record:
        assessment_entries, _malformed = _assessment_entries(record, supplied_records)
        assessed = {pmid for pmid, _stance in assessment_entries}
        for pmid in sorted(declared_set - assessed):
            _add(out, config, "L", "L.assessment_missing",
                 f"{prefix}PubMed:{pmid} is cited but has no evidence_assessment "
                 f"entry; state whether it supports, contradicts or qualifies "
                 f"the statement.", pmid=pmid, where=where)
        for pmid in sorted(assessed - declared_set):
            _add(out, config, "L", "L.assessment_unresolvable",
                 f"{prefix}evidence_assessment refers to PubMed:{pmid}, which "
                 f"the artifact does not cite.", pmid=pmid, where=where)

    if not (context or {}).get("request"):
        _add(out, config, "L", "L.request_missing",
             f"{prefix}no structured request was recorded for this artifact, "
             f"so it cannot be traced back to the evidence request that "
             f"produced it.", where=where)

    # Coverage: an evidence-bearing paragraph without any citation is a claim
    # detached from its source.
    for paragraph in _narrative_paragraphs(prose, config.min_paragraph_words):
        if (not _pmids_in_prose(paragraph)
                and not _record_ids_in(paragraph, supplied_records)):
            _add(out, config, "L", "L.paragraph_without_citation",
                 f"{prefix}a narrative paragraph carries no inline citation: "
                 f"{paragraph[:120]!r}...",
                 excerpt=paragraph[:200], where=where)


# ------------------------------------------------------------
# C_k -- state consistency
# ------------------------------------------------------------

def _check_consistency(record, spec, context, config, out, where=""):
    """No unsupported identifiers, and qualifications are preserved."""
    prefix = f"{where}: " if where else ""

    prose = "\n\n".join(
        str(record.get(name, "")) for name in spec["prose_fields"])
    packet = _packet_pmids(context)

    # An identifier appearing in prose but absent from the packet is an
    # invented citation, whether or not it was declared.
    if packet is not None:
        for pmid in _pmids_in_prose(
                _without_record_ids(prose, _packet_record_ids(context))):
            if pmid not in packet:
                _add(out, config, "C", "C.unsupported_pmid_in_prose",
                     f"{prefix}PubMed:{pmid} appears in the narrative but was "
                     f"not supplied as evidence; it must be removed.",
                     pmid=pmid, where=where)

    # A call that declares its supplied pairs is held to the sentence-level form
    # of this check instead (C.relation_not_backed, in _check_statements).
    if _supplied_pairs(context) is None:
        _check_relation_claims(REASONING, prose, context, config, out)

    supplied_records = _packet_record_ids(context)
    for identifier in _record_ids_in(prose, supplied_records):
        if identifier.rstrip(".") not in supplied_records:
            _add(out, config, "C", "C.unsupported_record_in_prose",
                 f"{prefix}{identifier} appears in the narrative but was not "
                 f"supplied as evidence; it must be removed.",
                 record_id=identifier, where=where)

    # A contradicting publication must be reflected in the stated certainty
    # rather than averaged away by unsupported aggregation.
    entries, _ = _assessment_entries(record, supplied_records)
    if any(stance == STANCE_CONTRADICTS for _, stance in entries):
        if str(record.get("certainty", "")).strip().lower() == "high":
            _add(out, config, "C", "C.certainty_ignores_contradiction",
                 f"{prefix}a cited publication is marked as contradicting the "
                 f"statement, so certainty cannot be 'high'.", where=where)

    # Interaction evidence: a functional association must not be restated as a
    # direct physical interaction unless the supplied edge evidence says so.
    ppi_summary = (context or {}).get("ppi_summary")
    if isinstance(ppi_summary, dict):
        _check_interaction_qualification(prose, ppi_summary, config, out, prefix, where)


# ------------------------------------------------------------
# Gaps -- the questions an artifact declares open
# ------------------------------------------------------------

def _gap_checks(context):
    """What the caller declares an artifact's gaps are held to, or None.

    ``{"subject_names": [...], "open_gaps": [{"id", "description"}],
    "entity_vocabulary": [...], "state_entities": [...]}``. A gap is the one
    thing a Reasoning agent writes that drives the next search, and before this
    nothing read it: a gap could name nothing, contradict its own artifact's
    ``resolved`` or ``certainty``, or send the next round after a protein the
    state does not hold. Opt-in, like ``record_anchors``: what names a subject
    and what the state holds are known to the caller, and a caller that
    declares nothing is judged exactly as before.
    """
    spec = (context or {}).get("gap_checks")
    return spec if isinstance(spec, dict) else None


def _gap_entries(record):
    gaps = record.get("gaps") if isinstance(record, dict) else None
    if not isinstance(gaps, list):
        return []
    return [g.strip() for g in gaps if isinstance(g, str) and g.strip()]


def _gap_subjects(spec, where=""):
    """What an artifact is about: its entity when it is one entry of a map, else
    what the caller declares (a pathway's name and id, a gap's protein)."""
    if where:
        return [str(where)]
    return [str(n).strip() for n in (spec or {}).get("subject_names") or ()
            if str(n).strip()]


def _names_any(text, names):
    return any(_mentions(text, name) for name in names)


def _declaring_gap(record, context, where=""):
    """The first gap naming the artifact's subject, which declares its packet
    open rather than ignored; "" when there is none or nothing to name."""
    spec = _gap_checks(context)
    if spec is None:
        return ""
    subjects = _gap_subjects(spec, where)
    if not subjects:
        return ""
    return next((g for g in _gap_entries(record) if _names_any(g, subjects)), "")


def _check_gaps(record, spec, context, config, out, where=""):
    """An artifact's gaps against its own ``resolved`` and ``certainty``, and
    against what the state holds. Lexical: a gap names its subject by the
    subject's name, and whether the question it asks is a real one is not read.
    """
    checks = _gap_checks(context)
    if checks is None or not isinstance(record, dict):
        return
    prefix = f"{where}: " if where else ""
    gaps = _gap_entries(record)
    subjects = _gap_subjects(checks, where)
    about = [g for g in gaps if _names_any(g, subjects)] if subjects else list(gaps)
    named_subject = subjects[0] if subjects else "its subject"

    if record.get("resolved") is True:
        if about:
            _add(out, config, "C", "C.resolved_with_open_gap",
                 f"{prefix}'resolved' is true, yet the gap {about[0][:120]!r} declares "
                 f"a question about {named_subject} open. Set 'resolved' to false, or "
                 f"remove the gap if the resolution answers it.",
                 gap=about[0][:200], where=where)
        prose = "\n\n".join(str(record.get(name, "")) for name in spec["prose_fields"])
        packet = _packet_pmids(context) or set()
        supplied = _packet_record_ids(context)
        cited = {c for c in _canonical_citations(prose, context)
                 if c in supplied
                 or (c.startswith("PubMed:") and c.split(":", 1)[1] in packet)}
        if not cited:
            _add(out, config, "C", "C.resolved_without_evidence",
                 f"{prefix}'resolved' is true, but no sentence cites a supplied "
                 f"item. A question is resolved by the evidence retrieved for it; "
                 f"without a citation set 'resolved' to false.", where=where)

    if str(record.get("certainty", "")).strip().lower() == "high":
        if about:
            _add(out, config, "C", "C.certainty_ignores_gap",
                 f"{prefix}certainty is 'high' while the gap {about[0][:120]!r} "
                 f"declares a question about {named_subject} open; lower it to "
                 f"'moderate' or 'low'.", gap=about[0][:200], where=where)
        if subjects:
            held_open = [g for g in checks.get("open_gaps") or ()
                         if isinstance(g, dict)
                         and _names_any(str(g.get("description", "")), subjects)]
            if held_open:
                _add(out, config, "C", "C.certainty_ignores_open_gap",
                     f"{prefix}certainty is 'high' while the state holds "
                     f"{len(held_open)} open gap(s) about {named_subject}, e.g. "
                     f"{str(held_open[0].get('description', ''))[:120]!r}.",
                     gap_ids=[str(g.get("id", "")) for g in held_open[:10]],
                     where=where)

    vocabulary = checks.get("entity_vocabulary")
    if vocabulary and gaps:
        vocabulary = vocabulary if isinstance(vocabulary, (set, frozenset)) else set(
            map(str, vocabulary))
        held = set(map(str, checks.get("state_entities") or ()))
        for gap in gaps:
            words = set(re.findall(r"[A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?", gap))
            outside = sorted(w for w in words if w in vocabulary and w not in held)
            if outside:
                _add(out, config, "C", "C.gap_entity_outside_state",
                     f"{prefix}the gap {gap[:120]!r} names {', '.join(outside[:5])}, "
                     f"which the evidence state does not hold; ask about the "
                     f"proteins this analysis is about.",
                     entities=outside[:10], gap=gap[:200], where=where)


# A sentence saying that what it cites does not bear on the question. "Does not
# establish" is left out: "the association does not establish direct binding"
# qualifies the record it cites, which is what a citation may do.
_DISCLAIMER = re.compile(
    r"\b(?:do|does|did)\s+not\s+(?:directly\s+|specifically\s+)?"
    r"(?:address|relate|bear|pertain|concern|inform|speak)\b"
    r"|\bnot\s+(?:directly\s+|specifically\s+)?(?:relevant|related|pertinent)\s+to\b"
    r"|\bunrelated\s+to\b|\bno\s+(?:direct\s+)?(?:bearing|relevance)\s+(?:on|to)\b",
    re.IGNORECASE)

# A set_aside reason resting on rank among the supplied records. "Associated
# with" is not in the second half: "higher levels associated with lower risk"
# is a cohort record's content, not a rank.
_RANK_REASON = re.compile(
    r"\b(?:lower|weaker|lesser|less|smaller|below|not\s+as)\b[^.;]{0,40}"
    r"\b(?:scor\w*|confiden\w*|strong\w*|strength|threshold|cut-?off|rank\w*)"
    r"|\b(?:scor\w*|confiden\w*)\b[^.;]{0,30}\b(?:lower|weaker|below|less)\b"
    r"|\bnot\s+(?:the\s+)?(?:highest|strongest|top)\b"
    r"|\bdo(?:es)?\s+not\s+(?:meet|reach|pass)\b[^.;]{0,30}"
    r"\b(?:threshold|cut-?off|high[- ]confidence)",
    re.IGNORECASE)

# A question that itself asks for a rank may be answered by one.
_RANK_QUESTION = re.compile(r"\b(?:highest|strongest|top|most|best|leading|"
                            r"weakest|lowest|rank\w*)\b", re.IGNORECASE)


def _question_text(context):
    request = (context or {}).get("request")
    question = request.get("question") if isinstance(request, dict) else request
    return question if isinstance(question, str) else ""


# --- the v3 accounting contract --------------------------------------------
# Declared by the caller (``accounting_contract: "v3"``, with ``subject``, the
# protein asked about), like ``record_anchors``. The artifact says what its
# question asks for; citing is the default; a set_aside entry carries one of
# three grounds, each checked against the record it covers, never against what
# a scorer requires.
QUESTION_KINDS = ("partners", "cohort", "function", "integration", "other")
SET_ASIDE_GROUNDS = ("type", "other_protein", "duplicate", "unrelated")
# The record types each kind of question asks for: none of them is set aside on
# the "type" ground.
_KIND_TYPES = {"partners": {"ppi"}, "cohort": {"disease_association"},
               "function": {"protein_function", "literature"},
               "integration": {"ppi", "protein_function", "literature"},
               "other": set()}
# Words a "type" reason uses to state each record type.
_TYPE_WORDS = {"ppi": ("string",),
               "protein_function": ("function statement", "gene ontology", "annotation"),
               "pathway": ("reactome", "pathway"),
               "literature": ("publication", "paper", "pmid", "pubmed"),
               "disease_association": ("cohort", "biobank", "disease association",
                                       "uniprot disease")}
_STRING_TEXT = re.compile(r"([A-Za-z0-9_.\-/]+) is associated with ([A-Za-z0-9_.\-/]+) "
                          r"in STRING \(combined score ([0-9]*\.?[0-9]+)\)")


def _contract(context):
    return (context or {}).get("accounting_contract") == "v3"


def _packet_records(context):
    """``{record id: (type, text)}`` as the packet handed them to the call."""
    packet = (context or {}).get("packet")
    out = {}
    if isinstance(packet, (list, tuple)):
        for item in packet:
            if isinstance(item, dict) and item.get("id"):
                out[str(item["id"])] = (str(item.get("Source") or ""),
                                        str(item.get("Title") or ""))
    return out


def _string_edge(text):
    """``(a, b, score)`` from a STRING record's text, or None."""
    match = _STRING_TEXT.search(text or "")
    return (match.group(1), match.group(2), float(match.group(3))) if match else None


def _rests_on(kind, identifier, rtype, text, subject):
    """Whether the declared kind of question rests on this record: it is cited,
    or set aside only as another protein's or as a duplicate. Narrower than the
    types the kind asks for -- a function question rests on its function
    statements, not on each of 40 annotations and papers, which is what made
    the pilot's function answers cite everything or nothing."""
    own_edge = rtype == "ppi" and bool(subject) and _mentions(text, subject)
    statement = identifier.startswith("E:fn:")
    return {"partners": own_edge, "cohort": rtype == "disease_association",
            "function": statement, "integration": own_edge or statement}.get(kind, False)


# ``E:fn:N`` numbers a function statement by its place in the protein's entry and
# names nothing; every other record id carries the record's own identifier (a GO
# term, a Reactome pathway, a PMID, a STRING partner).
_POSITIONAL_ID = re.compile(r"^(E:fn):\d+$")


def _same_record(a, b, records, anchors):
    """Whether two supplied items are one record handed twice: the same
    identifier, the same type and word for word the same text.

    Sharing a publication is not that. A function statement, a GO annotation and
    a Reactome pathway that UniProt cites one paper for state three findings. On
    BioInsight-3k-all the "duplicate" ground, accepted whenever its reason named
    any other record, let gpt-4o set aside every paper behind a statement it
    cited ("repeats E:fn:0"), a GO term for a neighbouring term, and EPHA3's
    STRING edge for EPHA4's, and the scorer then found the paper uncited. Two
    records with different GO terms, pathways, partners or PMIDs are never one
    record, whatever their words (ACE2's two Reactome pathways both read
    "Attachment and Entry"). Only a statement's position number is not an
    identifier: PENK's E:fn:0 and E:fn:1 are one statement listed twice.
    """
    if a == b or a not in records or b not in records:
        return False
    if (_POSITIONAL_ID.sub(r"\1", a) != _POSITIONAL_ID.sub(r"\1", b)
            or records[a][0] != records[b][0]):
        return False

    def words(text):
        return " ".join(str(text or "").lower().split())

    if words(records[a][1]) != words(records[b][1]):
        return False
    # The packet's text is cut at 200 characters; a statement's anchor quotes it
    # whole, so two statements that part after 200 characters are two.
    quote = [(anchors or {}).get(i, {}).get("quote", "") for i in (a, b)]
    return words(quote[0]) == words(quote[1])


def _ground_problem(ground, reason, identifier, kind, records, subject, inline, context,
                    aside=frozenset(), names_it=None, anchors=None):
    """Why a set_aside ground is untrue of its record, or None.

    ``aside`` holds the records set aside on a ground of their own, i.e. not as
    a duplicate."""
    rtype, text = records.get(identifier, ("", ""))
    if ground not in SET_ASIDE_GROUNDS:
        return (f"has no ground; give one of {', '.join(SET_ASIDE_GROUNDS)}")
    # A paper is cited beside each record it is a reference for. Once the answer
    # cites one of them, the paper is in use and no ground sets it aside: not
    # "duplicate", nor "unrelated", which a "repeats E:fn:0" reason would
    # otherwise become under the same loss.
    backed = sorted(set(((anchors or {}).get(identifier) or {}).get("backs") or ())
                    & set(inline))
    if backed:
        return (f"is a reference for {', '.join(backed[:3])}, which this answer cites; "
                f"cite it beside {backed[0]}. A paper is cited for each finding it "
                f"backs, not set aside because another record already carries it")
    if ground == "unrelated":
        if _rests_on(kind, identifier, rtype, text, subject):
            return (f"is a record a '{kind}' question rests on; cite it, or set it "
                    f"aside as other_protein, or as duplicate if it is word for word "
                    f"another record")
        if names_it is not None and not names_it(identifier):
            return "is not named by the reason: say its term or what it states"
        return None
    if ground == "type":
        if rtype in _KIND_TYPES.get(kind, set()):
            return (f"is a {rtype} record, a type a '{kind}' question asks for; cite "
                    f"it, or give the ground 'unrelated' with its term"
                    if not _rests_on(kind, identifier, rtype, text, subject) else
                    f"is a {rtype} record, a type a '{kind}' question rests on; cite "
                    f"it, or set it aside as other_protein, or as duplicate if it is "
                    f"word for word another record")
        # The type label the record was listed under ("(ppi)") states it as
        # plainly as a description does; the pilot's reasons used the label.
        words = _TYPE_WORDS.get(rtype, ()) + (rtype, rtype.replace("_", " "))
        if rtype and not any(w in reason.lower() for w in words):
            return f"is a {rtype} record and the reason does not say so"
        return None
    if ground == "other_protein":
        if subject and _mentions(text, subject):
            return f"names {subject}, the protein asked about"
        return None
    # A duplicate is a record handed twice (``_same_record``). The copy goes with
    # the record it repeats, which is cited or set aside on a ground of its own:
    # two copies set aside as each other's would account for neither.
    repeated = _canonical_citations(reason, context) - {identifier}
    copies = sorted(o for o in repeated if _same_record(identifier, o, records, anchors))
    if not copies:
        if not repeated:
            return "does not name the record it is a copy of"
        return (f"is not a copy of {', '.join(sorted(repeated)[:3])}: a duplicate is "
                f"one record handed twice, word for word. Records that share a paper "
                f"or a topic each state their own finding; cite it in the sentence it "
                f"supports, or give the ground that is true of it")
    if not set(copies) & (set(inline) | set(aside)):
        return (f"is a copy of {copies[0]}, which is neither cited nor set aside on a "
                f"ground of its own")
    return None


def _check_accounting(record, spec, context, config, out, where=""):
    """Every packet item is either cited or set aside with a reason.

    ``L.packet_unused`` sees an artifact that ignored its whole packet. One that
    cited three publications and passed over the STRING partner the question was
    about raised nothing, and that partial use was the commoner failure on
    BioInsight-1k. Asking for a decision on every item makes the passed-over
    ones visible without the gate knowing which of them matter: an item may be
    set aside, it may not be silently skipped.

    Opt-in through ``account_for_packet``: the pipeline's packets are retrieval
    results for one gap, never meant to be read item by item, and keep the gate
    they were run under.
    """
    if not (context or {}).get("account_for_packet"):
        return
    items = _packet_items(context)
    if not items:
        return
    prefix = f"{where}: " if where else ""
    supplied = _packet_record_ids(context)
    aliases = _record_alias_map(context)

    def named(text):
        return {aliases.get(token.rstrip("."), token.rstrip("."))
                for token in _record_ids_in(text, supplied)}

    prose = "\n\n".join(str(record.get(name, "")) for name in spec["prose_fields"])
    citations = record.get("citations") or []
    if isinstance(citations, str):
        citations = [citations]
    cited = named(" ".join(str(c) for c in citations) + "\n" + prose)
    cited_pmids = (set(_pmids_in_citation_field(citations, supplied)[0])
                   | set(_pmids_in_prose(prose)))

    known = {identifier for identifier, _pmid in items}
    by_pmid = _pmid_record_map(context)
    anchors = _record_anchors(context)
    topic = _question_stems(context)
    ranked_question = bool(_RANK_QUESTION.search(_question_text(context)))
    contract = _contract(context)
    kind = record.get("question_kind") if contract else None
    kind = kind if kind in QUESTION_KINDS else "other"
    records = _packet_records(context) if contract else {}
    subject = str((context or {}).get("subject") or "") if contract else ""
    inline = named(prose) if contract else set()
    # What is set aside on a ground of its own: what a duplicate may go with.
    aside_own = set()
    if contract:
        for entry in record.get("set_aside") or []:
            if (isinstance(entry, dict) and isinstance(entry.get("ids"), list)
                    and str(entry.get("ground") or "").strip().lower() != "duplicate"):
                for raw in entry["ids"]:
                    aside_own |= named(str(raw))

    # With set_aside to put it in, a record cited only to say it does not bear on
    # the question is a citation the sentence does not make.
    number = 0
    for paragraph in _paragraph_statements(prose):
        for sentence in paragraph:
            number += 1
            bare = _without_record_ids(sentence, supplied)
            if not _DISCLAIMER.search(bare):
                continue
            for identifier in sorted(_canonical_citations(sentence, context) & known):
                _add(out, config, "C", "C.citation_in_disclaimer",
                     f"{prefix}sentence {number} cites {identifier} while saying it "
                     f"does not bear on the question; a citation says the record "
                     f"bears on its sentence. Put {identifier} in 'set_aside' with "
                     f"what it is, and write no sentence about it.",
                     record_id=identifier, sentence=number,
                     excerpt=sentence[:200], where=where)

    aside, aside_pmids = set(), set()
    entries = record.get("set_aside") or []
    if not isinstance(entries, list):
        entries = [entries]
    for position, entry in enumerate(entries, 1):
        well_formed = (isinstance(entry, dict)
                       and isinstance(entry.get("reason"), str)
                       and entry["reason"].strip()
                       and isinstance(entry.get("ids"), list) and entry["ids"])
        if not well_formed:
            _add(out, config, "V", "V.set_aside_wrong_shape",
                 f"{prefix}set_aside entry {position} must be an object "
                 f"{{\"reason\": \"...\", \"ids\": [...]}} with a reason and at "
                 f"least one id.", entry=str(entry)[:120], where=where)
            # Still read what it names, so that one malformed entry is one
            # finding rather than one unaccounted item per id inside it.
            text = (" ".join(f"{k}={v}" for k, v in entry.items())
                    if isinstance(entry, dict) else str(entry))
            found = named(text)
            aside |= found
            if not found:
                aside_pmids.update(_CITATION_FIELD_PMID.findall(text))
            continue

        # Ids are read from ``ids`` only. Read from the whole entry, a reason
        # comparing one record with another ("duplicates E:fn:0") set aside the
        # record it named.
        reason = entry["reason"]
        reason_text = _without_record_ids(reason, supplied)
        reason_cites = _canonical_citations(reason, context)
        described = _described_ids(reason, context, topic)
        if not ranked_question and _RANK_REASON.search(reason_text):
            _add(out, config, "L", "L.set_aside_by_rank",
                 f"{prefix}set_aside entry {position} ({reason[:80]!r}) sets "
                 f"records aside for ranking below another supplied record. A "
                 f"weaker association is still one the question may ask for: cite "
                 f"each of {', '.join(str(i) for i in entry['ids'][:6])} where it "
                 f"bears on a statement, or set it aside for what it is about.",
                 entry=position, reason=reason[:200], where=where)
        ground = str(entry.get("ground") or "").strip().lower() if contract else ""
        wrong_ground = []
        for raw in entry["ids"]:
            found = {i for i in named(str(raw)) if i in known}
            if not found:
                found = {by_pmid[p] for p in _CITATION_FIELD_PMID.findall(str(raw))
                         if p in by_pmid}
            if not found:
                _add(out, config, "L", "L.set_aside_item_not_in_packet",
                     f"{prefix}set_aside lists {str(raw)[:60]!r}, which names no "
                     f"supplied item.", entry=str(raw)[:120], where=where)
                continue
            aside |= found
            for identifier in sorted(found):
                if contract:
                    # Under the contract a reason is judged by its ground, which is
                    # checked against the record; the naming demand survives only
                    # in the "unrelated" ground, where nothing else can be checked.
                    def names_it(i, reason_text=reason_text, reason_cites=reason_cites,
                                 described=described):
                        anchor = anchors.get(i)
                        if anchor is None or not (anchor["names"] or anchor["backs"]
                                                  or anchor["quote"]):
                            return True
                        return _reason_names_record(reason_text, i, anchor,
                                                    reason_cites, described, topic)
                    problem = _ground_problem(ground, reason, identifier, kind, records,
                                              subject, inline, context, aside_own,
                                              names_it, anchors)
                    if problem:
                        wrong_ground.append((identifier, problem))
                    continue
                anchor = anchors.get(identifier)
                if anchor is None or not (anchor["names"] or anchor["backs"]
                                          or anchor["quote"]):
                    continue  # nothing to name it by, so nothing to demand
                if _reason_names_record(reason_text, identifier, anchor,
                                        reason_cites, described, topic):
                    continue
                _add(out, config, "L", "L.set_aside_reason_unspecific",
                     f"{prefix}{identifier} is set aside for {reason[:80]!r}, "
                     f"which names nothing of it; say what it is and why that "
                     f"does not bear on the question.",
                     record_id=identifier, hint=_anchor_hint(anchor),
                     reason=reason[:200], where=where)
        if wrong_ground:
            listed = "; ".join(f"{i} {p}" for i, p in wrong_ground[:8])
            _add(out, config, "L", "L.set_aside_ground_invalid",
                 f"{prefix}set_aside entry {position} (ground {ground or 'none'!r}, "
                 f"{reason[:70]!r}): {listed}.",
                 entry=position, record_ids=[i for i, _p in wrong_ground],
                 ground=ground, where=where)

    # With ``gap_checks``, a gap naming an item's id declares it open, as a
    # set_aside entry would; held to the same rule, it must also say what the
    # item is.
    gap_for = {}
    if _gap_checks(context) is not None:
        for gap in _gap_entries(record):
            ids = {i for i in named(gap) if i in known}
            ids |= {by_pmid[p] for p in _CITATION_FIELD_PMID.findall(
                _without_record_ids(gap, supplied)) if p in by_pmid}
            gap_text = _without_record_ids(gap, supplied)
            gap_cites = _canonical_citations(gap, context)
            described = _described_ids(gap, context, topic)
            for identifier in ids:
                anchor = anchors.get(identifier)
                specific = (anchor is None
                            or not (anchor["names"] or anchor["backs"] or anchor["quote"])
                            or _reason_names_record(gap_text, identifier, anchor,
                                                    gap_cites, described, topic))
                if identifier not in gap_for or specific:
                    gap_for[identifier] = (gap, specific)

    for identifier, pmid in items:
        is_cited = identifier in cited or bool(pmid and pmid in cited_pmids)
        is_aside = identifier in aside or bool(pmid and pmid in aside_pmids)
        if is_cited and is_aside:
            _add(out, config, "C", "C.set_aside_item_cited",
                 f"{prefix}{identifier} is cited and also listed in 'set_aside'; "
                 f"an item is either cited or set aside.",
                 record_id=identifier, where=where)
        elif not (is_cited or is_aside) and identifier in gap_for:
            gap, specific = gap_for[identifier]
            if specific:
                _add(out, config, "L", "L.gap_declared",
                     f"{prefix}{identifier} is neither cited nor set aside; the gap "
                     f"{gap[:120]!r} declares what it leaves open.",
                     record_id=identifier, gap=gap[:200], where=where)
            else:
                _add(out, config, "L", "L.gap_unspecific",
                     f"{prefix}the gap {gap[:80]!r} names {identifier} and nothing "
                     f"of it; say what it is and what it leaves open.",
                     record_id=identifier, hint=_anchor_hint(anchors[identifier]),
                     gap=gap[:200], where=where)
        elif not (is_cited or is_aside):
            _add(out, config, "L", "L.packet_item_unaccounted",
                 f"{prefix}{identifier} was supplied but is neither cited nor "
                 f"listed in 'set_aside'; cite it where it bears on a statement, "
                 f"or set it aside with the reason it does not.",
                 record_id=identifier, where=where)


def _check_contract(record, spec, context, config, out, where=""):
    """The v3 contract's own fields: ``question_kind``, and ``edges``.

    Every supplied STRING record is listed once in ``edges`` with the partner and
    the combined score its text gives, and a decision the prose and set_aside
    carry out. A set-aside partner is then a line of a list, not a gap a reader
    has to find: on BioInsight-3k-all the gated arm kept STRAP and dropped AZIN1,
    AZIN2 and ODC1 under one reason.
    """
    if not _contract(context):
        return
    prefix = f"{where}: " if where else ""
    if record.get("question_kind") not in QUESTION_KINDS:
        _add(out, config, "V", "V.contract_field_invalid",
             f"{prefix}'question_kind' must be one of {', '.join(QUESTION_KINDS)}; "
             f"got {str(record.get('question_kind'))[:40]!r}.",
             field="question_kind", where=where)
    edges_supplied = {identifier: _string_edge(text)
                      for identifier, (rtype, text) in _packet_records(context).items()
                      if rtype == "ppi"}
    edges_supplied = {i: e for i, e in edges_supplied.items() if e}
    if not edges_supplied:
        return
    edges = record.get("edges")
    if not isinstance(edges, list) or not all(isinstance(e, dict) for e in edges):
        _add(out, config, "V", "V.contract_field_invalid",
             f"{prefix}'edges' must list every supplied STRING record as "
             f"{{\"id\", \"partner\", \"score\", \"decision\"}}.",
             field="edges", where=where)
        return
    supplied = _packet_record_ids(context)
    aliases = _record_alias_map(context)
    prose = "\n\n".join(str(record.get(name, "")) for name in spec["prose_fields"])
    inline = {aliases.get(t.rstrip("."), t.rstrip(".")) for t in _record_ids_in(prose, supplied)}
    aside = set()
    for entry in record.get("set_aside") or []:
        if isinstance(entry, dict) and isinstance(entry.get("ids"), list):
            for raw in entry["ids"]:
                aside |= {aliases.get(t.rstrip("."), t.rstrip("."))
                          for t in _record_ids_in(str(raw), supplied)}
    seen = collections.Counter()
    for entry in edges:
        raw = str(entry.get("id") or "").strip().strip("[]")
        identifier = aliases.get(raw, raw)
        if identifier not in edges_supplied:
            _add(out, config, "C", "C.edge_misreported",
                 f"{prefix}'edges' lists {raw[:40]!r}, which is not a supplied STRING "
                 f"record.", record_id=raw, where=where)
            continue
        seen[identifier] += 1
        a, b, score = edges_supplied[identifier]
        partner = str(entry.get("partner") or "").strip()
        try:
            stated = float(entry.get("score"))
        except (TypeError, ValueError):
            stated = None
        if partner not in (a, b) or stated is None or abs(stated - score) > 0.0005:
            _add(out, config, "C", "C.edge_misreported",
                 f"{prefix}'edges' gives {identifier} as {partner or '?'} at "
                 f"{entry.get('score')!r}; its record reads {a} and {b} at {score:.3f}.",
                 record_id=identifier, where=where)
        decision = str(entry.get("decision") or "").strip().lower()
        carried = ((decision == "cite" and identifier in inline and identifier not in aside)
                   or (decision == "set_aside" and identifier in aside
                       and identifier not in inline))
        if not carried:
            _add(out, config, "C", "C.edge_decision_inconsistent",
                 f"{prefix}'edges' says {decision or 'nothing'!r} for {identifier}, which "
                 f"{'a sentence cites' if identifier in inline else 'no sentence cites'}"
                 f"{' and set_aside lists' if identifier in aside else ''}.",
                 record_id=identifier, where=where)
    for identifier in sorted(edges_supplied):
        if seen[identifier] != 1:
            _add(out, config, "L", "L.edges_unlisted",
                 f"{prefix}{identifier} is listed {seen[identifier]} times in 'edges'; "
                 f"list every supplied STRING record once.",
                 record_id=identifier, where=where)


def _check_statements(record, spec, context, config, out, where="", pronoun_hint=False):
    """What a paragraph names, a supplied record backs, and it is cited there.

    The identifier checks see that every citation resolves; they cannot see a
    paragraph that names six STRING partners and cites none of them, the records
    sitting in the ``citations`` list or in ``set_aside``. On BioInsight-3k that
    was the gated arm's commonest shape -- 623 partner mentions with no citation
    of the partner's record in 104 of 200 answers -- and every identifier check
    passed it. Three checks, each against what the call itself was handed:

    * ``L.named_record_not_cited``: a paragraph names what a supplied record is
      about (all tokens of one of its ``named_by`` sets) and cites the record in
      none of its sentences. Paragraph, not sentence: "SNAP25 and STX1A are
      SNAREs" after a sentence that cited both is not an omission, and forcing an
      association record onto it would cite the record for a claim it does not
      make.
    * ``C.citation_not_anchored``: a sentence cites a record and names nothing it
      is about, and cites no record it is a reference for. Without this the check
      above is cleared by one sentence citing every id.
    * ``C.relation_not_backed``: with ``supplied_pairs``, a mechanism verb between
      two symbols, in a sentence that cites nothing supplied and names no pair
      the call was given. A pair backed only by an edge with no physical channel
      cannot carry a binding verb (``C.unqualified_physical_binding``).

    None of this reads whether a record *supports* its sentence -- a swapped or
    reversed claim under the right citation passes, as before -- or anything the
    call was not given.
    """
    anchors = _record_anchors(context)
    pairs = _supplied_pairs(context)
    if not anchors and pairs is None:
        return
    prefix = f"{where}: " if where else ""
    supplied = _packet_record_ids(context)
    prose = "\n\n".join(str(record.get(name, "")) for name in spec["prose_fields"])

    number = 0
    for paragraph in _paragraph_statements(prose):
        cited_by = []
        for sentence in paragraph:
            number += 1
            cited_by.append((number, sentence, _canonical_citations(sentence, context),
                             _without_record_ids(sentence, supplied)))
        paragraph_cites = set().union(*(cited for _n, _s, cited, _b in cited_by))

        if anchors:
            reported = set()
            for n, sentence, cited, bare in cited_by:
                if sentence.lstrip().startswith(("|", "#")):
                    continue
                for identifier, anchor in anchors.items():
                    if identifier in paragraph_cites or identifier in reported:
                        continue
                    group = next((g for g in anchor["named_by"]
                                  if all(_mentions(bare, token) for token in g)), None)
                    if group is None:
                        continue
                    reported.add(identifier)
                    _add(out, config, "L", "L.named_record_not_cited",
                         f"{prefix}sentence {n} names {', '.join(group)} but its "
                         f"paragraph does not cite {identifier}, the supplied "
                         f"record about it.",
                         record_id=identifier, names=list(group), sentence=n,
                         excerpt=sentence[:200], where=where)
                for identifier in sorted(cited):
                    anchor = anchors.get(identifier)
                    if anchor is None or not (anchor["names"] or anchor["backs"]):
                        continue
                    if _names_record(bare, anchor, cited):
                        continue
                    lead = _PRONOUN_LEAD.match(bare) if pronoun_hint else None
                    _add(out, config, "C", "C.citation_not_anchored",
                         (f"{prefix}sentence {n} begins {lead.group(0).strip()!r} and "
                          f"cites {identifier} without naming "
                          f"{_anchor_hint(anchor) or 'what it records'}; name it in "
                          f"the sentence instead of referring back."
                          if lead else
                          f"{prefix}sentence {n} cites {identifier} but names "
                          f"nothing it records."),
                         record_id=identifier, sentence=n,
                         expected=(anchor["names"] or anchor["backs"])[:3],
                         excerpt=sentence[:200], where=where,
                         **({"lead": lead.group(0).strip()} if lead else {}))

        if pairs is not None:
            for n, _sentence, cited, bare in cited_by:
                _check_sentence_relation(bare, cited, pairs, config, out,
                                         prefix, n, where)


def _check_sentence_relation(sentence, cited, pairs, config, out, prefix, n, where):
    """C.relation_not_backed for one sentence, its supplied ids blanked out."""
    if sentence.lstrip().startswith(("|", "#", "-", "*")):
        return
    verb = _RELATION_VERB.search(sentence)
    if not verb:
        return
    found = [m for m in _SYMBOL_IN_PROSE.finditer(sentence)
             if m.group(0) not in _NOT_A_SYMBOL
             and not _TERM_ID_SHAPE.match(m.group(0))]
    before = {m.group(0) for m in found if m.end() <= verb.start()}
    after = {m.group(0) for m in found if m.start() >= verb.end()}
    if not before or not after or len(before | after) < 2:
        return
    if cited:
        return
    # "SNAP25-SYT1" names two proteins and "HLA-DRB1" one; a pair is backed if
    # it is supplied under either reading, and a token never pairs with a part
    # of itself.
    def readings(token):
        parts = [p for p in token.split("-") if _SYMBOL_IN_PROSE.fullmatch(p)
                 and p not in _NOT_A_SYMBOL]
        return {token} | (set(parts) if len(parts) > 1 else set())
    backing = [pairs[frozenset((x, y))]
               for a in before for b in after if a != b
               and a not in readings(b) and b not in readings(a)
               for x in readings(a) for y in readings(b)
               if x != y and frozenset((x, y)) in pairs]
    if not backing and all(
            (a in readings(b) or b in readings(a)) for a in before for b in after):
        return
    symbols = sorted(before | after)[:6]
    if not backing:
        _add(out, config, "C", "C.relation_not_backed",
             f"{prefix}sentence {n} states a mechanism between "
             f"{', '.join(symbols[:3])} ('{verb.group(0)}') that it cites nothing "
             f"for, and no pair it names was supplied.",
             phrase=verb.group(0), symbols=symbols, sentence=n,
             excerpt=sentence.strip()[:200], where=where)
    elif not any(backing) and _PHYSICAL_VERB.search(sentence):
        _add(out, config, "C", "C.unqualified_physical_binding",
             f"{prefix}sentence {n} states a binding event between "
             f"{', '.join(symbols[:3])}, but the supplied pair carries no "
             f"experimental or curated channel; state it as an association.",
             phrase=_PHYSICAL_VERB.search(sentence).group(0), symbols=symbols,
             sentence=n, where=where)


def _check_interaction_qualification(prose, ppi_summary, config, out, prefix, where):
    lowered = prose.lower()
    edge_count = ppi_summary.get("edge_count", 0) or 0

    evidence_blob = " ".join(
        str(pair.get("evidence", "")) for pair in ppi_summary.get("top_pairs") or []
    ).lower()
    has_experimental = any(
        token in evidence_blob for token in _EXPERIMENTAL_EVIDENCE_TOKENS)

    if not has_experimental:
        for phrase in _PHYSICAL_BINDING_PHRASES:
            if phrase in lowered:
                _add(out, config, "C", "C.unqualified_physical_binding",
                     f"{prefix}the narrative asserts '{phrase}' but the supplied "
                     f"edge evidence does not establish direct physical "
                     f"interaction; qualify it as a functional association.",
                     phrase=phrase, where=where)
                break

    # When no edge survived the retention criteria, the limitation must be
    # stated rather than silently omitted.
    if edge_count == 0 and prose.strip():
        if not re.search(r"limited|no retained|sparse|not established|insufficient",
                         lowered):
            _add(out, config, "C", "C.missing_evidence_limitation",
                 f"{prefix}no protein association edge was retained for this "
                 f"set, but the narrative does not state that the network "
                 f"evidence is limited.", where=where)


def _check_literature_appeals(stage, text, context, config, out):
    """A statement rested on the literature by a call that was given none.

    Runs only when the caller declares ``literature_supplied=False``. Nothing a
    call was not given can support a claim about what "the literature" shows,
    and the claim is invisible to every identifier check: it cites nothing. The
    cost of not checking it is not local either. A projection's text becomes the
    ``source_text`` of the rewrite that follows it, and that rewrite is held to
    keeping what its source says -- so an unsupported sentence here would be
    enforced downstream, not merely missed.

    One violation per offending sentence, so a revision is told about each.
    """
    if context.get("literature_supplied") is not False:
        return
    for sentence in _SENTENCE_BREAK.split(text):
        match = _LITERATURE_APPEAL.search(sentence)
        if match:
            _add(out, config, "C", "C.unsupported_literature_claim",
                 f"the {stage.lower()} output rests a statement on the literature "
                 f"('{match.group(0)}') but was given no publications; state only "
                 f"what the supplied data shows.",
                 phrase=match.group(0), excerpt=sentence.strip()[:200])


def _check_relation_claims(stage, text, context, config, out):
    """A mechanism asserted between two proteins with nothing cited for it.

    An uncited sentence naming no PMID resolves against nothing, so "X activates
    Y" passes every citation check by having no citation. This is rarer than it
    was once thought to be: E8 reported that none of R1's 109 M2-unsupported
    relations carried a citation, but it searched for PMIDs in text whose links had
    been stripped. Read from the draft, 76 sit in a paragraph that cites and 1 in
    one that does not (32 cannot be located), and 81 of the 109 name a partner the
    function record handed to the writer also names. So M2 mostly measures what
    STRING does not hold, and this check catches the small uncited remainder.

    Deliberately narrow, because a false positive here rejects a true statement:

    * both a mechanism verb and two distinct symbols must appear in one sentence,
      so a claim about a protein and a process is not read as one between proteins;
    * association verbs never fire (see ``_RELATION_VERB``);
    * the paragraph counts as well as the sentence, because that is where this
      pipeline's reports put their citations; and
    * it runs only where publications were supplied, so a call with nothing to
      cite is the other check's business (``C.unsupported_literature_claim``).
    """
    if not _packet_pmids(context):
        return
    # A reference list is not prose: its entries are paper titles, and a title
    # that reads "PCSK9 induces the degradation of LDLR" is the cited source
    # speaking, not this artifact asserting anything.
    body = re.split(r"(?im)^#{1,6}\s*references\b.*$", text or "", maxsplit=1)[0]
    for paragraph in re.split(r"\n\s*\n", body):
        if _pmids_in_prose(paragraph):
            continue  # the report's own convention: cited at the paragraph
        for sentence in _SENTENCE_BREAK.split(paragraph):
            # A table row is not a sentence; its cells put two identifiers and a
            # word like "binding" on one line and nothing asserts anything.
            if sentence.lstrip().startswith(("|", "#", "-", "*")):
                continue
            verb = _RELATION_VERB.search(sentence)
            if not verb:
                continue
            found = [m for m in _SYMBOL_IN_PROSE.finditer(sentence)
                     if m.group(0) not in _NOT_A_SYMBOL
                     and not _TERM_ID_SHAPE.match(m.group(0))]
            # The verb must stand between two symbols. Two symbols and a verb
            # elsewhere in the sentence is usually a statement about a protein
            # and a process ("SYT1 ... triggers neurotransmitter release"), which
            # this check is not about.
            before = {m.group(0) for m in found if m.end() <= verb.start()}
            after = {m.group(0) for m in found if m.start() >= verb.end()}
            symbols = before | after
            if not before or not after or len(symbols) < 2:
                continue
            _add(out, config, "C", "C.unsupported_relation_claim",
                 f"the {stage.lower()} output asserts a mechanism between "
                 f"{', '.join(sorted(symbols)[:3])} ('{verb.group(0)}') and "
                 f"neither the sentence nor its paragraph cites anything for it.",
                 phrase=verb.group(0), symbols=sorted(symbols)[:6],
                 excerpt=sentence.strip()[:200])


def vocabulary_mentions(text, vocabulary):
    """Symbols from a known vocabulary that the prose names, as whole words.

    Case-sensitive: gene symbols are written in capitals, and the English words
    some of them spell are not. Public because a caller deciding which entities
    an artifact may name must read its input exactly as this reads the output.
    """
    words = set(re.findall(r"[A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?", text))
    return {str(v) for v in vocabulary if str(v) in words}


# ============================================================
# Stage evaluators
# ============================================================

def _evaluate_reasoning(task, artifact, context, config):
    report = GateReport(stage=REASONING, task=task)
    out = report.violations

    spec = _RECORD_SPECS.get(task)
    entity_spec = _ENTITY_MAP_SPECS.get(task)
    if spec is None and entity_spec is None:
        _add(out, config, "gate", "gate.task_not_implemented",
             f"no Reasoning checks are defined for task '{task}'.", task=task)
        return report

    if artifact is None:
        _add(out, config, "V", "V.artifact_missing",
             "the agent returned no artifact.")
        return report

    if not isinstance(artifact, dict):
        _add(out, config, "V", "V.artifact_wrong_shape",
             f"expected a JSON object, got {type(artifact).__name__}.",
             got=type(artifact).__name__)
        return report

    report.checks_run = ["V", "L", "C"]

    if spec is not None:
        _check_schema(artifact, spec, config, out, context=context)
        _check_assessment(artifact, config, out, context=context)
        _check_linkage(artifact, spec, context, config, out)
        _check_consistency(artifact, spec, context, config, out)
        _check_statements(artifact, spec, context, config, out)
        _check_accounting(artifact, spec, context, config, out)
        _check_contract(artifact, spec, context, config, out)
        _check_gaps(artifact, spec, context, config, out)
        return report

    # Entity-keyed map: every key must be an entity the context supports, and
    # every value is validated as a record.
    allowed = _allowed_entities(context)

    # An empty entity set means nothing was asked for. An empty answer is then
    # the only correct one, and the thing worth recording is that the request was
    # made at all -- not that the agent's artifact is malformed. Blaming the
    # artifact sends a revision request for a question with no subject.
    if allowed is not None and not allowed:
        for entity in artifact or {}:
            _add(out, config, "C", "C.unsupported_entity_record",
                 f"'{entity}' carries a record although no entity was supplied "
                 f"for this task.", entity=str(entity))
        if not artifact:
            _add(out, config, "gate", "gate.empty_request",
                 "no entity was supplied for this task, so there was nothing to "
                 "analyse; the request should not have been made.")
        return report

    if not artifact:
        _add(out, config, "V", "V.artifact_wrong_shape",
             "expected a mapping of entity to record, got an empty object.")
        return report

    for entity, record in artifact.items():
        where = str(entity)
        if allowed is not None and where not in allowed:
            _add(out, config, "C", "C.unsupported_entity_record",
                 f"'{where}' is not among the proteins supplied for this "
                 f"analysis; do not introduce records for other entities.",
                 entity=where)
            continue
        if not isinstance(record, dict):
            _add(out, config, "V", "V.artifact_wrong_shape",
                 f"{where}: expected a JSON object, got "
                 f"{type(record).__name__}.",
                 got=type(record).__name__, where=where)
            continue
        record_context = _record_context(context, where)
        _check_schema(record, entity_spec, config, out, where=where,
                      context=record_context)
        _check_assessment(record, config, out, where=where,
                          context=record_context)
        _check_linkage(record, entity_spec, record_context, config, out, where=where)
        _check_consistency(record, entity_spec, record_context, config, out,
                           where=where)
        _check_statements(record, entity_spec, record_context, config, out,
                          where=where)
        _check_gaps(record, entity_spec, record_context, config, out, where=where)
        _check_literature_appeals(
            REASONING,
            "\n\n".join(str(record.get(name, ""))
                        for name in entity_spec["prose_fields"]),
            record_context, config, out)

    for entity in (context or {}).get("required_entities") or ():
        if str(entity) not in {str(key) for key in artifact}:
            _add(out, config, "L", "L.requested_entity_omitted",
                 f"'{entity}' was supplied with a record for this analysis but "
                 f"has no entry; write one entry for every protein listed.",
                 entity=str(entity))

    return report


def _record_context(context, entity):
    """The validation context one record of an entity-keyed artifact answers to.

    With ``entity_packets`` a record is held to its own evidence. Judged against
    the pool of its siblings, a protein whose function record holds no publication
    fails ``L.packet_unused`` exactly when a sibling holds one, and no revision can
    clear that except by misattributing a paper or deleting the protein: all 72
    records R1 retained as failures were this, and none had ignored anything. An
    empty packet also means the record was given no literature, so a statement it
    rests on "the literature" has nothing under it.
    """
    packets = (context or {}).get("entity_packets")
    if packets is None:
        return context
    own = list(packets.get(str(entity)) or [])
    record_context = dict(context, packet=own)
    if not own:
        record_context["literature_supplied"] = False
    return record_context


def _evaluate_search(task, artifact, context, config):
    """B_q must be a well-formed, thresholded, descending-ordered packet."""
    report = GateReport(stage=SEARCH, task=task)
    out = report.violations

    if artifact is None:
        _add(out, config, "V", "V.artifact_missing",
             "the search stage returned no evidence packet.")
        return report
    if not isinstance(artifact, (list, tuple)):
        _add(out, config, "V", "V.artifact_wrong_shape",
             f"expected an ordered packet, got {type(artifact).__name__}.",
             got=type(artifact).__name__)
        return report

    report.checks_run = ["V", "L", "C"]
    tau = context.get("tau")
    f_max = context.get("f_max")

    if not context.get("request"):
        _add(out, config, "L", "L.request_missing",
             "the packet is not associated with a structured request, so its "
             "items cannot be traced back to the query that retrieved them.")

    # A declared database that returned nothing contributed nothing to this
    # packet. On its own that may be legitimate; recorded per packet, it is what
    # makes a source that fails for the whole run visible in the gate log
    # instead of degrading the packets silently.
    attrition = context.get("attrition") or {}
    unusable = attrition.get("unidentifiable_by_source") or {}
    for source, returned in (context.get("sources") or {}).items():
        if not returned:
            _add(out, config, "L", "L.source_unavailable",
                 f"declared source '{source}' returned no candidate for this "
                 f"request; the packet rests on the remaining source(s).",
                 source=source)
        elif unusable.get(source, 0) >= returned:
            # A source that answers with results this pipeline cannot reference
            # contributes nothing, yet it is not unavailable, so the check above
            # stays silent. Without this the packet is degraded exactly as by a
            # dead source while the log shows a live one.
            _add(out, config, "L", "L.source_unusable",
                 f"declared source '{source}' returned {returned} result(s), "
                 f"none carrying a PubMed identifier; it contributed nothing to "
                 f"this packet.",
                 source=source, returned=returned)

    # An empty packet is a well-formed list, so V passes, but there is no
    # evidence in it for any downstream claim to be linked to. That is exactly
    # what L_k is: a packet that carries nothing fails linkage, and letting it
    # through is what lets a stage reason from an empty premise. The cause is
    # recorded because the two ways to arrive here need different fixes -- a
    # query that matched nothing, or a threshold that discarded everything.
    if not artifact:
        candidates = sum(int(count or 0)
                         for count in (context.get("sources") or {}).values())
        retrieval = context.get("retrieval") or {}
        if candidates:
            cause = (f"{candidates} candidate(s) were retrieved but none reached "
                     f"the retention threshold")
            if tau is not None:
                cause += f" tau={tau}"
        elif retrieval.get("ladder_depth"):
            cause = (f"none of the {retrieval['ladder_depth']} queries tried for "
                     f"this request returned a candidate")
        else:
            cause = "no candidate was returned for this request"
        _add(out, config, "L", "L.empty_packet",
             f"the packet is empty: {cause}. No claim the downstream stage "
             f"makes about this request can be linked to evidence.",
             candidates=candidates,
             retained_count=context.get("retained_count"),
             ladder_depth=retrieval.get("ladder_depth"))

    scores, seen = [], set()
    for position, item in enumerate(artifact):
        where = f"item {position}"
        if not isinstance(item, dict):
            _add(out, config, "V", "V.artifact_wrong_shape",
                 f"{where}: expected a publication record, got "
                 f"{type(item).__name__}.", got=type(item).__name__, where=where)
            continue

        for name in ("Title", "PMID", "relevance_score"):
            if name not in item:
                _add(out, config, "V", "V.missing_field",
                     f"{where}: required field '{name}' is missing.",
                     field=name, where=where)

        pmid = str(item.get("PMID", "")).strip()
        if pmid and pmid.upper() != "N/A":
            if not (pmid.isdigit()
                    and _PMID_MIN_DIGITS <= len(pmid) <= _PMID_MAX_DIGITS):
                _add(out, config, "V", "V.identifier_out_of_bounds",
                     f"{where}: '{pmid}' is not a valid PubMed identifier.",
                     pmid=pmid, where=where)
            elif pmid in seen:
                _add(out, config, "L", "L.duplicate_publication",
                     f"{where}: PubMed:{pmid} appears more than once in the "
                     f"packet.", pmid=pmid, where=where)
            seen.add(pmid)

        score = item.get("relevance_score")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            if "relevance_score" in item:
                _add(out, config, "V", "V.field_wrong_type",
                     f"{where}: 'relevance_score' must be a number, got "
                     f"{type(score).__name__}.",
                     field="relevance_score", where=where)
            continue

        scores.append(float(score))
        if score < 0 or (f_max is not None and score > f_max):
            _add(out, config, "V", "V.score_out_of_bounds",
                 f"{where}: relevance score {score} is outside [0, {f_max}].",
                 score=score, f_max=f_max, where=where)
        if tau is not None and score < tau:
            _add(out, config, "L", "L.item_below_threshold",
                 f"{where}: relevance score {score} is below the retention "
                 f"threshold {tau}; it should have been discarded.",
                 score=score, tau=tau, where=where)

    if scores != sorted(scores, reverse=True):
        _add(out, config, "L", "L.packet_not_ordered",
             "packet items are not ordered by descending relevance score.",
             scores=scores[:20])

    retained = context.get("retained_count")
    if isinstance(retained, int) and retained > len(artifact):
        _add(out, config, "C", "C.silent_truncation",
             f"{retained} publications passed the threshold but only "
             f"{len(artifact)} were kept; the cap is not recorded in the "
             f"artifact.", retained=retained, kept=len(artifact))

    return report


def _check_claim_anchors(stage, text, context, config, out, obligation):
    """Every claim R renders must be the claim S* holds, unaltered.

    This is the whole reason the narrative projection is anchored. Without the
    identifiers, asking whether R preserved a claim's qualification means either
    comparing strings, which any legitimate rewrite breaks, or asking a model,
    which makes the check semantic. With them it is a lookup and a comparison of
    enumerated values.

    The check is on the values the document declares, not on the hedging of the
    prose. Whether a sentence's wording matches its declared certainty is a
    question about meaning, and the gate does not answer those.
    """
    claims = context.get("claims")
    if not isinstance(claims, dict):
        return                                  # not a claim-anchored artifact

    spans = document.parse(text)
    for span in spans:
        if span.malformed:
            _add(out, config, "V", "V.claim_anchor_malformed",
                 f"a claim anchor could not be read: {span.malformed}. The "
                 f"anchors must be reproduced exactly as supplied.",
                 detail_text=span.text[:120])

    rendered = document.claim_spans(spans)
    for claim_id, span in rendered.items():
        recorded = claims.get(claim_id)
        if recorded is None:
            _add(out, config, "C", "C.claim_introduced",
                 f"the {stage.lower()} output renders claim '{claim_id}', which "
                 f"the state does not hold; this stage may not introduce a claim.",
                 claim_id=claim_id)
            continue

        preserved = obligation.preserved_fields(retention.CLAIMS)

        expected_certainty = str(recorded.get("certainty", "")).strip().lower()
        if ("certainty" in preserved and expected_certainty
                and span.certainty.strip().lower() != expected_certainty):
            _add(out, config, "C", "C.claim_certainty_altered",
                 f"claim '{claim_id}' is recorded with certainty "
                 f"'{expected_certainty}' but rendered as "
                 f"'{span.certainty or 'none'}'.",
                 claim_id=claim_id, expected=expected_certainty,
                 got=span.certainty)

        for name, value in ((recorded.get("qualifiers") or {}).items()
                            if "qualifiers" in preserved else ()):
            if name not in span.qualifiers:
                _add(out, config, "C", "C.claim_qualifier_dropped",
                     f"claim '{claim_id}' carries the qualifier '{name}' in the "
                     f"state, and the {stage.lower()} output drops it.",
                     claim_id=claim_id, qualifier=name)
            elif span.qualifiers[name] != value:
                _add(out, config, "C", "C.claim_qualifier_dropped",
                     f"claim '{claim_id}' carries '{name}'={value!r} in the "
                     f"state and is rendered with {span.qualifiers[name]!r}.",
                     claim_id=claim_id, qualifier=name,
                     expected=value, got=span.qualifiers[name])

    # Whether an unrendered claim is a failure is the obligation's to say. A
    # narrative projection may consolidate -- that is what it is for -- so its
    # omissions are recorded rather than rejected; recording them is what makes
    # the consolidation reviewable instead of invisible.
    omissible = obligation.omissible(retention.CLAIMS)
    # The count a rate needs. Without it a log line says one claim went missing
    # and nothing says out of how many, so the omissions of a call that held six
    # claims and one that held ninety-one add up as if they were the same
    # quantity -- which is exactly how "the weak model drops twice the anchors"
    # was read off two runs whose states were read at different times.
    held_claims = len(set(claims))
    for claim_id in sorted(set(claims) - set(rendered)):
        if omissible:
            _add(out, config, "L", "L.claim_omitted",
                 f"claim '{claim_id}' is held in the state and is not rendered "
                 f"in the {stage.lower()} output, which this projection is "
                 f"permitted to do.", claim_id=claim_id, held=held_claims)
        else:
            _add(out, config, "L", "L.claim_dropped",
                 f"claim '{claim_id}' is held in the state and is absent from "
                 f"the {stage.lower()} output, which is required to carry it.",
                 claim_id=claim_id, held=held_claims)


def _check_interaction_fidelity(stage, context, config, out, obligation):
    """An association D renders must keep the channels S* typed it from.

    The dimension where the two projections legitimately differ: D carries the
    interaction topology and R does not, so only D can be asked to preserve it.
    What is checked is channel identity and the type derived from it -- a
    functional association must not arrive in the interface as a physical
    interaction -- which is a set comparison, not a judgement about the biology.
    """
    _check_relation_fidelity(
        stage, context, config, out, obligation,
        dimension=retention.INTERACTIONS,
        held_key="interactions", rendered_key="rendered_interactions",
        noun="association",
        unprojected_code="L.interaction_unprojected",
        altered_code="C.interaction_qualification_altered",
        detail_key="interaction")


def _check_drug_target_fidelity(stage, context, config, out, obligation):
    """A drug edge D renders must keep the direction and stage S* recorded.

    The same rule as the interaction layer, over the attributes that make a
    drug edge an assertion rather than an adjacency. An inhibitor rendered as a
    bare association drops the direction; a phase-1 candidate rendered at the
    weight of an approved drug overstates the evidence. Both are silent in the
    output and neither is a judgement about pharmacology -- they are field
    comparisons against what the state holds.
    """
    _check_relation_fidelity(
        stage, context, config, out, obligation,
        dimension=retention.DRUG_TARGETS,
        held_key="drug_targets", rendered_key="rendered_drug_targets",
        noun="drug edge",
        unprojected_code="L.drug_target_unprojected",
        altered_code="C.drug_qualification_altered",
        detail_key="drug_target")


def _check_membership_fidelity(stage, context, config, out, obligation):
    """A protein-pathway edge D draws must be a membership S* holds.

    Presence only -- a membership has no qualifier to preserve. This is the
    layer an offline audit of the frozen interfaces found ungated: every one of
    D's pathway edges had gone unchecked, and one of them was a "context" edge
    derived by matching a gene symbol against prose that meant a cell type.
    """
    _check_relation_fidelity(
        stage, context, config, out, obligation,
        dimension=retention.MEMBERSHIPS,
        held_key="memberships", rendered_key="rendered_memberships",
        noun="pathway membership", unprojected_code=None, altered_code=None,
        detail_key="membership")


def _check_relation_fidelity(stage, context, config, out, obligation,
                             dimension, held_key, rendered_key, noun,
                             unprojected_code, altered_code, detail_key):
    """One rule for every relation layer a projection is asked to carry.

    Written once and parameterised rather than copied per layer. Each layer is
    the same three questions -- did the projection render a relation the state
    does not hold, did it alter an attribute the obligation preserves, and is a
    held relation's absence covered by a declared budget -- and answering them
    from two separate copies is how a renderer and a gate come to disagree.

    When the obligation declares the dimension ``unprojected``, a relation the
    state does not hold is a declared divergence and is recorded; otherwise it
    would be an introduction. Saying which it is, rather than leaving it
    undefined, is the point of declaring the obligation at all.
    """
    held = context.get(held_key)
    rendered = context.get(rendered_key)
    if not isinstance(held, dict) or not isinstance(rendered, dict):
        return

    preserved = obligation.preserved_fields(dimension)
    unprojected = dimension in obligation.unprojected
    # A layer with no qualifiers, or one that is always projected, has no code
    # for the case that cannot arise. If an obligation ever declares that case,
    # failing loudly beats borrowing another layer's code for it.
    if unprojected and unprojected_code is None:
        raise ValueError(f"{dimension} is declared unprojected but its check "
                         f"has no code for an unprojected relation")
    if preserved and altered_code is None:
        raise ValueError(f"{dimension} declares preserved fields {preserved} "
                         f"but its check has no code for an altered one")

    for key, edge in rendered.items():
        recorded = held.get(key)
        if recorded is None:
            if unprojected:
                _add(out, config, "L", unprojected_code,
                     f"the {stage.lower()} output renders {noun} '{key}', "
                     f"which the state does not hold; this projection retrieves "
                     f"this layer independently, so the divergence is "
                     f"declared rather than a failure.", **{detail_key: key})
            else:
                _add(out, config, "C", "C.entity_introduced",
                     f"the {stage.lower()} output renders {noun} '{key}', "
                     f"which the state does not hold.", **{detail_key: key})
            continue
        for field_name in preserved:
            expected, got = recorded.get(field_name), edge.get(field_name)
            if isinstance(expected, (list, tuple)) or isinstance(got, (list, tuple)):
                same = set(map(str, expected or ())) == set(map(str, got or ()))
            else:
                same = expected == got
            if not same:
                _add(out, config, "C", altered_code,
                     f"{noun} '{key}' is recorded with {field_name}="
                     f"{expected!r} and rendered with {got!r}.",
                     field=field_name, expected=expected, got=got,
                     **{detail_key: key})

    if not obligation.omissible(dimension):
        # A relation the display budget set aside is declared, not lost. The two
        # look identical in the output and are not the same thing, which is why
        # the projection has to hand over what its cut removed.
        budgeted = _budget_index(context)
        for key in sorted(set(held) - set(rendered)):
            budget = budgeted.get(key)
            if budget:
                _add(out, config, "L", "L.budgeted_omission",
                     f"{noun} '{key}' is absent from the {stage.lower()} "
                     f"output, accounted for by the declared '{budget}' budget.",
                     budget=budget, **{detail_key: key})
            else:
                _add(out, config, "L", "L.entity_dropped",
                     f"{noun} '{key}' is held in the state and is absent "
                     f"from the {stage.lower()} output, and no declared budget "
                     f"accounts for it.", **{detail_key: key})


# A "Citations: [...]" line, wherever it stands. _CITATION_LIST_TAIL drops
# everything after the first one, which in a rewrite that appends a paragraph
# after the list would hide that paragraph from the checks below.
_CITATION_LINE = re.compile(r"(?im)^[ \t]*Citations:.*$")

# A sentence that points back instead of naming: "This association ...",
# "These findings ...". Read only to say what to fix: a pronoun-led sentence
# that names the partner passes, since the naming is what places the citation.
_PRONOUN_LEAD = re.compile(
    r"^\W*(?:this|these|that|those|it|they|such|its|their|both)\b(?:\s+\w+)?",
    re.IGNORECASE)


def _sentence_key(sentence):
    return " ".join(re.findall(r"[a-z0-9]+", str(sentence).lower()))


def _source_anchors(source, context):
    """``record_anchors`` read off a Synthesis call's own source text.

    The pipeline's records are publications, and what a publication is about is
    where the Reasoning stage placed it: the proteins of the declared vocabulary
    named in a source sentence that cites it. Built from the text the call was
    handed and nothing else, so a citation the source placed beside nothing
    named demands nothing of the rewrite.
    """
    vocabulary = context.get("placement_vocabulary") or ()
    vocabulary = vocabulary if isinstance(vocabulary, (set, frozenset)) else set(
        map(str, vocabulary))
    anchors = {}
    for paragraph in _paragraph_statements(_CITATION_LINE.sub("", source)):
        for sentence in paragraph:
            cited = _canonical_citations(sentence, context)
            if not cited:
                continue
            bare = _without_record_ids(sentence, _packet_record_ids(context))
            bare = _PROSE_PMID.sub(" ", bare)
            words = set(re.findall(r"[A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?", bare))
            names = sorted(w for w in words if w in vocabulary)
            for identifier in cited:
                entry = anchors.setdefault(identifier, {"names": [], "named_by": [],
                                                        "backs": [], "quote": ""})
                entry["names"] = sorted(set(entry["names"]) | set(names))
    return {i: a for i, a in anchors.items() if a["names"]}


def _anchored_placements(text, context, anchors):
    """``{record id: [named?, ...]}``: each sentence citing an anchored record,
    and whether that sentence names what the record records."""
    supplied = _packet_record_ids(context)
    out = {}
    for paragraph in _paragraph_statements(_CITATION_LINE.sub("", text)):
        for sentence in paragraph:
            cited = _canonical_citations(sentence, context)
            bare = _without_record_ids(sentence, supplied)
            for identifier in cited:
                anchor = anchors.get(identifier)
                if anchor and (anchor["names"] or anchor["backs"]):
                    out.setdefault(identifier, []).append(
                        _names_record(bare, anchor, cited))
    return out


def _check_placement(text, source, context, config, out, rewrite_rules=False):
    """A rewrite keeps each citation where it names what it cites.

    The Reasoning gate's statement checks hold a sentence and its citation
    together; a Synthesis rewrite that splits the sentence can leave the partner
    in one half and the citation on the other, and every check of the projection
    passed that: on BioInsight-3k-all the partners named in their citing sentence
    fell from 97.7 % to 61.9 % across RevisionCoherence, all 2,673 rewrites
    accepted. Here the projection's prose is read as the Reasoning prose is
    (``C.citation_not_anchored``, ``L.named_record_not_cited``), and a record
    the source placed beside what it records must stay so placed somewhere
    (``L.citation_placement_lost``). Lexical, as at Reasoning: a rewrite that
    keeps the name and changes the claim passes.
    """
    anchors = _record_anchors(context)
    body = _CITATION_LINE.sub("", text)
    if rewrite_rules:
        # What the rewrite changed is what it answers for: a sentence carried over
        # from the source word for word is the stage before's placement, not this
        # one's, and this gate never read it there.
        kept = {_sentence_key(s) for p in _paragraph_statements(source) for s in p}
        changed = "\n\n".join(
            " ".join(s for s in p if _sentence_key(s) not in kept)
            for p in _paragraph_statements(body))
        _check_statements({"text": changed}, {"prose_fields": ["text"]}, context,
                          config, out, pronoun_hint=True)
    else:
        _check_statements({"text": body}, {"prose_fields": ["text"]}, context, config,
                          out)
    if rewrite_rules:
        # A rewrite citing a record in a sentence that says it does not bear on
        # the point. At Reasoning this is read only under ``account_for_packet``;
        # a rewrite has no set_aside to move it to, so the citation goes.
        number = 0
        for paragraph in _paragraph_statements(body):
            for sentence in paragraph:
                number += 1
                bare = _without_record_ids(sentence, _packet_record_ids(context))
                if _sentence_key(sentence) in kept or not _DISCLAIMER.search(bare):
                    continue
                for identifier in sorted(_canonical_citations(sentence, context)
                                         & set(anchors)):
                    _add(out, config, "C", "C.citation_in_disclaimer",
                         f"sentence {number} cites {identifier} while saying it does "
                         f"not bear on the point; a citation says it does. Cite it "
                         f"where it supports a statement, or not at all.",
                         record_id=identifier, sentence=number,
                         excerpt=sentence[:200])
    before = _anchored_placements(source, context, anchors)
    after = _anchored_placements(text, context, anchors)
    for identifier in sorted(before):
        # Under rewrite_rules a citation the rewrite no longer makes at all is
        # L.publication_dropped's to report; this reports one it moved.
        if rewrite_rules and identifier not in after:
            continue
        if any(before[identifier]) and not any(after.get(identifier, ())):
            anchor = anchors[identifier]
            _add(out, config, "L", "L.citation_placement_lost",
                 f"{identifier} was cited in the source in a sentence naming "
                 f"{_anchor_hint(anchor) or 'what it records'}; the revision cites "
                 f"it in no such sentence. Keep each citation in the sentence that "
                 f"states what its record records.",
                 record_id=identifier, expected=(anchor["names"] or anchor["backs"])[:3])


def _evaluate_projection(stage, task, artifact, context, config):
    """R and D are validated against the state that produced them.

    Consistency (nothing introduced) always applies -- this is what makes the
    Synthesis Agent's "no new facts" restriction enforceable rather than
    advisory. Coverage (nothing dropped) applies where the projection is meant
    to carry the whole evidence base.
    """
    report = GateReport(stage=stage, task=task)
    out = report.violations

    if artifact is None or not str(artifact).strip():
        _add(out, config, "V", "V.artifact_missing",
             f"the {stage} stage produced no output.")
        return report
    if not isinstance(artifact, str):
        _add(out, config, "V", "V.artifact_wrong_shape",
             f"expected rendered text, got {type(artifact).__name__}.",
             got=type(artifact).__name__)
        return report

    report.checks_run = ["V", "L", "C"]
    # What this projection may drop and what it must carry unaltered is declared
    # per projection, not shared across all of them: a narrative projection and a
    # topological one are lossy in different directions, and one undifferentiated
    # conjunction leaves that difference undefined rather than checked.
    obligation = retention.obligation_for(stage, task)
    report.obligation = f"{obligation.stage}/{obligation.task}"
    _check_claim_anchors(stage, artifact, context, config, out, obligation)
    _check_interaction_fidelity(stage, context, config, out, obligation)
    _check_drug_target_fidelity(stage, context, config, out, obligation)
    _check_membership_fidelity(stage, context, config, out, obligation)
    # The content checks read the prose. An anchor is metadata about the prose,
    # not part of it, and a term identifier inside a qualifier must not count as
    # the projection having rendered that term.
    text = document.strip(artifact)
    source = document.strip(str(context.get("source_text") or ""))

    placeholder_patterns = [
        (r'\(\s*None\s*\)', "an unresolved 'None' reference"),
        (r'\bnan\b', "a 'nan' value"),
    ]
    # Braces are ubiquitous in embedded CSS and JavaScript, so an unsubstituted
    # template field is only distinguishable in a prose artifact. The lookbehind
    # additionally spares JavaScript template literals.
    if not re.search(r'<(?:script|style)\b', text[:200000], re.IGNORECASE):
        placeholder_patterns.append(
            (r'(?<!\$)\{[a-z_]{3,}\}', "an unsubstituted template field"))

    for pattern, label in placeholder_patterns:
        match = re.search(pattern, text)
        if match:
            _add(out, config, "V", "V.unresolved_placeholder",
                 f"the output contains {label}: {match.group(0)!r}.",
                 excerpt=match.group(0))

    expected_pmids = context.get("expected_publications")
    expected_pmids = (set(str(p) for p in expected_pmids)
                      if expected_pmids is not None
                      else _pmids_in_projection(source))
    expected_terms = context.get("expected_terms")
    expected_terms = (set(str(t) for t in expected_terms)
                      if expected_terms is not None else _term_ids(source))

    out_pmids = _pmids_in_projection(text)
    out_terms = _term_ids(text)

    # C -- nothing the validation context does not support.
    for pmid in sorted(out_pmids - expected_pmids):
        _add(out, config, "C", "C.publication_introduced",
             f"PubMed:{pmid} appears in the {stage.lower()} output but is not "
             f"present in its source state; this stage may not introduce new "
             f"evidence.", pmid=pmid)
    for term in sorted(out_terms - expected_terms):
        _add(out, config, "C", "C.entity_introduced",
             f"term '{term}' appears in the {stage.lower()} output but is not "
             f"present in its source state.", term=term)

    _check_literature_appeals(stage, text, context, config, out)
    _check_relation_claims(stage, text, context, config, out)
    if _record_anchors(context):
        # ``placement_rules == "rewrite"`` holds a caller that declares its own
        # anchors to what the pipeline's rewrites are held to (R3): disclaimers,
        # the pronoun named in feedback, carried-over sentences not judged.
        _check_placement(text, source, context, config, out,
                         rewrite_rules=context.get("placement_rules") == "rewrite")
    elif context.get("placement_vocabulary"):
        # The pipeline declares a vocabulary rather than anchors: its records are
        # publications, placed by the source itself (_source_anchors).
        placed = _source_anchors(source, context)
        if placed:
            _check_placement(text, source, dict(context, record_anchors=placed),
                             config, out, rewrite_rules=True)

    # A projection that restates interaction evidence is held to the same
    # qualification rule as the reasoning that produced it: a scored association
    # does not arrive in prose as physical binding.
    ppi_summary = context.get("ppi_summary")
    if isinstance(ppi_summary, dict) and ppi_summary:
        _check_interaction_qualification(text, ppi_summary, config, out, "", "")

    allowed = _allowed_entities(context)
    if allowed is not None:
        # Mentions are either supplied by the caller or read off the prose
        # against a vocabulary the caller supplies; the latter lets a context be
        # built before the text it validates exists.
        mentioned = set(context.get("mentioned_entities") or [])
        vocabulary = context.get("entity_vocabulary")
        if vocabulary:
            mentioned |= vocabulary_mentions(text, vocabulary)
        for entity in sorted(mentioned):
            if entity not in allowed:
                _add(out, config, "C", "C.entity_introduced",
                     f"'{entity}' is not part of the state this projection "
                     f"renders.", entity=entity)

    # L -- nothing the validation context supplied is silently dropped.
    budgeted = _budget_index(context)

    required_pmids = context.get("required_publications")
    if required_pmids is None and context.get(
            "require_full_coverage",
            obligation.required(retention.PUBLICATIONS)):
        required_pmids = expected_pmids
    required_set = set(map(str, required_pmids or ()))
    for pmid in sorted(required_set - out_pmids):
        budget = budgeted.get(pmid)
        if budget:
            _add(out, config, "L", "L.budgeted_omission",
                 f"PubMed:{pmid} is absent from the {stage.lower()} output, "
                 f"accounted for by the declared '{budget}' budget.",
                 pmid=pmid, budget=budget, held=len(required_set))
        else:
            _add(out, config, "L", "L.publication_dropped",
                 f"PubMed:{pmid} was carried by the source state but is absent "
                 f"from the {stage.lower()} output, and no declared budget "
                 f"accounts for it.", pmid=pmid, held=len(required_set))

    required_terms = context.get("required_terms")
    if required_terms is None and context.get(
            "require_full_coverage", obligation.required(retention.TERMS)):
        required_terms = expected_terms
    for term in sorted(set(map(str, required_terms or ())) - out_terms):
        budget = budgeted.get(term)
        if budget:
            _add(out, config, "L", "L.budgeted_omission",
                 f"term '{term}' is absent from the {stage.lower()} output, "
                 f"accounted for by the declared '{budget}' budget.",
                 term=term, budget=budget)
        else:
            _add(out, config, "L", "L.entity_dropped",
                 f"term '{term}' was carried by the source state but is absent "
                 f"from the {stage.lower()} output, and no declared budget "
                 f"accounts for it.", term=term)

    return report


def _evaluate_synthesis(task, artifact, context, config):
    return _evaluate_projection(SYNTHESIS, task, artifact, context, config)


def _evaluate_visualization(task, artifact, context, config):
    return _evaluate_projection(VISUALIZATION, task, artifact, context, config)


_STAGE_EVALUATORS = {
    SEARCH: _evaluate_search,
    REASONING: _evaluate_reasoning,
    SYNTHESIS: _evaluate_synthesis,
    VISUALIZATION: _evaluate_visualization,
}


def evaluate(stage, task, artifact, context=None, config=None):
    """Evaluate G_k for one artifact and return a :class:`GateReport`.

    ``stage``    one of SEARCH / REASONING / SYNTHESIS / VISUALIZATION.
    ``task``     the agent task string, e.g. "Pathway_Analysis".
    ``artifact`` the candidate output O_k, exactly as the agent returned it.
    ``context``  the validation context X_k. Recognised keys:
                   ``request``          the structured request q behind the artifact
                   ``packet``           evidence packet B_q supplied to the agent.
                                        Items carrying an ``id`` (typed records
                                        rather than publications) additionally
                                        enable the record-level L and C checks
                   ``allowed_entities`` entities the artifact may describe
                   ``required_entities`` entities of an entity-keyed artifact that
                                        must each carry a record, because the call
                                        was handed a record for each
                   ``entity_packets``   {entity: its own publications}, so each
                                        record of an entity-keyed artifact is held
                                        to its own evidence and not to the pool of
                                        its siblings'. An entity with an empty
                                        packet was given no literature
                   ``entity_vocabulary`` symbols to look for in a projection's
                                        prose; any found outside
                                        ``allowed_entities`` is introduced
                   ``literature_supplied`` False when the producing call was given
                                        no publications, so a statement rested on
                                        "the literature" has nothing under it
                   ``ppi_summary``      interaction evidence, for qualification
                                        (reasoning artifacts and projections)
                   ``tau`` / ``f_max``  retention threshold and score cap (Search)
                   ``retained_count``   items that passed tau before any cap (Search)
                   ``retrieval``        which query answered, for diagnosing an
                                        empty packet (Search)
                   ``source_text``      upstream artifact a projection renders
                   ``expected_publications`` / ``expected_terms``
                                        explicit state contents, overriding the
                                        symbols derived from ``source_text``
                   ``required_publications`` / ``required_terms``
                                        state items the projection must carry
                   ``require_full_coverage`` force the coverage check on or off
                   ``declared_budgets`` {budget name: items it set aside}, so a
                                        truncation this run declares is reported
                                        as budgeted rather than as a loss
                   ``claims``           {claim id: {certainty, qualifiers}} from
                                        S*, against which the claim anchors in a
                                        narrative projection are checked
    """
    config = config or DEFAULT_CONFIG
    evaluator = _STAGE_EVALUATORS.get(stage)
    if evaluator is None:
        report = GateReport(stage=stage, task=task)
        _add(report.violations, config, "gate", "gate.stage_not_implemented",
             f"no checks are defined for stage '{stage}' yet.", stage=stage)
        return report
    return evaluator(task, artifact, context or {}, config)


# ============================================================
# Gate log
# ============================================================

class GateLog:
    """Append-only record of every G_k evaluation performed in a run.

    Two purposes: an audit trail showing which artifact was rejected and why,
    and the per-stage V_k / L_k / C_k pass rates reported alongside the system.
    """

    def __init__(self, path=None, arm="VLC"):
        self.path = str(path) if path else None
        # Which invariants this run enforced. Stamped on every entry rather than
        # held only here, so logs from different arms stay distinguishable after
        # they are concatenated for analysis.
        self.arm = arm
        self.entries = []
        self._sequence = {}

    def new_artifact_id(self, stage, task, subject=""):
        """A stable handle for one artifact, shared by all of its attempts.

        Without it an attempt and its revision are related only by their position
        in the file, which breaks as soon as anything is evaluated concurrently
        or the log is filtered. Minted from a counter rather than a timestamp, so
        two runs over the same input produce the same identifiers and their logs
        can be diffed.
        """
        subject = re.sub(r"\s+", "_", str(subject or "").strip()) or "-"
        key = (stage, task, subject)
        self._sequence[key] = self._sequence.get(key, 0) + 1
        return f"{stage}:{task}:{subject}:{self._sequence[key]}"

    def restore(self):
        """Read entries already in the log back into this object.

        A resumed run continues the log it left; its gate statistics are
        computed from ``entries`` in memory. Without this the summary would
        describe only the part of the run that happened after the resume, while
        the report beside it contains all of it -- a pass rate over a
        denominator that quietly excludes the sections it was resumed past.

        The artifact-id counters are restored with the entries, so the ids
        minted after a resume continue the sequence instead of repeating ids
        already in the file.
        """
        if not self.path:
            return 0
        try:
            with open(self.path, encoding="utf-8") as handle:
                lines = handle.readlines()
        except OSError:
            return 0
        import json
        restored = 0
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except ValueError:
                # A line a killed run left truncated. Skipping it here would
                # make the in-memory log disagree with the file, so it is a
                # hard error rather than a silent omission.
                raise ValueError(
                    f"{self.path} holds a line that is not readable JSON; a "
                    f"resumed run cannot report statistics over it")
            self.entries.append(entry)
            restored += 1
            artifact_id = str(entry.get("artifact_id") or "")
            parts = artifact_id.rsplit(":", 1)
            if len(parts) == 2 and parts[1].isdigit():
                stage_task_subject = tuple(parts[0].split(":", 2))
                if len(stage_task_subject) == 3:
                    seen = self._sequence.get(stage_task_subject, 0)
                    self._sequence[stage_task_subject] = max(seen, int(parts[1]))
        return restored

    def record(self, report, attempt=0, accepted=True, artifact_id=None, **extra):
        entry = report.to_dict()
        entry["artifact_id"] = artifact_id
        entry["attempt"] = attempt
        entry["accepted"] = accepted
        entry["arm"] = self.arm
        entry.update(extra)
        self.entries.append(entry)
        if self.path:
            import json
            try:
                with open(self.path, "a") as handle:
                    handle.write(json.dumps(entry, default=str) + "\n")
            except OSError as exc:
                print(f"Warning: could not append to gate log {self.path}: {exc}")
        return entry

    def stats(self):
        """Pass rate overall and per check, grouped by stage.

        Only first-attempt evaluations are counted, so a revision that repairs
        a rejected artifact does not hide the original failure.
        """
        stats = {}
        for entry in self.entries:
            if entry.get("attempt", 0) != 0:
                continue
            stage = stats.setdefault(entry["stage"], {
                "artifacts": 0, "passed": 0,
                "V_failed": 0, "L_failed": 0, "C_failed": 0,
                "parse_failed": 0, "content_failed": 0,
            })
            stage["artifacts"] += 1
            if entry["passed"]:
                stage["passed"] += 1
            for check in entry.get("failed_checks", []):
                key = f"{check}_failed"
                if key in stage:
                    stage[key] += 1
            # An artifact the evaluator could not interpret says nothing about
            # the checks; counting it as a structural failure would credit the
            # gate with catching what is really a model capability floor.
            mode = entry.get("failure_mode")
            if mode:
                stage[f"{mode}_failed"] += 1
        for stage in stats.values():
            total = stage["artifacts"] or 1
            stage["pass_rate"] = round(stage["passed"] / total, 4)
        return stats

    def invariant_counterfactual(self):
        """What each subset of V_k, L_k, C_k would have rejected, from one run.

        The G1 question is whether the three invariant classes do different
        work. Half of that answer does not need three extra runs: every
        violation carries the class that raised it, so a log in which all three
        classes were evaluated already says which artifacts each subset would
        have caught. Severity is read from :data:`DEFAULT_SEVERITIES` rather
        than from the recorded entry, so the arithmetic is the same whether or
        not the run that produced the log enforced the class -- a demoted
        violation was still found.

        What this cannot tell you is what a run with a class disabled would have
        *produced*. A demoted violation triggers no revision, so the downstream
        artifacts of a real V-only run diverge from this one after the first
        rejection it would not have made. This measures detection; enforcement
        needs the arm actually run.

        ``marginal`` is the part that decides the claim: if L_k and C_k caught
        the same artifacts, adding either to the other would reject nothing new,
        and "the three classes do different work" would be empty.
        """
        first = [e for e in self.entries if e.get("attempt", 0) == 0]

        def declared_errors(entry):
            """(class, code) for every violation the full gate calls an error."""
            out = []
            for violation in entry.get("violations", []):
                code = violation.get("code", "")
                if DEFAULT_SEVERITIES.get(code, ERROR) == ERROR:
                    out.append((violation.get("check", ""), code))
            return out

        errors_by_entry = [(e, declared_errors(e)) for e in first]

        def arm_view(classes):
            classes = set(classes)
            rejected, codes, by_stage = [], {}, {}
            for entry, errors in errors_by_entry:
                stage = by_stage.setdefault(
                    entry.get("stage", "?"), {"artifacts": 0, "rejected": 0})
                stage["artifacts"] += 1
                hit = [code for check, code in errors if check in classes]
                if hit:
                    rejected.append(entry.get("artifact_id") or id(entry))
                    stage["rejected"] += 1
                    for code in set(hit):
                        codes[code] = codes.get(code, 0) + 1
            for stage in by_stage.values():
                stage["rejection_rate"] = round(
                    stage["rejected"] / (stage["artifacts"] or 1), 4)
            return {
                "artifacts": len(first),
                "rejected": len(rejected),
                "rejection_rate": round(len(rejected) / (len(first) or 1), 4),
                "codes": dict(sorted(codes.items(), key=lambda kv: -kv[1])),
                "by_stage": by_stage,
                "_rejected_ids": set(rejected),
            }

        arms = {name: arm_view(classes)
                for name, classes in INVARIANT_SETS.items()}

        # What each class adds on top of the others. A pair whose marginal set
        # is empty is a pair of redundant invariants.
        marginal = {}
        for smaller, larger in (("V", "VL"), ("V", "VC"),
                                ("VL", "VLC"), ("VC", "VLC")):
            added = arms[larger]["_rejected_ids"] - arms[smaller]["_rejected_ids"]
            gained = set(arms[larger]["codes"]) - set(arms[smaller]["codes"])
            marginal[f"{larger} over {smaller}"] = {
                "artifacts_newly_rejected": len(added),
                "codes_only_here": sorted(gained),
            }

        for arm in arms.values():
            arm.pop("_rejected_ids")
        return {"basis_arm": self.arm, "arms": arms, "marginal": marginal}

    def source_summary(self):
        """Per-database retrieval totals across every Search-stage packet.

        ``requests`` is how many packets named the source, ``answered`` how many
        it returned at least one candidate for, and ``candidates`` the total it
        returned. A source with ``answered == 0`` was unavailable for the whole
        run, which silently reduces the pipeline to its remaining sources.
        """
        summary = {}
        for entry in self.entries:
            if entry.get("stage") != SEARCH or entry.get("attempt", 0) != 0:
                continue
            for source, returned in (entry.get("sources") or {}).items():
                row = summary.setdefault(
                    source, {"requests": 0, "answered": 0, "candidates": 0})
                row["requests"] += 1
                row["candidates"] += int(returned or 0)
                if returned:
                    row["answered"] += 1
        for row in summary.values():
            row["unavailable"] = row["requests"] > 0 and row["answered"] == 0
        return summary

    def attrition_summary(self):
        """What retrieval discarded before any stage evaluated an artifact.

        A survival curve that starts at the packet has already lost its
        denominator: the publications tau rejected and the packet cap set aside
        never appear on it, so its first point is a survivor count presented as a
        total. This is the missing segment -- candidates retrieved, how many
        cleared the relevance threshold, how many the cap then kept -- with the
        two causes separated, because one is a judgement about the publication and
        the other is a display limit.
        """
        total = {"requests": 0, "retrieved": 0, "merged": 0, "candidates": 0,
                 "above_threshold": 0, "kept": 0}
        unidentifiable_by_source = {}
        for entry in self.entries:
            if entry.get("stage") != SEARCH or entry.get("attempt", 0) != 0:
                continue
            attrition = entry.get("attrition")
            if not isinstance(attrition, dict):
                continue
            total["requests"] += 1
            for key in ("retrieved", "candidates", "above_threshold", "kept"):
                total[key] += int(attrition.get(key) or 0)
            # Logs written before the identifier partition existed have no
            # `merged`; for those the merged count is the candidate count, which
            # reports no unidentifiable loss rather than inventing one.
            total["merged"] += int(
                attrition.get("merged", attrition.get("candidates")) or 0)
            for source, count in (attrition.get("unidentifiable_by_source")
                                  or {}).items():
                unidentifiable_by_source[source] = (
                    unidentifiable_by_source.get(source, 0) + int(count or 0))

        # Four causes, kept apart because they mean different things: the same
        # paper returned by two sources; a paper this system cannot reference at
        # all, because everything downstream is keyed by PubMed identifier; a
        # paper judged not relevant enough; and a paper never judged because it
        # ranked below a display cut.
        total["cut_by_deduplication"] = total["retrieved"] - total["merged"]
        total["cut_by_unidentifiable"] = total["merged"] - total["candidates"]
        total["unidentifiable_by_source"] = unidentifiable_by_source
        total["cut_by_threshold"] = total["candidates"] - total["above_threshold"]
        total["cut_by_budget"] = total["above_threshold"] - total["kept"]
        total["survival_rate"] = (
            round(total["kept"] / total["retrieved"], 4)
            if total["retrieved"] else None)
        return total

    def repair_summary(self):
        """What the revision round actually did, across the run.

        The alpha claim is that enforcement happened at run time, not that a
        metric was defined, so the log has to show the repairs themselves: how
        many rejected artifacts a revision fixed, how many it only improved, how
        many it failed to improve, and -- the part a pass/fail bit cannot carry
        -- which violations the repair introduced that were not there before.
        """
        first, revisions = {}, []
        for entry in self.entries:
            key = entry.get("artifact_id") or id(entry)
            if entry.get("attempt", 0) == 0:
                first.setdefault(key, entry)
            else:
                revisions.append(entry)

        summary = {
            "artifacts": len(first),
            "passed_first_attempt": sum(1 for e in first.values() if e["passed"]),
            "revised": len({e.get("artifact_id") for e in revisions}),
            "outcome": {"passed": 0, "improved": 0, "rejected": 0},
            "codes_introduced": {},
            "codes_resolved": {},
        }
        for entry in revisions:
            outcome = entry.get("repair_outcome")
            if outcome in summary["outcome"]:
                summary["outcome"][outcome] += 1
            for log_key, bucket in (("new_codes", "codes_introduced"),
                                    ("resolved_codes", "codes_resolved")):
                for code in entry.get(log_key) or ():
                    summary[bucket][code] = summary[bucket].get(code, 0) + 1
        for bucket in ("codes_introduced", "codes_resolved"):
            summary[bucket] = dict(sorted(summary[bucket].items(),
                                          key=lambda kv: -kv[1]))
        return summary

    def violation_counts(self):
        """How often each violation code fired, most frequent first."""
        counts = {}
        for entry in self.entries:
            for violation in entry.get("violations", []):
                counts[violation["code"]] = counts.get(violation["code"], 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))
