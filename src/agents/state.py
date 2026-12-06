"""Shared Structured Evidence State S.

S is the single carrier of biomedical content between agents. It holds the
seven components the method requires:

  entities            normalized biomedical entities, identified by CURIE
  associations        typed, directed relations between entities
  evidence            supporting publications, ACCEPTED by the Reasoning Agent
  claims              synthesized statements, each linked to its support
  protein_functions   per-protein function records with their own provenance
  interactions        protein association records, typed functional vs physical
  requests            the structured requests q that produced everything above

plus ``gaps``: unresolved evidence gaps, which drive the next round of
retrieval.

Provenance is not a separate table but an attribute carried by every record
that originates outside the run: which resource produced it, under which
request, and with what score. A claim therefore resolves to its evidence, and
evidence resolves to a publication identifier and the request that retrieved it.

The state advances only by applying a delta:

    S^(t+1) = S^(t) (+) dS^(t)

``apply`` merges a :class:`StateDelta` by identifier -- adding new records and
revising existing ones -- and increments ``version``. Nothing else mutates the
state, so every change is attributable to one delta.

Retrieved publications are deliberately NOT admitted here on retrieval. A
candidate packet B_q is an artifact passed between the Search and Reasoning
agents; a publication becomes :class:`Evidence` in S only when the Reasoning
Agent accepts it, with the stance it takes toward the hypothesis recorded.

Depends only on the standard library, so it can be imported by the gate, by
offline post-processing and by tests without pulling in torch / transformers.
"""

import json
import re

from dataclasses import dataclass, field, asdict

from .utils.source_taxonomy import (
    classify_term,
    GROUP_BIOPROCESS,
    GROUP_CELLULAR_COMPONENT,
    GROUP_COMPLEX,
    GROUP_DISEASE,
    GROUP_EXPRESSION,
    GROUP_MOLECULAR_FUNCTION,
    GROUP_OTHER,
    GROUP_PATHWAY,
    GROUP_PHENOTYPE,
    GROUP_REGULATORY,
)

SCHEMA_VERSION = "bioinsight-state/1"

# ── Biolink vocabulary ───────────────────────────────────────────────────────
# Categories and predicates are drawn from the Biolink model so the state can be
# joined against external knowledge graphs.

CATEGORY_GENE = "biolink:Gene"
CATEGORY_DISEASE = "biolink:Disease"
CATEGORY_DRUG = "biolink:ChemicalEntity"
CATEGORY_PUBLICATION = "biolink:Publication"
CATEGORY_NAMED_THING = "biolink:NamedThing"

# Enrichment-term group -> Biolink category. The groups themselves come from
# source_taxonomy, which stays the single source of truth for classification.
CATEGORY_FOR_GROUP = {
    GROUP_PATHWAY: "biolink:Pathway",
    GROUP_BIOPROCESS: "biolink:BiologicalProcess",
    GROUP_MOLECULAR_FUNCTION: "biolink:MolecularActivity",
    GROUP_CELLULAR_COMPONENT: "biolink:CellularComponent",
    GROUP_PHENOTYPE: "biolink:PhenotypicFeature",
    GROUP_EXPRESSION: "biolink:AnatomicalEntity",
    GROUP_DISEASE: CATEGORY_DISEASE,
    GROUP_REGULATORY: "biolink:BiologicalEntity",
    GROUP_COMPLEX: "biolink:MacromolecularComplex",
    GROUP_OTHER: CATEGORY_NAMED_THING,
}

PREDICATE_PARTICIPATES_IN = "biolink:participates_in"
PREDICATE_HAS_PHENOTYPE = "biolink:has_phenotype"
PREDICATE_EXPRESSED_IN = "biolink:expressed_in"
PREDICATE_ASSOCIATED_WITH_CONDITION = "biolink:gene_associated_with_condition"
PREDICATE_INTERACTS_WITH = "biolink:interacts_with"
PREDICATE_PHYSICALLY_INTERACTS_WITH = "biolink:physically_interacts_with"
PREDICATE_AFFECTS = "biolink:affects"
PREDICATE_RELATED_TO = "biolink:related_to"
PREDICATE_TREATS = "biolink:treats"

# Clinical stage as an ordinal. The source reports a string; a projection that
# wants to rank or threshold drug edges needs a number, and deriving it in one
# place keeps the renderer and the gate from deriving it differently.
CLINICAL_PHASE = {
    "APPROVAL": 4, "PHASE_4": 4, "PHASE_3": 3, "PHASE_2_3": 3,
    "PHASE_2": 2, "PHASE_1_2": 2, "PHASE_1": 1, "EARLY_PHASE_1": 1,
    "PHASE_0": 0, "UNKNOWN": 0, "": 0,
}

# Action types that state a direction of effect. A drug that merely binds is an
# adjacency; one that inhibits or agonises is a directed edge, and the two must
# not be recorded as the same relation.
_DIRECTIONAL_ACTIONS = (
    "INHIBITOR", "AGONIST", "ANTAGONIST", "ACTIVATOR", "BLOCKER",
    "MODULATOR", "DISRUPTOR", "DEGRADER", "SUPPRESSOR", "STABILISER",
    "STABILIZER", "OPENER", "PARTIAL AGONIST", "INVERSE AGONIST",
)

# How a gene relates to a term of each evidence group.
PREDICATE_FOR_GROUP = {
    GROUP_PATHWAY: PREDICATE_PARTICIPATES_IN,
    GROUP_BIOPROCESS: PREDICATE_PARTICIPATES_IN,
    GROUP_MOLECULAR_FUNCTION: PREDICATE_PARTICIPATES_IN,
    GROUP_CELLULAR_COMPONENT: PREDICATE_RELATED_TO,
    GROUP_PHENOTYPE: PREDICATE_HAS_PHENOTYPE,
    GROUP_EXPRESSION: PREDICATE_EXPRESSED_IN,
    GROUP_DISEASE: PREDICATE_ASSOCIATED_WITH_CONDITION,
    GROUP_REGULATORY: PREDICATE_RELATED_TO,
    GROUP_COMPLEX: PREDICATE_PARTICIPATES_IN,
    GROUP_OTHER: PREDICATE_RELATED_TO,
}

# An interaction record is one of these. Keeping them distinct in the data is
# what stops a functional association being narrated as direct physical binding.
INTERACTION_FUNCTIONAL = "functional_association"
INTERACTION_PHYSICAL = "physical_interaction"

# STRING evidence channels that establish a physical interaction rather than a
# functional association.
_PHYSICAL_CHANNELS = ("experiments", "experimental", "database", "binding")

# The stance an accepted publication takes toward the hypothesis it was
# retrieved for.
STANCE_SUPPORTS = "supports"
STANCE_CONTRADICTS = "contradicts"
STANCE_QUALIFIES = "qualifies"
STANCES = (STANCE_SUPPORTS, STANCE_CONTRADICTS, STANCE_QUALIFIES)

CERTAINTY_LEVELS = ("high", "moderate", "low")

# Request types the method organises retrieval around.
REQUEST_PATHWAY = "pathway"
REQUEST_INTERACTION = "interaction"
REQUEST_TARGET_DRUG = "target_drug"
REQUEST_TYPES = (REQUEST_PATHWAY, REQUEST_INTERACTION, REQUEST_TARGET_DRUG)

# A claim's ``evidence_status``: the protein's function record holds no publication,
# so the claim's lack of evidence is a fact about the record, not a citation missed.
EVIDENCE_NO_PUBLICATION = "no_publication"


# ── CURIE normalization ──────────────────────────────────────────────────────
# A locally minted identifier is prefixed BIOINSIGHT so it is never mistaken for
# a resolvable ontology term.
LOCAL_PREFIX = "BIOINSIGHT"

_TERM_PREFIX_MAP = {
    "REAC": "REACT",
    "WP": "WIKIPATHWAYS",
    "KEGG": "KEGG.PATHWAY",
}


def slug(text):
    """Filesystem- and identifier-safe form of a free-text label."""
    value = re.sub(r"[^a-z0-9]+", "-", str(text or "").strip().lower())
    return value.strip("-") or "unknown"


def gene_curie(symbol, ensembl_id=None):
    """Normalized identifier for a gene or gene product.

    g:Profiler resolves every query gene to an Ensembl identifier; when that is
    available it is authoritative. A bare symbol is ambiguous, so it is minted
    under the local prefix rather than presented as an ontology term.
    """
    if ensembl_id and str(ensembl_id).upper().startswith("ENSG"):
        return f"ENSEMBL:{str(ensembl_id).strip()}"
    return f"{LOCAL_PREFIX}.SYMBOL:{str(symbol).strip().upper()}"


def disease_curie(name, ontology_id=None):
    """Normalized identifier for the disease under study."""
    if ontology_id:
        return str(ontology_id).strip()
    return f"{LOCAL_PREFIX}.DISEASE:{slug(name)}"


def term_curie(native):
    """Normalized identifier for a g:Profiler enrichment term.

    ``REAC:R-HSA-112310`` becomes ``REACT:R-HSA-112310`` and ``WP:WP4966``
    becomes ``WIKIPATHWAYS:WP4966``; GO, HP and CORUM identifiers are already
    well-formed CURIEs and pass through unchanged.
    """
    native = str(native or "").strip()
    if not native:
        return f"{LOCAL_PREFIX}.TERM:unknown"
    if ":" not in native:
        return f"{LOCAL_PREFIX}.TERM:{slug(native)}"
    prefix, local = native.split(":", 1)
    return f"{_TERM_PREFIX_MAP.get(prefix.upper(), prefix)}:{local}"


def publication_curie(pmid):
    """Normalized identifier for a publication."""
    raw = str(pmid or "").strip()
    if raw.upper().startswith("PMID:"):
        return f"PMID:{raw.split(':', 1)[1].strip()}"
    return f"PMID:{raw}" if raw and raw.upper() != "N/A" else ""


def drug_curie(name, chembl_id=None):
    """Normalized identifier for a drug or chemical entity."""
    if chembl_id:
        return f"CHEMBL.COMPOUND:{str(chembl_id).strip()}"
    return f"{LOCAL_PREFIX}.DRUG:{slug(name)}"


def request_id(request_type, key):
    return f"RQ:{request_type}:{slug(key)}"


def evidence_id(source_request_id, publication_id):
    """Evidence is scoped to the request it was accepted under.

    The same publication accepted for two different hypotheses is two evidence
    records, because the stance it takes may differ.
    """
    return f"EV:{source_request_id}:{publication_id}"


def candidate_id(source_request_id, publication_id):
    """A candidate is scoped to the request that retrieved it, like evidence."""
    return f"CD:{source_request_id}:{publication_id}"


def association_id(subject, predicate, obj):
    return f"AS:{subject}|{predicate}|{obj}"


def interaction_id(protein_a, protein_b):
    first, second = sorted([protein_a, protein_b])
    return f"IX:{first}|{second}"


def drug_target_id(drug_curie_value, gene_curie_value):
    """Stable identifier for one drug-target edge."""
    return f"DT:{drug_curie_value}|{gene_curie_value}"


def claim_id(source_request_id, index):
    return f"CL:{source_request_id}:{index}"


def function_record_id(entity_curie):
    return f"FN:{entity_curie}"


def gap_id(source_request_id, index):
    return f"GP:{source_request_id}:{index}"


# ── Records ──────────────────────────────────────────────────────────────────

@dataclass
class Entity:
    """A normalized biomedical entity."""

    curie: str
    category: str
    label: str = ""
    xrefs: list = field(default_factory=list)
    attributes: dict = field(default_factory=dict)

    @property
    def id(self):
        return self.curie


@dataclass
class Request:
    """A structured evidence request q."""

    id: str
    type: str
    disease: str
    payload: dict = field(default_factory=dict)
    iteration: int = 0


@dataclass
class Evidence:
    """A publication ACCEPTED as support, with the stance it takes."""

    id: str
    publication_id: str
    stance: str = STANCE_SUPPORTS
    title: str = ""
    journal: str = ""
    year: str = ""
    relevance_score: float = 0.0
    # K, E, C, J and Phi's weights, as f(q,a) was actually computed. The scalar
    # alone cannot be checked: it cannot say whether a low score came from weak
    # topical agreement or from a missing citation count.
    components: dict = field(default_factory=dict)
    request_id: str = ""
    retrieved_from: str = ""

    @property
    def pmid(self):
        return self.publication_id.split(":", 1)[-1] if self.publication_id else ""


@dataclass
class Candidate:
    """A publication retrieved for a request, with the score it received.

    Deliberately not an Evidence record. Evidence is a publication the Reasoning
    Agent ACCEPTED as support; a candidate the relevance threshold rejected, or
    one a display budget ranked below the cut, was never accepted, and filing it
    as evidence would make "retrieved" and "used" indistinguishable.

    Kept in S so the retrieval survival curve is derivable from the state itself
    rather than only from the gate log, and so the components of f(q,a) survive
    for every publication that was scored -- including the ones that did not make
    it, which is exactly where a threshold's effect can be checked.

    Prose is not stored. A PubMed identifier is a complete external handle to the
    publication, so nothing about it is lost by holding the identifier and the
    score; what would be lost is how the score was reached, and that is here.
    """

    id: str
    publication_id: str
    request_id: str = ""
    score: float = 0.0
    components: dict = field(default_factory=dict)
    retained: bool = False
    # "threshold" when f(q,a) < tau, "budget" when it ranked below the packet
    # cap, empty when the candidate was retained.
    rejected_by: str = ""
    retrieved_from: str = ""

    @property
    def pmid(self):
        return self.publication_id.split(":", 1)[-1] if self.publication_id else ""


@dataclass
class Association:
    """A typed, directed relation between two entities."""

    id: str
    subject: str
    predicate: str
    object: str
    qualifiers: dict = field(default_factory=dict)
    evidence_ids: list = field(default_factory=list)
    provenance: dict = field(default_factory=dict)


@dataclass
class Claim:
    """A synthesized statement, linked to the evidence that supports it."""

    id: str
    text: str
    certainty: str = "moderate"
    association_ids: list = field(default_factory=list)
    evidence_ids: list = field(default_factory=list)
    request_id: str = ""
    contradicting_claim_ids: list = field(default_factory=list)
    qualifiers: dict = field(default_factory=dict)


@dataclass
class ProteinFunctionRecord:
    """A per-protein function statement with its own species and provenance."""

    id: str
    entity_curie: str
    description: str = ""
    organism: str = ""
    # Non-empty when the source states the function only under a condition, e.g.
    # "Microbial infection". Kept so a conditional annotation cannot be read out
    # of the state as an unconditional one.
    condition: str = ""
    evidence_ids: list = field(default_factory=list)
    publication_ids: list = field(default_factory=list)
    source: str = ""


@dataclass
class InteractionRecord:
    """A protein association, typed functional or physical.

    ``interaction_type`` is derived from the evidence channels rather than
    asserted, so a functional association can never be recorded as a physical
    interaction by default.
    """

    id: str
    subject: str
    object: str
    score: float = 0.0
    evidence_channels: list = field(default_factory=list)
    interaction_type: str = INTERACTION_FUNCTIONAL
    source: str = ""

    @staticmethod
    def type_for_channels(channels):
        blob = " ".join(str(c) for c in (channels or [])).lower()
        if any(token in blob for token in _PHYSICAL_CHANNELS):
            return INTERACTION_PHYSICAL
        return INTERACTION_FUNCTIONAL


@dataclass
class DrugTargetRecord:
    """A drug's action on a protein, with the direction and stage its source reports.

    ``action_type`` is read from the mechanism of action and ``max_phase`` from
    the clinical stage, rather than either being inferred -- so a compound that
    merely binds a target is never recorded as inhibiting it, and a phase-1
    candidate is never recorded as a treatment. Same discipline as
    :class:`InteractionRecord`: the relation's type is derived from its
    evidence, never asserted alongside it.

    ``indications`` are the diseases the drug is studied or approved for. They
    are usually *not* the disease under analysis, and that is the point: a drug
    reached through a disease-associated protein but indicated elsewhere is a
    repurposing hypothesis, and the path that states it is three hops long.
    """

    id: str
    subject: str                 # drug curie
    object: str                  # gene curie
    action_type: str = ""
    max_phase: int = 0
    stage_label: str = ""
    drug_type: str = ""
    mechanism: str = ""
    indications: list = field(default_factory=list)
    # How many indications the source reported, against however many the display
    # budget let through. Without it a truncated list is indistinguishable from
    # a short one, and the gate cannot tell a declared omission from a loss.
    indications_total: int = 0
    source: str = "OpenTargets"

    @staticmethod
    def phase_for_stage(stage):
        """The ordinal for a source's stage string, 0 when it states nothing."""
        return CLINICAL_PHASE.get(str(stage or "").strip().upper(), 0)

    @staticmethod
    def directional(action_type):
        """Whether this action states a direction of effect."""
        blob = str(action_type or "").strip().upper()
        return any(token in blob for token in _DIRECTIONAL_ACTIONS)

    @property
    def predicate(self):
        return (PREDICATE_AFFECTS if self.directional(self.action_type)
                else PREDICATE_INTERACTS_WITH)


@dataclass
class Gap:
    """An unresolved evidence gap, which may drive the next retrieval round.

    ``targeted_at_iteration`` is -1 until a search-reasoning round is spent on
    this gap, so a question that retrieval failed to answer is not queried again
    and again while genuinely new gaps go unpursued.
    """

    id: str
    description: str
    request_type: str = REQUEST_PATHWAY
    payload: dict = field(default_factory=dict)
    raised_at_version: int = 0
    resolved: bool = False
    targeted_at_iteration: int = -1


# Collection name -> record class. Drives merging and (de)serialization, so a
# new component is added in one place.
_COLLECTIONS = {
    "entities": Entity,
    "requests": Request,
    "evidence": Evidence,
    "candidates": Candidate,
    "associations": Association,
    "claims": Claim,
    "protein_functions": ProteinFunctionRecord,
    "interactions": InteractionRecord,
    "drug_targets": DrugTargetRecord,
    "gaps": Gap,
}


@dataclass
class StateDelta:
    """dS: records to add to, or revise in, the state."""

    entities: list = field(default_factory=list)
    requests: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    candidates: list = field(default_factory=list)
    associations: list = field(default_factory=list)
    claims: list = field(default_factory=list)
    protein_functions: list = field(default_factory=list)
    interactions: list = field(default_factory=list)
    drug_targets: list = field(default_factory=list)
    gaps: list = field(default_factory=list)
    note: str = ""

    def add(self, *records):
        """Route records to their collection by type."""
        by_class = {cls: name for name, cls in _COLLECTIONS.items()}
        for record in records:
            if record is None:
                continue
            name = by_class.get(type(record))
            if name is None:
                raise TypeError(f"{type(record).__name__} is not a state record")
            getattr(self, name).append(record)
        return self

    def is_empty(self):
        return not any(getattr(self, name) for name in _COLLECTIONS)

    def counts(self):
        return {name: len(getattr(self, name))
                for name in _COLLECTIONS if getattr(self, name)}


@dataclass
class EvidenceState:
    """The shared structured evidence state S."""

    disease: str = ""
    disease_curie: str = ""
    version: int = 0
    iteration: int = 0
    # Run-level context: cohort sizes, significance level, total enriched term
    # count. Carried in S so a projection never has to scrape it back out of a
    # rendered report.
    attributes: dict = field(default_factory=dict)
    entities: dict = field(default_factory=dict)
    requests: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    candidates: dict = field(default_factory=dict)
    associations: dict = field(default_factory=dict)
    claims: dict = field(default_factory=dict)
    protein_functions: dict = field(default_factory=dict)
    interactions: dict = field(default_factory=dict)
    drug_targets: dict = field(default_factory=dict)
    gaps: dict = field(default_factory=dict)
    history: list = field(default_factory=list)

    # ---- advancing the state -------------------------------------------
    def apply(self, delta):
        """S^(t+1) = S^(t) (+) dS. Adds or revises by id and bumps ``version``."""
        if delta is None or delta.is_empty():
            return self
        revisions = []
        for name in _COLLECTIONS:
            collection = getattr(self, name)
            for record in getattr(delta, name):
                previous = collection.get(record.id)
                if previous is not None and previous != record:
                    revisions.append({"collection": name, "id": record.id,
                                      "previous": asdict(previous)})
                collection[record.id] = record
        self.version += 1
        self.history.append({
            "version": self.version,
            "iteration": self.iteration,
            "counts": delta.counts(),
            **({"revisions": revisions} if revisions else {}),
            "note": delta.note,
        })
        return self

    # ---- reading -------------------------------------------------------
    def entity(self, curie):
        return self.entities.get(curie)

    def entities_of(self, category):
        return [e for e in self.entities.values() if e.category == category]

    def genes(self):
        return self.entities_of(CATEGORY_GENE)

    def publication_ids(self):
        """Every publication identifier admitted as accepted evidence."""
        return {e.publication_id for e in self.evidence.values() if e.publication_id}

    def pmids(self):
        return {e.pmid for e in self.evidence.values() if e.pmid}

    def held_identifiers(self):
        """Every identifier S* holds, whatever category it holds it under.

        The introduction check asks whether a projection rendered an identifier
        the state cannot account for. "Is this an enrichment term" is a
        different question, and answering the first with the second produces
        false positives as soon as two sources share an identifier namespace --
        which they do: drug indications arrive as a mix of MONDO, EFO, HP and
        GO, and g:Profiler's enrichment terms are GO and HP as well. A phenotype
        code the state holds as a drug indication is held by the state; saying
        otherwise reports a fabrication that did not happen.

        Coverage is unaffected: what a projection is *required* to carry is
        still the ranked term set, not this.
        """
        return set(self.entities) | set(self.term_natives())

    def term_curies(self):
        """Identifiers of every enrichment term entity in the state."""
        gene_like = {CATEGORY_GENE, CATEGORY_DISEASE, CATEGORY_DRUG,
                     CATEGORY_PUBLICATION}
        return {e.curie for e in self.entities.values()
                if e.category not in gene_like}

    def term_natives(self):
        """Enrichment term identifiers in the source vocabulary (``REAC:...``).

        A rendered report and interface carry the raw g:Profiler identifier, so
        this is what a projection is checked against when the validation context
        is the state rather than the upstream text.
        """
        return {e.attributes.get("native") for e in self.entities.values()
                if e.attributes.get("native")}

    def terms(self, groups=None):
        """Enrichment term entities, optionally restricted to evidence groups.

        Ordered by the ranking cost the planner assigned (lower is better), then
        by p-value, so a projection renders them in the state's own order.
        """
        selected = [e for e in self.entities.values()
                    if e.attributes.get("evidence_group")
                    and (groups is None
                         or e.attributes["evidence_group"] in groups)]

        def key(entity):
            score = entity.attributes.get("score")
            p_value = entity.attributes.get("p_value")
            return (float(score) if score is not None else float("inf"),
                    float(p_value) if p_value is not None else float("inf"))

        return sorted(selected, key=key)

    def candidate_attrition(self):
        """How many scored candidates survived, and what removed the rest.

        Derivable from S alone, so the curve does not depend on the gate log
        having been kept. ``by_reason`` is why a candidate did not survive:
        ``threshold`` means f(q,a) judged it below tau, ``budget`` means it was
        never judged against anything, only ranked below a display cut.
        """
        by_reason = {}
        retained = 0
        for candidate in self.candidates.values():
            if candidate.retained:
                retained += 1
                continue
            reason = candidate.rejected_by or "unspecified"
            by_reason[reason] = by_reason.get(reason, 0) + 1
        return {
            "scored": len(self.candidates),
            "retained": retained,
            "by_reason": dict(sorted(by_reason.items(), key=lambda kv: -kv[1])),
        }

    def candidates_for_request(self, request_id):
        return [c for c in self.candidates.values()
                if c.request_id == request_id]

    def genes_for_term(self, term_curie):
        """Gene entities typed as associated with a term, in insertion order."""
        curies = [a.subject for a in self.associations.values()
                  if a.object == term_curie and a.subject in self.entities
                  and self.entities[a.subject].category == CATEGORY_GENE]
        seen, out = set(), []
        for curie in curies:
            if curie not in seen:
                seen.add(curie)
                out.append(self.entities[curie])
        return out

    def claims_for_term(self, term_curie):
        return [c for c in self.claims.values()
                if c.qualifiers.get("term") == term_curie]

    def interactions_among(self, curies):
        """Interaction records whose endpoints both lie in ``curies``."""
        members = set(curies)
        return [i for i in self.interactions.values()
                if i.subject in members and i.object in members]

    def evidence_for_request(self, source_request_id):
        return [e for e in self.evidence.values()
                if e.request_id == source_request_id]

    def claims_for_request(self, source_request_id):
        return [c for c in self.claims.values()
                if c.request_id == source_request_id]

    def open_gaps(self):
        return [g for g in self.gaps.values() if not g.resolved]

    def critical_gaps(self):
        """Open gaps no search-reasoning round has been spent on yet.

        These are the requests Q^(t+1) is built from. The loop terminates when
        this is empty, which is the "no additional critical request is produced"
        condition.
        """
        return [g for g in self.gaps.values()
                if not g.resolved and g.targeted_at_iteration < 0]

    def unresolved_references(self):
        """Dangling links: ids referenced by a record but absent from S.

        This is what the gate's L check consumes when the validation context is
        the state itself rather than a single evidence packet.
        """
        dangling = []
        for association in self.associations.values():
            for endpoint in (association.subject, association.object):
                if endpoint not in self.entities:
                    dangling.append(("association", association.id, endpoint))
            for eid in association.evidence_ids:
                if eid not in self.evidence:
                    dangling.append(("association", association.id, eid))
        for claim in self.claims.values():
            for eid in claim.evidence_ids:
                if eid not in self.evidence:
                    dangling.append(("claim", claim.id, eid))
            for aid in claim.association_ids:
                if aid not in self.associations:
                    dangling.append(("claim", claim.id, aid))
        for record in self.protein_functions.values():
            if record.entity_curie not in self.entities:
                dangling.append(("protein_function", record.id, record.entity_curie))
        for interaction in self.interactions.values():
            for endpoint in (interaction.subject, interaction.object):
                if endpoint not in self.entities:
                    dangling.append(("interaction", interaction.id, endpoint))
        return dangling

    def summary(self):
        counts = {name: len(getattr(self, name)) for name in _COLLECTIONS}
        counts["version"] = self.version
        return counts

    # ---- serialization -------------------------------------------------
    def to_dict(self):
        payload = {
            "schema": SCHEMA_VERSION,
            "disease": self.disease,
            "disease_curie": self.disease_curie,
            "version": self.version,
            "iteration": self.iteration,
            "attributes": self.attributes,
            "history": self.history,
        }
        for name in _COLLECTIONS:
            payload[name] = [asdict(r) for r in getattr(self, name).values()]
        return payload

    @classmethod
    def from_dict(cls, payload):
        state = cls(
            disease=payload.get("disease", ""),
            disease_curie=payload.get("disease_curie", ""),
            version=payload.get("version", 0),
            iteration=payload.get("iteration", 0),
            attributes=payload.get("attributes", {}),
            history=payload.get("history", []),
        )
        for name, record_cls in _COLLECTIONS.items():
            collection = getattr(state, name)
            for row in payload.get(name, []):
                record = record_cls(**row)
                collection[record.id] = record
        return state

    def save(self, path):
        with open(path, "w") as handle:
            json.dump(self.to_dict(), handle, indent=2, default=str)
        return path

    @classmethod
    def load(cls, path):
        with open(path) as handle:
            return cls.from_dict(json.load(handle))


# ── Builders ─────────────────────────────────────────────────────────────────
# Helpers that turn pipeline data into records, so call sites stay readable and
# identifier minting happens in exactly one place.

def initial_state(disease_name, protein_symbols, ensembl_by_symbol=None,
                  disease_ontology_id=None, protein_records=None,
                  attributes=None):
    """S^(0): the disease and its candidate proteins, before any retrieval.

    ``protein_records`` carries the observed association signal z per protein
    (hazard ratio, p-value, definition) so the signal that motivated the run is
    part of the state rather than only of the input file.
    """
    ensembl_by_symbol = ensembl_by_symbol or {}
    protein_records = protein_records or {}
    curie = disease_curie(disease_name, disease_ontology_id)
    state = EvidenceState(disease=disease_name, disease_curie=curie,
                          attributes=dict(attributes or {}))
    delta = StateDelta(note="initial state")
    delta.add(Entity(curie=curie, category=CATEGORY_DISEASE, label=disease_name))
    for symbol in protein_symbols:
        symbol = str(symbol).strip()
        if not symbol:
            continue
        ensembl = ensembl_by_symbol.get(symbol)
        delta.add(Entity(
            curie=gene_curie(symbol, ensembl),
            category=CATEGORY_GENE,
            label=symbol,
            xrefs=[f"{LOCAL_PREFIX}.SYMBOL:{symbol.upper()}"] if ensembl else [],
            attributes={"symbol": symbol, **(protein_records.get(symbol) or {})},
        ))
    return state.apply(delta)


def revised_gap(gap, **changes):
    """A copy of a gap with fields changed, for inclusion in a delta."""
    return Gap(
        id=gap.id,
        description=gap.description,
        request_type=gap.request_type,
        payload=dict(gap.payload),
        raised_at_version=gap.raised_at_version,
        resolved=changes.get("resolved", gap.resolved),
        targeted_at_iteration=changes.get(
            "targeted_at_iteration", gap.targeted_at_iteration),
    )


def revised_entity(state, curie, **attributes):
    """A copy of an entity with extra attributes, for inclusion in a delta.

    The state is only ever advanced by applying a delta, so revising a record
    means emitting a revised copy rather than mutating the stored one.
    """
    existing = state.entity(curie)
    if existing is None:
        return None
    return Entity(
        curie=existing.curie,
        category=existing.category,
        label=existing.label,
        xrefs=list(existing.xrefs),
        attributes={**existing.attributes, **attributes},
    )


def term_entity(native, name, source, description="", attributes=None):
    """Entity for one g:Profiler enrichment term, classified by its resource."""
    group, label = classify_term(source, native)
    return Entity(
        curie=term_curie(native),
        category=CATEGORY_FOR_GROUP.get(group, CATEGORY_NAMED_THING),
        label=name,
        xrefs=[native] if native else [],
        attributes={
            "native": native,
            "evidence_group": group,
            "evidence_label": label,
            "description": description,
            **(attributes or {}),
        },
    )


def enrichment_association(gene_entity, term, source, p_value=None,
                           source_request=""):
    """gene --participates_in--> term, typed by the term's evidence group."""
    group, _ = classify_term(source, term.attributes.get("native", ""))
    predicate = PREDICATE_FOR_GROUP.get(group, PREDICATE_RELATED_TO)
    return Association(
        id=association_id(gene_entity.curie, predicate, term.curie),
        subject=gene_entity.curie,
        predicate=predicate,
        object=term.curie,
        qualifiers={"evidence_group": group},
        provenance={"source": "g:Profiler", "p_value": p_value,
                    "request_id": source_request},
    )


def accepted_evidence(publication, source_request_id, stance=STANCE_SUPPORTS,
                      retrieved_from=""):
    """An Evidence record for a publication the Reasoning Agent accepted."""
    publication_id = publication_curie(publication.get("PMID"))
    if not publication_id:
        return None
    if stance not in STANCES:
        stance = STANCE_SUPPORTS
    return Evidence(
        id=evidence_id(source_request_id, publication_id),
        publication_id=publication_id,
        stance=stance,
        title=publication.get("Title", ""),
        journal=publication.get("Journal", ""),
        year=str(publication.get("Publication Date", "")),
        relevance_score=float(publication.get("relevance_score", 0.0) or 0.0),
        components=dict(publication.get("relevance_components") or {}),
        request_id=source_request_id,
        retrieved_from=retrieved_from or publication.get("Source", ""),
    )


def scored_candidate(publication, source_request_id, retained,
                     rejected_by="", components=None):
    """A Candidate record for a publication that was scored for one request."""
    publication_id = publication_curie(publication.get("PMID"))
    if not publication_id:
        return None
    return Candidate(
        id=candidate_id(source_request_id, publication_id),
        publication_id=publication_id,
        request_id=source_request_id,
        score=float(publication.get("relevance_score", 0.0) or 0.0),
        components=dict(components
                        or publication.get("relevance_components") or {}),
        retained=bool(retained),
        rejected_by="" if retained else str(rejected_by or ""),
        retrieved_from=publication.get("Source", ""),
    )


def interaction_record(protein_a, protein_b, score, channels, source="STRING"):
    """A protein association, typed from its evidence channels."""
    channel_list = [c.strip() for c in str(channels or "").split(",") if c.strip()]
    return InteractionRecord(
        id=interaction_id(protein_a, protein_b),
        subject=protein_a,
        object=protein_b,
        score=float(score or 0.0),
        evidence_channels=channel_list,
        interaction_type=InteractionRecord.type_for_channels(channel_list),
        source=source,
    )


def interaction_association(record):
    """The typed association implied by an interaction record."""
    predicate = (PREDICATE_PHYSICALLY_INTERACTS_WITH
                 if record.interaction_type == INTERACTION_PHYSICAL
                 else PREDICATE_INTERACTS_WITH)
    return Association(
        id=association_id(record.subject, predicate, record.object),
        subject=record.subject,
        predicate=predicate,
        object=record.object,
        qualifiers={"interaction_type": record.interaction_type,
                    "evidence_channels": record.evidence_channels},
        provenance={"source": record.source, "score": record.score},
    )


def mondo_curie(raw):
    """MONDO_0005112 -> MONDO:0005112. Other prefixes pass through normalised."""
    text = str(raw or "").strip()
    if not text:
        return ""
    if ":" in text:
        return text
    prefix, sep, local = text.partition("_")
    return f"{prefix}:{local}" if sep else text


# The display budget for indications per drug edge. One constant, because the
# number budgets.py declares has to be the number this function applies.
DRUG_INDICATION_BUDGET = 12


def drug_target_records(rows, gene_curie_value,
                        max_indications=DRUG_INDICATION_BUDGET):
    """Everything one target's drug candidates put into S*.

    Returns a flat list for ``StateDelta.add(*records)``: the drug entities, the
    indication diseases they reach, the drug-target records, and the
    associations those records imply. Built here rather than at the call site so
    the renderer, the gate and the analysis all read one derivation -- the same
    reason the interaction layer has :func:`interaction_association`.

    ``max_indications`` caps how many indications one drug contributes. A widely
    trialled compound lists hundreds, and carrying all of them would let one
    drug dominate the disease layer; the cap is declared as a budget so the
    omission is visible rather than silent.
    """
    out = []
    gene_curie_value = str(gene_curie_value or "").strip()
    if not gene_curie_value:
        return out

    for row in rows or ():
        name = str(row.get("drug_name") or "").strip()
        if not name:
            continue
        chembl = str(row.get("drug_id") or "").strip()
        curie = drug_curie(name, chembl)
        stage = str(row.get("max_clinical_stage") or "").strip()
        phase = DrugTargetRecord.phase_for_stage(stage)
        actions = [str(a).strip() for a in (row.get("action_types") or [])
                   if str(a).strip()]
        # One edge carries one direction. When a source reports several action
        # types for the same drug, the directional one is what the edge states
        # -- recording "INHIBITOR, OTHER" as a single action type would make the
        # direction unreadable to anything downstream.
        action = next((a for a in actions if DrugTargetRecord.directional(a)),
                      actions[0] if actions else "")
        mechanisms = [str(m).strip() for m in (row.get("mechanisms") or [])
                      if str(m).strip()]

        # The source lists an indication once per clinical report, so one disease
        # can arrive many times. Deduplicated by identifier, first occurrence
        # kept: a repeat would take a budget slot from a distinct indication,
        # inflate the reported total, and be drawn twice in D.
        reported, seen_ids = [], set()
        for item in (row.get("indications") or []):
            disease_id = mondo_curie((item or {}).get("id"))
            if disease_id and disease_id not in seen_ids:
                seen_ids.add(disease_id)
                reported.append(item)
        indications = []
        for item in reported[:max_indications]:
            disease_id = mondo_curie((item or {}).get("id"))
            if not disease_id:
                continue
            indications.append(disease_id)
            out.append(Entity(curie=disease_id, category=CATEGORY_DISEASE,
                              label=str((item or {}).get("name") or "").strip(),
                              attributes={"role": "drug_indication"}))

        out.append(Entity(
            curie=curie, category=CATEGORY_DRUG, label=name,
            xrefs=[f"CHEMBL.COMPOUND:{chembl}"] if chembl else [],
            attributes={"drug_type": str(row.get("drug_type") or ""),
                        "max_clinical_stage": stage,
                        "max_phase": phase}))

        record = DrugTargetRecord(
            id=drug_target_id(curie, gene_curie_value),
            subject=curie, object=gene_curie_value,
            action_type=action, max_phase=phase, stage_label=stage,
            drug_type=str(row.get("drug_type") or ""),
            mechanism=mechanisms[0] if mechanisms else "",
            indications=indications,
            indications_total=len(reported))
        out.append(record)
        out.append(drug_target_association(record))
        out.extend(indication_associations(record))
    return out


def drug_target_association(record):
    """The typed association a drug-target record implies."""
    return Association(
        id=association_id(record.subject, record.predicate, record.object),
        subject=record.subject,
        predicate=record.predicate,
        object=record.object,
        qualifiers={"action_type": record.action_type,
                    "max_phase": record.max_phase,
                    "stage": record.stage_label,
                    "mechanism": record.mechanism},
        provenance={"source": record.source})


def indication_associations(record):
    """Drug -> indication edges, with the predicate the stage actually supports.

    Only an approved drug gets ``treats``. A phase-2 candidate has been studied
    against its indication, not shown to treat it, so it is recorded as related
    with the phase attached -- the hedge lives in the predicate, where a
    projection cannot drop it, rather than in prose that may not survive.
    """
    predicate = (PREDICATE_TREATS if record.max_phase >= 4
                 else PREDICATE_RELATED_TO)
    return [Association(
        id=association_id(record.subject, predicate, disease_id),
        subject=record.subject,
        predicate=predicate,
        object=disease_id,
        qualifiers={"max_phase": record.max_phase,
                    "stage": record.stage_label,
                    "via_target": record.object},
        provenance={"source": record.source})
        for disease_id in record.indications]
