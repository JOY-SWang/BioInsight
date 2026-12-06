"""Which disease a run is about, named from its input file rather than by a model.

A run's disease name used to be written by an LLM
(``PlanningAgent.sanitize_disease_name``, told to answer with "a single word"),
and that one string then did four jobs: it named the results folder, anchored
every literature query (``"<disease> AND <pathway>"``), was the term the
relevance score matched publications against, and became the disease entity in
S*. None of those jobs tolerates the name changing, and it changed: one CSV has
produced ``alzheimer``, ``alzheimers``, ``alzheimer's`` and
``alzheimersdisease``, two of them 33 minutes apart in the same results
directory. A folder that moves breaks ``--resume`` and makes every tool that
globs ``*/cache/`` count the disease twice.

The single-word instruction did more damage than the instability. It turned
Chronic kidney disease into ``kidneydisease``, which is not a word PubMed
indexes: 139 of the 152 kidney queries in the frozen corpus came back empty, and
the kidney evidence state holds 29 PubMed publications against 84 from Semantic
Scholar, whose fuzzier search absorbed the typo. Every other disease shows the
opposite proportion. Nothing failed loudly; the packets were simply thin.

So nothing here is generated, and each job gets the name it needs:

``folder(csv)``
    A lowercase slug of the CSV's filename. The same file always lands in the
    same folder, so a resumed run finds its own checkpoint and a results
    directory holds one folder per disease.

``phenotype(csv)``
    The UK Biobank phenotype label: the filename with its underscores restored,
    which is also the key of the cohort metadata table. Recorded in S*, never
    put into a query.

``name(csv)``
    The clinical name used in queries, in relevance scoring, in prompts and as
    S*'s disease. Declared per phenotype in ``DECLARED_NAMES``.

The query name is declared rather than derived from the label because the
labels carry the cohort's case definition -- "Heart failure, strict", "Stroke,
including SAH", "Type 2 diabetes without complications" -- and PubMed ANDs every
word of a query. A qualifier no abstract contains empties the query, which is
the kidney failure again under another spelling. Each declared name is required
(by ``test_disease_names.py``) to use only words that appear in its label: a
name may drop the case definition, but it can never invent a word or fuse two,
which are the two ways the model-written names went wrong (``arrhythmia``,
``kidneydisease``).

Pure standard library.
"""

from __future__ import annotations

import os
import re

# The name each phenotype is searched, scored and reasoned about under. Keyed by
# CSV filename stem; one entry per supported phenotype. A disease without an entry
# cannot be run -- see name() -- because a fallback guess is how a query anchor
# ends up silently wrong.
DECLARED_NAMES = {
    "Alzheimer_disease": "alzheimer disease",
    # The phenotype groups flutter with fibrillation; ANDing "flutter" into
    # every query would keep only the papers that mention both.
    "Atrial_fibrillation_and_flutter": "atrial fibrillation",
    "Chronic_kidney_disease": "chronic kidney disease",
    "Depression": "depression",
    # The label names two stages of one process; a query needs one of them.
    "Fibrosis_and_cirrhosis_of_liver": "liver cirrhosis",
    # Case-definition qualifiers dropped: "strict", "essential", "including
    # SAH", "without complications" describe who was counted as a case, not
    # what the literature is about.
    "Heart_failure,_strict": "heart failure",
    "Hypertension,_essential": "hypertension",
    "Parkinson's_disease": "parkinson disease",
    "Rheumatoid_arthritis": "rheumatoid arthritis",
    "Stroke,_including_SAH": "stroke",
    "Type_2_diabetes_without_complications": "type 2 diabetes",
}


def stem(csv_file):
    """The CSV's filename without its directory or extension."""
    return os.path.splitext(os.path.basename(str(csv_file)))[0]


def folder(csv_file):
    """The results folder for this CSV: its filename stem as a lowercase slug.

    Apostrophes are dropped rather than turned into separators, so
    ``Parkinson's_disease`` becomes ``parkinsons_disease``.
    """
    text = stem(csv_file).lower().replace("'", "")
    slug = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    if not slug:
        raise ValueError(f"cannot derive a results folder name from {csv_file!r}")
    return slug


def phenotype(csv_file):
    """The UK Biobank phenotype label, spelled as the cohort metadata keys it."""
    return stem(csv_file).replace("_", " ")


def name(csv_file):
    """The clinical name for queries, relevance scoring, prompts and S*.

    Raises ``KeyError`` for a CSV with no declared name. A run on a new disease
    should stop here, once, rather than retrieve a whole corpus under a guess.
    """
    key = stem(csv_file)
    try:
        return DECLARED_NAMES[key]
    except KeyError:
        raise KeyError(
            f"no declared disease name for {key!r}; add one to DECLARED_NAMES "
            f"in agents/disease_names.py (use only words from its phenotype "
            f"label {phenotype(csv_file)!r})") from None


def check_distinct_folders(csv_files):
    """Refuse a set of inputs in which two CSVs would share one results folder.

    Two diseases writing into one folder would rotate each other's generations
    away and leave one checkpoint describing two runs.
    """
    seen = {}
    for csv_file in csv_files:
        slug = folder(csv_file)
        if slug in seen and seen[slug] != stem(csv_file):
            raise ValueError(
                f"{stem(csv_file)!r} and {seen[slug]!r} both map to results "
                f"folder {slug!r}")
        seen[slug] = stem(csv_file)
    return seen
