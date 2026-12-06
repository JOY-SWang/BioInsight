"""Turn a structured request into an ordered ladder of literature queries.

A request in S is a record, not a sentence. It carries the term or protein it
was raised against, and the shared state knows that anchor's label and the genes
typed as associated with it. The free-text description, by contrast, is an
epistemic statement -- "Whether X is altered in Y is not addressed." -- whose
framing words are not searchable. Pasting it into a keyword box makes PubMed AND
"whether" and "addressed" with the biology, which is why such a request returns
nothing at all rather than returning something imprecise.

``build_query_ladder`` turns one request into a list of queries ordered from
most to least specific. The caller walks the ladder until a query answers, so a
request too narrow to match anything degrades to a broader query instead of
degrading to an empty packet. Every rung keeps the disease anchor: a packet
retrieved without it would be topically unrelated to the run, and no relevance
threshold applied afterwards can recover what the query never asked for.

Pure stdlib, so the ladder can be inspected and tested without a network call.
"""

import re

__all__ = [
    "strip_epistemic_frame",
    "content_phrases",
    "build_query_ladder",
    "MAX_GENE_ANCHORS",
    "MAX_PHRASES",
]

# A ladder rung anchored on more than a handful of genes is no longer a focused
# request, and a query built from more than a few phrases will not match.
MAX_GENE_ANCHORS = 6
MAX_PHRASES = 4
_MIN_CONTENT_CHARS = 3

# Framing a reasoning agent puts around a question it could not answer. None of
# it is a searchable concept, and all of it is ANDed into the query verbatim.
_FRAME_PATTERNS = (
    r"\bwhether\b",
    r"\bit (?:is|remains) (?:unclear|unknown|uncertain|not clear)\b",
    r"\b(?:the\s+)?(?:supplied|retrieved|provided|available|cited|included)\s+"
    r"(?:publications?|literature|evidence|studies|study|papers?|data|sources?)\b",
    r"\bno (?:supplied|retrieved|provided|available)?\s*"
    r"(?:publications?|studies|study|papers?|evidence)\b",
    r"\bdo(?:es)?\s+not\s+(?:directly\s+)?"
    r"(?:address|test|establish|determine|examine|report|show|demonstrate|"
    r"answer|resolve|specify|assess|evaluate|distinguish|quantify|clarify)\b",
    r"\bfails?\s+to\b",
    r"\bremains?\s+(?:unresolved|unclear|unknown|unaddressed|to be determined)\b",
    r"\bis\s+not\s+(?:addressed|established|reported|tested|determined|examined|"
    r"resolved|answered|specified|clear|known|assessed|evaluated|quantified)\b",
    r"\b(?:not|never)\s+(?:addressed|established|reported|tested|determined|"
    r"examined|resolved|answered|specified|assessed|evaluated|quantified)\b",
    r"\bin the context of\b",
    r"\bon the basis of\b",
)
_FRAME_RE = re.compile("|".join(_FRAME_PATTERNS), re.IGNORECASE)

# Function words plus the generic biomedical nouns and hedged verbs that a gap
# sentence is built from. Splitting on these leaves runs of content words, which
# are the concepts worth searching for.
_STOPWORDS = frozenset("""
a an the and or but of in on at to for with without from by via as is are was
were be been being do does did done has have had having this that these those
it its their his her they them there then than when while where which who whom
whose what how why if whether not no nor any some all both each either neither
more most other others such same so very much many few less least only just
also however therefore thus hence moreover furthermore additionally
directly specifically particularly notably explicitly primarily mainly largely
altered alters altering change changed changes changing impair impairs impaired
affect affects affected influence influences influenced contribute contributes
contributing involve involves involved modulate modulates modulated
occur occurs occurred result results resulting lead leads leading
address addresses addressed establish establishes established
test tests tested examine examines examined report reports reported
show shows shown demonstrate demonstrates demonstrated
disease diseases disorder disorders patient patients human humans subject
subjects study studies publication publications literature evidence data
level levels role roles effect effects context mechanism outcome outcomes
finding findings analysis result question questions
""".split())

# Words that carry no discriminative power on their own even though they are not
# function words. A phrase reduced to only these is dropped.
_WEAK_ALONE = frozenset(
    "associated association related relation linked link relevant relevance "
    "specific general potential possible likely known unknown novel".split())

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+']*")


def _normalise(token):
    """Fold a token for comparison: lowercase, no trailing plural 's'."""
    token = token.lower().strip(".'+")
    return token[:-1] if len(token) > 3 and token.endswith("s") else token


def strip_epistemic_frame(text):
    """Drop the "we could not answer this" wrapper from a request description."""
    if not text:
        return ""
    cleaned = _FRAME_RE.sub(" ", str(text))
    return re.sub(r"\s+", " ", cleaned).strip(" .,;:-")


def content_phrases(text, drop_terms=(), max_phrases=MAX_PHRASES):
    """Ordered, deduplicated runs of content words in ``text``.

    ``drop_terms`` are removed token-wise -- typically the disease name, which is
    supplied separately as the query's own anchor and would otherwise be ANDed
    into the query twice.
    """
    stripped = strip_epistemic_frame(text)
    if not stripped:
        return []

    dropped = {_normalise(t) for term in drop_terms
               for t in _TOKEN_RE.findall(str(term))}

    phrases, current = [], []
    for raw in re.split(r"[^A-Za-z0-9.+'-]+", stripped):
        raw = raw.strip(".'+-")
        if not raw:
            continue
        # A hyphenated token is one concept -- "erb-b2", "gamma-secretase" -- so
        # the parts are filtered individually but the survivors are rejoined.
        # Splitting them apart would leave "erb", which matches nothing.
        parts = [part for part in re.split(r"-+", raw) if part.strip(".'+")]
        kept = [part for part in parts
                if _normalise(part) not in _STOPWORDS
                and _normalise(part) not in dropped]
        token = "-".join(kept)
        if (not token
                or (len(token.replace("-", "")) < _MIN_CONTENT_CHARS
                    and not any(c.isdigit() for c in token))):
            if current:
                phrases.append(current)
                current = []
            continue
        current.append(token)
    if current:
        phrases.append(current)

    out, seen = [], set()
    for tokens in phrases:
        if all(_normalise(t) in _WEAK_ALONE for t in tokens):
            continue
        phrase = " ".join(tokens)
        key = phrase.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(phrase)
    return out[:max_phrases]


def _most_specific(phrases, count):
    """The ``count`` longest phrases, kept in their original order.

    Specificity is length: "erb-b2 receptor tyrosine kinase 4" discriminates,
    the "familial" it happened to be listed after does not.
    """
    ranked = sorted(range(len(phrases)),
                    key=lambda i: (-len(phrases[i].split()), i))[:count]
    return [phrases[i] for i in sorted(ranked)]


def _descending(phrases, prefix):
    """Conjunctions of the k most specific phrases, k from all down to one.

    Two phrases can each match hundreds of publications and still intersect in
    none, so a ladder that goes straight from "all of them" to a fallback skips
    the query that actually answers. Dropping the least specific phrase one at a
    time is the narrowest widening step available.
    """
    for count in range(len(phrases), 0, -1):
        yield f"{prefix}_top{count}", _group(_most_specific(phrases, count), "AND")


def _group(terms, joiner):
    """Parenthesised PubMed group; a single term needs no parentheses."""
    terms = [t for t in terms if t]
    if not terms:
        return ""
    if len(terms) == 1:
        return terms[0]
    return "(" + f" {joiner} ".join(terms) + ")"


def build_query_ladder(request_text, disease_trait,
                       gene_symbols=(), anchor_label=""):
    """Queries for one request, most specific first, as ``(tier, query)`` pairs.

    ``gene_symbols`` and ``anchor_label`` come from the state entity the request
    was raised against; both are optional, and the ladder degrades to the text
    rungs when the request carries no anchor.
    """
    disease = str(disease_trait or "").strip()
    phrases = content_phrases(request_text, drop_terms=(disease,))
    genes = [str(g).strip() for g in gene_symbols if str(g).strip()][:MAX_GENE_ANCHORS]
    label_phrases = content_phrases(anchor_label, drop_terms=(disease,))

    def anchored(body, tier):
        body = body.strip()
        if not body:
            return None
        query = f"{disease} AND {body}" if disease else body
        return (tier, query)

    # Strictly widening: each rung asks for strictly less than the one above it,
    # so walking down trades precision for recall in one direction only.
    rungs = []
    # The question as asked, then the same question with its least specific
    # concept dropped, and so on down to its single most specific concept.
    rungs.extend(_descending(phrases, "phrases"))
    # Then the anchor the request was raised against rather than its wording:
    # the state holds the gene symbol ("ERBB4") the question spelled out in
    # full ("erb-b2 receptor tyrosine kinase 4"), and PubMed indexes the symbol.
    rungs.extend(_descending(label_phrases, "anchor"))
    # Any phrase: the same concepts, no longer required to co-occur. Broad
    # recall, narrowed afterwards by f(q,a) against the threshold.
    if len(phrases) > 1:
        rungs.append(("phrases_any", _group(phrases, "OR")))
    # Floor: the genes the state types as associated with the anchor. On topic
    # for the run even when nothing is on topic for the question.
    rungs.append(("anchor_genes", _group(genes, "OR")))

    ladder, seen = [], set()
    for tier, body in rungs:
        rung = anchored(body, tier)
        if rung is None or rung[1].lower() in seen:
            continue
        seen.add(rung[1].lower())
        ladder.append(rung)

    if not ladder:
        # Nothing survived the filters and the request carries no anchor. Search
        # the description with only its framing removed rather than not search.
        fallback = (strip_epistemic_frame(request_text)
                    or str(request_text or "").strip())
        rung = anchored(fallback, "raw_text")
        if rung:
            ladder.append(rung)
    return ladder
