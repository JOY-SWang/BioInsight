"""BioRELAY report -> mechanism layer of a disease workspace (LLM + evidence gate).

Steps
  1. parse   The v1 narrative or v3 pathway context is split into sections and sentences. Each sentence keeps its exact
             text and the PubMed ids cited inside it (the paragraph-final citation lists are dropped,
             so a sentence never inherits references it does not cite). An uncited sentence that the
             next cited sentence refers back to ("This pattern ...") is offered as context to join.
  2. stage A One LLM call per section annotates every cited or limitation sentence: design, human or
             model, species, compartment, stage, intervention, rescue, reported directions, hedging,
             contrast, limitation. The model never restates the sentence.
  3. stage B One LLM call builds mechanisms, axes, drivers/outcomes, evidence links, implications,
             gaps and the list of conflicts, citing units only.
  4. gate    Deterministic checks after each call; a rejected answer is sent back with
             "REQUIRED CORRECTIONS" (at most --max-revisions times). Among the checks: every sentence
             annotated and every unit placed (mechanism, gap or excluded with a reason); directions
             backed by an increase/decrease word near the entity, rescues by a named intervention;
             opposite findings for the same molecule or process never share an unmarked link, are
             listed as conflicts and stay visible (mark, flag or gap), also across mechanisms; contrast
             and limitation sentences carried by a mark, flag or gap; hedged-only links say "proposed";
             a mechanism claims only sections it cites and their proteins; link units belong to the
             mechanism they touch; no number or gene name its cited sentences do not contain; no causal
             wording for human observational links. docs/CURATION.md lists them all.
  5. merge   build_data.py applies the result (apply_curation) when the gate passed and the curation's
             source SHA-256 matches the report it builds from. Evidence types, primary-study counts,
             references and rescue flags are computed from the units, not taken from the model.

"""
import datetime
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import curation_prompts as P  # noqa: E402

# ------------------------------------------------------------------------------------------ parse
CITE_RE = re.compile(r'<a\s+href="https?://pubmed\.ncbi\.nlm\.nih\.gov/(\d+)/?"[^>]*>\s*\[\s*\d+\s*\]\s*</a>', re.I)
BLOCK_RE = re.compile(r'<(h2|h3|p|table)\b[^>]*>(.*?)</\1\s*>', re.S | re.I)
TAG_RE = re.compile(r'<[^>]+>')
MARK_RE = re.compile(r'⟦(\d+)⟧')
BOUND_RE = re.compile(r'[.!?](?:\s*⟦\d+⟧)*(?=\s+[A-Z0-9(])')
ABBR_RE = re.compile(r'\b(?:et al|e\.g|i\.e|vs|approx|ca|Fig)\.')
TERM_RE = re.compile(r'^(.*?)\s*\(([A-Za-z]+:[^()]+)\)\s*$')
REF_RE = re.compile(r'<a\s+href="https?://pubmed\.ncbi\.nlm\.nih\.gov/(\d+)/?"[^>]*>\s*(\d+)\s*</a>(.*)', re.S | re.I)
NOT_SECTION = ('introduction', 'overview of the enriched pathways', 'references', 'conclusion')
ENRICH_H2 = 'enriched pathways analysis'
LIMIT_RE = re.compile(r'\b(limited|limitation|caution|cautious|over-?interpret|over-?stat|overstat|less direct|more associative|tentative|indirect|'
                      r'unclear|uncertain|not (?:yet )?(?:been )?(?:tested|established|shown|demonstrated)|inference|insufficient|sparse|'
                      r'without retained|no retained|not [a-z]+-?specific|should be interpreted|remains? to be|unresolved|unknown)\b', re.I)
# a cited sentence that opens like this usually interprets the uncited sentence before it, and its citation covers both
ANAPHOR_RE = re.compile(r'^(?:This|These|Such|That|Those|Together|Thus|Accordingly|Consistent with (?:this|these)|In line with (?:this|these))\b')
REVIEW_TITLE_RE = re.compile(r'\breview\b|\bmeta-?analys|\bsystematic\b|\bperspectives?\b|\boverview\b', re.I)
REVIEW_JOURNAL_RE = re.compile(r'\breviews?\b', re.I)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _plain(fragment):
    s = re.sub(r'<br\s*/?>', ' ', fragment, flags=re.I)
    return re.sub(r'\s+', ' ', html.unescape(TAG_RE.sub('', s))).strip()


def _para_text(fragment):
    s = CITE_RE.sub(lambda m: ' ⟦%s⟧ ' % m.group(1), fragment)
    return _plain(s)


def split_sentences(text):
    """[(sentence, [pmid, ...]), ...]; a trailing list of 3+ citations after the last full stop is dropped."""
    m = re.search(r'([.!?])((?:\s*⟦\d+⟧){3,})\s*$', text)
    if m:
        text = text[:m.start(2)]
    t = ABBR_RE.sub(lambda m: m.group(0).replace('.', '∯'), text)
    pieces, start = [], 0
    for b in BOUND_RE.finditer(t):
        pieces.append(t[start:b.end()])
        start = b.end()
    pieces.append(t[start:])
    out = []
    for s in pieces:
        s = s.replace('∯', '.')
        pm = list(dict.fromkeys(MARK_RE.findall(s)))
        clean = MARK_RE.sub('', s)
        clean = re.sub(r'\s+([.,;:)])', r'\1', clean)
        clean = re.sub(r'\(\s+', '(', clean)
        clean = re.sub(r'\s+', ' ', clean).strip()
        if len(clean) > 2:
            out.append((clean, pm))
    return out


def _parse_ref(rest):
    left, _, right = rest.partition('<em>')
    journal = _plain(right.split('</em>')[0]) if right else ''
    tail = _plain(right.split('</em>', 1)[1]) if '</em>' in right else ''
    head = _plain(left).rstrip('. ')
    authors, _, title = head.partition('. ')
    year = re.search(r'\b(19|20)\d{2}\b', tail)
    return {'authors': authors.strip(), 'title': title.strip().rstrip('.'), 'journal': journal.rstrip('.'), 'year': year.group(0) if year else ''}


def _num(s):
    return int(s.replace(',', '')) if s else None


def _workspace_proteins(base):
    bprot = (base or {}).get('proteins') or []
    return [{'id': p['id'], 'name': p.get('name'), 'hr': p.get('hr'),
             'arrow': None if p.get('hr') is None else ('↑' if p['hr'] > 1 else '↓' if p['hr'] < 1 else '')} for p in bprot]


def parse_source(v1_path, base=None):
    """Parse a v1 report into a source pack. `base` (optional) is the report-derived workspace JSON of the
    same run: it supplies protein symbols, names and hazard ratios, and pathway membership."""
    raw = open(v1_path, encoding='utf-8').read()
    blocks = [(m.group(1).lower(), m.group(2)) for m in BLOCK_RE.finditer(raw)]
    h2, cur, sections, intro, refs, warnings = None, None, [], [], {}, []

    def new_section(kind, title, parent):
        tm = TERM_RE.match(title)
        s = {'id': 'S%d' % (len(sections) + 1), 'kind': kind, 'title': title, 'name': tm.group(1) if tm else title,
             'termId': tm.group(2).strip() if tm else None, 'parent': parent, 'paragraphs': [], 'image': None, 'string': None}
        sections.append(s)
        return s

    for tag, inner in blocks:
        if tag == 'h2':
            h2, cur = _plain(inner), None
            if h2.lower() not in NOT_SECTION and h2.lower() != ENRICH_H2:
                cur = new_section('extra', h2, None)
            continue
        if tag == 'h3':
            cur = new_section('term' if (h2 or '').lower() == ENRICH_H2 else 'extra', _plain(inner), h2)
            continue
        if tag != 'p':
            continue
        hl = (h2 or '').lower()
        if hl == 'references':
            m = REF_RE.search(inner)
            if m:
                r = _parse_ref(m.group(3))
                r['n'] = int(m.group(2))
                refs[m.group(1)] = r
            continue
        if hl == 'introduction':
            intro.append(_para_text(inner))
            continue
        if cur is None:
            continue
        img = re.search(r'<img[^>]+src="([^"]+)"', inner)
        if img:
            cur['image'] = os.path.basename(img.group(1))
        link = re.search(r'href="(https?://string-db\.org[^"]+)"', inner)
        if link:
            cur['string'] = html.unescape(link.group(1))
        text = _para_text(inner)
        if text and not (img and len(_plain(re.sub(r'<img[^>]*>', '', inner))) == 0):
            cur['paragraphs'].append(text)

    # disease and cohort from the introduction
    first = MARK_RE.sub('', intro[0]) if intro else ''
    dm = re.match(r'\s*(.+?)\s*\((?:Disease code|disease code):\s*([^)]+)\)', first)
    find = lambda rx: (re.search(rx, ' '.join(intro), re.I) or [None, None])[1]  # noqa: E731
    cohort = {'controls': _num(find(r'based on ([\d,]+) controls')), 'cases': _num(find(r'controls and ([\d,]+) cases')),
              'total': _num(find(r'comprised ([\d,]+) total participants')), 'proteins': _num(find(r'levels of ([\d,]+) plasma proteins')),
              'enriched': _num(find(r'identified ([\d,]+) significantly enriched')), 'threshold': (find(r'threshold of (P\s*<\s*[0-9.eE^×x-]*[0-9])') or None)}

    # proteins and pathway membership (the base workspace of the same run is authoritative)
    bpath = {w['termId']: w for w in (base or {}).get('pathways') or []}
    proteins = _workspace_proteins(base)
    symbols = [p['id'] for p in proteins]
    for s in sections:
        alltext = ' '.join(s['paragraphs'])
        cnt = re.search(r'There were (\d+) [^.]*?proteins? (?:were )?significantly enriched|(\d+) proteins were analy[sz]ed', alltext)
        s['nProteins'] = int(cnt.group(1) or cnt.group(2)) if cnt else None
        if s['termId'] in bpath:
            s['members'] = list(bpath[s['termId']]['proteinIds'])
            s['membersFrom'] = 'run'
        else:
            # the analysis paragraphs (enrichment, network, cluster) cite little inside the text; a paragraph-final
            # citation list does not make a paragraph a literature paragraph
            low = [p for p in s['paragraphs'] if len(MARK_RE.findall(re.sub(r'(?:\s*⟦\d+⟧){3,}\s*$', '', p))) <= 2]
            def found(texts):
                t = ' '.join(texts)
                hits = [x for x in symbols if re.search(r'(?<![A-Za-z0-9])%s(?![A-Za-z0-9])' % re.escape(x), t)]
                hits += [p['id'] for p in proteins if p.get('name') and p['id'] not in hits and p['name'].lower() in t.lower()]
                return hits
            s['members'] = found(low) or found(s['paragraphs'])
            s['membersFrom'] = 'text'
        if s['kind'] == 'term' and s['nProteins'] is not None and s['members'] and s['nProteins'] != len(s['members']):
            warnings.append('%s %s: the report counts %d proteins, %d were identified (%s)' % (s['id'], s['name'], s['nProteins'], len(s['members']), ', '.join(s['members'])))
        _sentences(s, refs, warnings)

    return {'source': {'file': os.path.basename(v1_path), 'sha256': _sha256(v1_path), 'disease': dm.group(1) if dm else None,
                       'code': dm.group(2).strip() if dm else None},
            'disease': (dm.group(1) if dm else None) or ((base or {}).get('name')) or 'the disease',
            'diseaseId': (base or {}).get('id'), 'cohort': cohort, 'sections': sections, 'refs': refs, 'proteins': proteins,
            'fullText': ' '.join(x['text'] for s in sections for x in s['sentences']) + ' ' + ' '.join(MARK_RE.sub('', t) for t in intro),
            'warnings': warnings}


def _sentences(s, refs, warnings):
    """Split a section's paragraphs into sentences with their own PMIDs and mark the ones to annotate."""
    sents, n = [], 0
    for para in s['paragraphs']:
        for text, pm in split_sentences(para):
            n += 1
            cue = 'cited' if pm else ('limitation' if LIMIT_RE.search(text) else None)
            sents.append({'sid': '%s.%d' % (s['id'], n), 'text': text, 'pmids': [x for x in pm if x in refs] if refs else pm, 'cue': cue})
            missing = [x for x in pm if refs and x not in refs]
            if missing:
                warnings.append('%s.%d cites PMIDs missing from the reference list: %s' % (s['id'], n, ', '.join(missing)))
    for i, x in enumerate(sents):
        if x['cue'] == 'cited' and i and not sents[i - 1]['pmids'] and ANAPHOR_RE.match(x['text']):
            if sents[i - 1]['cue'] is None:
                sents[i - 1]['cue'] = 'context'
            sents[i - 1]['citedBy'] = x['sid']
    s['sentences'] = sents
    del s['paragraphs']


# ------------------------------------------------------------------------------------------ supplementary source
# A v3 interactive report of another run (e.g. R3) can supplement a thin v1 report: its "Key Enriched Pathways" sections carry
# cited literature paragraphs (under "Read Context"), and its pathway reference lists carry the paper titles.
SUPP_CITE_RE = re.compile(r'<a\b[^>]*href="https?://pubmed\.ncbi\.nlm\.nih\.gov/(\d+)/?"[^>]*>\s*\[(?:PubMed:\s*)?\d+\]\s*</a>', re.I)
SUPP_REF_RE = re.compile(r'\[\d+\]\s*(.*?)\s*<em>(.*?)</em>.*?pubmed\.ncbi\.nlm\.nih\.gov/(\d+)', re.S)


def _v3_vars(path):
    """The data literals of a v3 report (elements, pathwayRefs, ...), read by etl/extract_vars.cjs (Node)."""
    with tempfile.TemporaryDirectory(prefix='biorelay-v3-') as tmp:
        out = os.path.join(tmp, 'vars.json')
        subprocess.run(['node', os.path.join(HERE, 'extract_vars.cjs'), path, out], check=True, capture_output=True)
        with open(out, encoding='utf-8') as f:
            return json.load(f)


def _append_v3_sections(pack, path, label, base):
    """Append the literature sections of a v3 report to a source pack (in place). Each section keeps
    `source` = label, so its units and links say where they come from; paper metadata (title, journal) comes from the v3
    pathway reference lists. Membership: the base workspace's when the term is one of its pathways, else the v3's own
    "pathway member" edges, restricted to the proteins of the base workspace."""
    with open(path, encoding='utf-8') as f:
        raw = f.read()
    data = _v3_vars(path)
    added = []
    for lst in (data.get('pathwayRefs') or {}).values():
        for item in lst or []:
            m = SUPP_REF_RE.search(str(item))
            if m and m.group(3) not in pack['refs']:
                pack['refs'][m.group(3)] = {'authors': '', 'title': _plain(m.group(1)).rstrip('. '), 'journal': _plain(m.group(2)).rstrip('. '),
                                            'year': '', 'n': None, 'source': label}
                added.append(m.group(3))
    els = [e.get('data') or {} for e in data.get('elements') or []]
    term_of = {d['id']: d.get('termId') for d in els if d.get('type') == 'pathway'}
    members = {}
    for d in els:
        if d.get('edge_type') == 'pathway' and d.get('relation', 'pathway member') == 'pathway member':
            members.setdefault(term_of.get(d.get('target')), []).append(d.get('source'))
    symbols = {p['id'] for p in pack['proteins']}
    bpath = {w['termId']: w for w in (base or {}).get('pathways') or []}
    i = raw.find('Key Enriched Pathways')
    seg = raw[i:raw.find('<h2', i + 10)] if i >= 0 else ''
    ids = []
    for chunk in re.split(r'<h3[^>]*>', seg)[1:]:
        title = re.sub(r'^\d+\.\s*', '', _plain(chunk.split('</h3>')[0]))
        tm = TERM_RE.match(title)
        body = chunk[chunk.find('details-content'):] if 'details-content' in chunk else ''
        paras = [_plain(SUPP_CITE_RE.sub(lambda m: ' ⟦%s⟧ ' % m.group(1), p)) for p in re.findall(r'<p\b[^>]*>(.*?)</p>', body, re.S)]
        s = {'id': 'S%d' % (len(pack['sections']) + 1), 'kind': 'term', 'title': title, 'name': tm.group(1) if tm else title,
             'termId': tm.group(2).strip() if tm else None, 'parent': 'Key Enriched Pathways', 'paragraphs': [p for p in paras if p],
             'image': None, 'string': None, 'nProteins': None, 'source': label}
        if s['termId'] in bpath:
            s['members'], s['membersFrom'] = list(bpath[s['termId']]['proteinIds']), 'run'
        else:
            s['members'] = [x for x in dict.fromkeys(members.get(s['termId']) or []) if not symbols or x in symbols]
            s['membersFrom'] = 'supplement'
        _sentences(s, pack['refs'], pack['warnings'])
        pack['sections'].append(s)
        ids.append(s['id'])
    pack['fullText'] += ' ' + ' '.join(x['text'] for s in pack['sections'] if s['id'] in ids for x in s['sentences'])
    return ids, added


def parse_supplement(pack, path, label, base=None):
    ids, added = _append_v3_sections(pack, path, label, base)
    pack['source'].setdefault('supplements', []).append({'file': os.path.basename(path), 'sha256': _sha256(path), 'label': label,
                                                        'sections': ids, 'refsAdded': len(added)})
    pack.setdefault('supplementRefs', []).extend(added)
    return pack


def parse_v3_source(path, base):
    """Use the interactive report as the sole text source, with the run's workspace for paper metadata and membership."""
    pack = {'source': {'format': 'v3', 'file': os.path.basename(path), 'sha256': _sha256(path)},
            'disease': base['name'], 'diseaseId': base['id'], 'cohort': base['cohort'], 'proteins': _workspace_proteins(base),
            'sections': [], 'refs': {r['id']: r for r in base['references']}, 'fullText': '', 'warnings': []}
    ids, added = _append_v3_sections(pack, path, 'v3 report', base)
    if added:
        pack['supplementRefs'] = added
    if not ids or not any(s['sentences'] for s in pack['sections']):
        raise ValueError('No pathway context found in ' + os.path.basename(path))
    return pack


# ------------------------------------------------------------------------------------------ prompts
def _ref_line(pack, pmid):
    r = pack['refs'].get(pmid) or {}
    first = (r.get('authors') or '').split(',')[0].strip()
    return 'PMID %s (%s %s, %s: "%s")' % (pmid, first, r.get('year', ''), r.get('journal', ''), r.get('title', ''))


def prompt_stage_a(pack, sec):
    lines = []
    for x in sec['sentences']:
        if not x['cue']:
            continue
        if x['pmids']:
            head = '; '.join(_ref_line(pack, p) for p in x['pmids'])
        elif x.get('citedBy'):
            head = 'no citation of its own; the citation of the next sentence (%s) may cover it%s' % (x['citedBy'], ' (also a limitation statement)' if x['cue'] == 'limitation' else '')
        else:
            head = 'no citation (%s statement)' % x['cue']
        lines.append('[%s] %s\n%s' % (x['sid'], head, x['text']))
    template = P.STAGE_A_V3 if pack['source'].get('format') == 'v3' else P.STAGE_A
    return template.substitute(section=sec['title'] + (' — from the %s' % sec['source'] if sec.get('source') else ''), disease=pack['disease'], members=', '.join(sec['members']) or 'none identified',
                                sentences='\n\n'.join(lines))


def _arrow(e):
    return {'up': '↑', 'down': '↓'}.get(e.get('change'), '')


def unit_line(u, pack):
    sec = next(s for s in pack['sections'] if s['id'] == u['section'])
    cond = [u['design'], u['evidence']] + [x for x in (u.get('species'), u.get('compartment'), u.get('stage') and 'stage: ' + u['stage']) if x]
    if u.get('intervention'):
        cond.append('intervention: %s%s' % (u['intervention'], ' (rescue)' if u.get('rescue') else ''))
    ents = ', '.join('%s%s%s' % (e['name'], _arrow(e), ' [%s]' % e['where'] if e.get('where') else '') for e in u['entities'])
    flags = [k for k in ('hedged', 'contrast', 'limitation') if u.get(k)]
    pm = ', '.join(u['pmids']) or 'none'
    if u.get('primaryEvidence'):
        pm += ' (primary study settings: %s)' % ', '.join('%s %s' % pair for pair in u['primaryEvidence'].items())
    if u['reviewPmids']:
        pm += ' (reviews: %s)' % ', '.join(u['reviewPmids'])
    return '%s | %s %s | %s | %s%s | process: %s | PMIDs %s\n  "%s"' % (
        u['id'], sec['id'], sec['name'], ' · '.join(cond), ents or 'no direction reported',
        (' | ' + ', '.join(flags)) if flags else '', u.get('process') or '-', pm, u['text'])


def prompt_stage_b(pack, units):
    secs = []
    for s in pack['sections']:
        ids = [u['id'] for u in units if u['section'] == s['id']]
        if not ids:
            continue
        what = s['termId'] + (', report pathway' if s['kind'] == 'term' else '') if s['termId'] else 'report section'
        if s.get('source'):
            what += ', from the %s' % s['source']
        secs.append('%s %s (%s): proteins %s; units %s' % (s['id'], s['name'], what, ', '.join(s['members']) or 'none', ', '.join(ids)))
    prot = []
    for p in pack['proteins']:
        where = [s['id'] for s in pack['sections'] if p['id'] in s['members']]
        hr = '' if p.get('hr') is None else ' HR %.2f' % p['hr']
        prot.append('%s %s%s%s' % (p['id'], p.get('arrow') or '', hr, (' · in ' + ', '.join(where)) if where else ' · in no report section'))
    return P.STAGE_B.substitute(disease=pack['disease'], sections='\n'.join(secs), proteins='\n'.join(prot) or 'not provided',
                                units='\n'.join(unit_line(u, pack) for u in units))


# ------------------------------------------------------------------------------------------ gate helpers
UP_RE = re.compile(r'\b(increas|elevat|higher|high\b|rise|rises|rising|rose|raised|upregulat|up-regulat|accumulat|enhanc|greater|more\b|enlarg|gain|'
                   r'activat|hyperactiv|overexpress|exceed|stronger|promot|amplif|aggravat|worsen|accelerat|improv|boost|strengthen)', re.I)
DOWN_RE = re.compile(r'\b(decreas|reduc|lower|low\b|loss|lost|declin|downregulat|down-regulat|deplet|fall|fell|diminish|impair|suppress|weaker|'
                     r'less\b|shorten|deficien|deficit|inhibit|silenc|degenerat|disrupt|attenuat|depress|repress|block|thin|weaken)', re.I)
RESCUE_RE = re.compile(r'\b(rescu|ameliorat|restor|revers|prevent|attenuat|mitigat|improv|reduc|lower|decreas|protect|alleviat|normaliz|counteract|benefi|suppress)', re.I)
HEDGE_RE = re.compile(r'\b(may|might|could|suggest\w*|possib\w*|potential\w*|propos\w*|hypothes\w*|appear\w*|likely|plausib\w*|associat\w*|in models?|putative)\b', re.I)
CAUSAL_RE = re.compile(r'\b(caus(?:e|es|ed|al|ally)|driv(?:e|es|en|ing)|induc(?:e|es|ed)|leads? to|led to|result(?:s|ed)? in|required for|mediat(?:e|es|ed))\b', re.I)
NUM_RE = re.compile(r'(?<![A-Za-z0-9.\-])\d+(?:\.\d+)?(?![A-Za-z0-9])')
SYM_RE = re.compile(r'\b[A-Za-z]*[A-Z][A-Za-z]*\d[A-Za-z0-9]*\b|\b[A-Z]{3,}[A-Za-z0-9]*\b')
ALLOWED_SYMBOLS = {'STRING'}
DESIGNS, SOURCES = ('primary', 'review', 'mixed', 'none'), ('human', 'model', 'both', 'none')
CHANGES, EFFECTS = ('up', 'down', 'none'), ('disease', 'intervention')


def _words(t):
    return len(str(t).split())


# disease names that contain a direction word ("mild cognitive impairment"; "depression", "depressive-like", "antidepressant"
# match DOWN_RE's "depress") are not a reported change
DISEASE_TERMS_RE = re.compile(r'\b(?:mild )?cognitive impairment\b|\bcognitively impaired\b|\b(?:anti)?depress(?:ion|ions|ive|ed|ant|ants)\b', re.I)


def direction_stated(text, name, rx, window=15):
    """Is an increase (or decrease) word within `window` words of where the sentence names the entity? A lexical check
    against invented directions, not a parser: it falls back to the whole sentence when the entity is paraphrased."""
    if not DISEASE_TERMS_RE.search(str(name)):
        text = DISEASE_TERMS_RE.sub(' ', text)
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", text)
    low = [w.lower() for w in words]
    core = [t for t in re.findall(r'[a-z0-9]+', str(name).lower()) if t not in STOPWORDS and len(t) > 2]
    hits = [i for i, w in enumerate(low) if any(w.startswith(t[:6]) for t in core)]
    if not hits:
        return bool(rx.search(text))
    return any(rx.search(' '.join(words[max(0, i - window):i + window + 1])) for i in hits)


def _norm(s):
    return re.sub(r'[^a-z0-9]+', '', str(s or '').lower())


def _where_group(w):
    w = (w or '').lower()
    for key, rx in (('blood', r'plasma|serum|blood'), ('csf', r'csf|cerebrospinal'), ('cells', r'cell|culture|ipsc|organoid|in vitro'),
                    ('brain', r'brain|cortex|cortical|hippocamp|tissue|post-?mortem|neuron|synap|axon|white matter|locus')):
        if re.search(rx, w):
            return key
    return w or 'unspecified'


def text_issues(where, text, units, limit, allow=(), human_only=False, keep_hedge=False):
    if not isinstance(text, str) or not text.strip():
        return ['%s is empty.' % where]
    out = []
    if _words(text) > limit:
        out.append('%s has %d words; the limit is %d.' % (where, _words(text), limit))
    src = ' '.join(u['text'] for u in units)
    for n in NUM_RE.findall(text):
        if not re.search(r'(?<![\d.])%s(?![\d])' % re.escape(n), src):
            out.append('%s contains the number %s, which none of its cited sentences contains; remove it.' % (where, n))
    for tok in sorted(set(SYM_RE.findall(text))):
        if tok in ALLOWED_SYMBOLS or tok in allow:
            continue
        if not re.search(r'(?<![A-Za-z0-9])%s(?![A-Za-z0-9])' % re.escape(tok), src):
            out.append('%s names "%s", which none of its cited sentences names; use the sentences\' own wording.' % (where, tok))
    if human_only:
        m = CAUSAL_RE.search(text)
        if m and not re.search(r'\b%s' % re.escape(m.group(1)[:5]), src, re.I):
            out.append('%s uses causal wording ("%s") for human observational evidence; say "associated with" or keep the sentence\'s own verb.' % (where, m.group(1)))
    if keep_hedge and not HEDGE_RE.search(text):
        out.append('%s drops the hedging of its sentences; keep "may", "suggests", "proposed" or "associated with".' % where)
    return out


def parse_json(text):
    if text is None:
        return None, 'empty answer'
    t = text.strip()
    t = re.sub(r'^```(?:json)?\s*|\s*```$', '', t)
    a, b = t.find('{'), t.rfind('}')
    if a < 0 or b < a:
        return None, 'no JSON object found'
    try:
        return json.loads(t[a:b + 1]), None
    except json.JSONDecodeError as e:
        return None, str(e)


def _primary(u):
    return [x for x in u['pmids'] if x not in u['reviewPmids']]


# ------------------------------------------------------------------------------------------ gate A
def gate_a(pack, sec, out):
    """Validate a stage A answer for one section. Returns (units, issues)."""
    if not isinstance(out, dict) or not isinstance(out.get('units'), list):
        return None, ['Return one object {"units": [...]}.']
    smap = {x['sid']: x for x in sec['sentences']}
    want = [x['sid'] for x in sec['sentences'] if x['cue']]
    seen, units, iss = {}, [], []
    for i, u in enumerate(out['units'], 1):
        tag = 'Unit %d' % i
        if not isinstance(u, dict):
            iss.append('%s is not an object.' % tag)
            continue
        sids = u.get('sids') if isinstance(u.get('sids'), list) else []
        if not sids or len(sids) > 3:
            iss.append('%s must list 1-3 sids.' % tag)
            continue
        bad = [s for s in sids if s not in want]
        if bad:
            iss.append('%s lists sids that are not among the sentences given: %s.' % (tag, ', '.join(map(str, bad))))
            continue
        dup = [s for s in sids if s in seen]
        if dup:
            iss.append('%s repeats %s, already in unit %d; every sid belongs to exactly one unit.' % (tag, ', '.join(dup), seen[dup[0]]))
            continue
        for s in sids:
            seen[s] = i
        tag = 'Unit %s' % '+'.join(sids)
        text = ' '.join(smap[s]['text'] for s in sids)
        pmids = list(dict.fromkeys(p for s in sids for p in smap[s]['pmids']))
        design, ev = u.get('design'), u.get('evidence')
        if design not in DESIGNS:
            iss.append('%s: design must be one of %s.' % (tag, ', '.join(DESIGNS)))
        if ev not in SOURCES:
            iss.append('%s: evidence must be one of %s.' % (tag, ', '.join(SOURCES)))
        if pmids and design == 'none':
            iss.append('%s cites PMIDs %s, so design cannot be "none".' % (tag, ', '.join(pmids)))
        if not pmids and design not in ('none', None):
            iss.append('%s cites no paper, so design must be "none".' % tag)
        rv = [str(x) for x in (u.get('reviewPmids') or [])]
        if [x for x in rv if x not in pmids]:
            iss.append('%s: reviewPmids must be among the PMIDs the sentence cites (%s).' % (tag, ', '.join(pmids) or 'none'))
        rv = [x for x in rv if x in pmids]
        for p in pmids:  # explicit reviews by title or journal
            r = pack['refs'].get(p) or {}
            if p not in rv and (REVIEW_TITLE_RE.search(r.get('title', '')) or REVIEW_JOURNAL_RE.search(r.get('journal', ''))):
                rv.append(p)
        if design == 'review':
            rv = list(pmids)
        if design in ('primary', 'mixed') and ev == 'none' and [p for p in pmids if p not in rv]:
            iss.append('%s reports primary data, so evidence must be human, model or both.' % tag)
        if design == 'primary' and rv and len(rv) < len(pmids):
            design = 'mixed'
        if pmids and len(rv) == len(pmids):
            design = 'review'
        rescue = u.get('rescue') is True
        if rescue and not u.get('intervention'):
            iss.append('%s: rescue is true but no intervention is named.' % tag)
        if rescue and not RESCUE_RE.search(text):
            iss.append('%s: rescue is true but the sentence does not say a phenotype was reduced, reversed or prevented.' % tag)
        ents = []
        for e in u.get('entities') or []:
            if not isinstance(e, dict) or not str(e.get('name') or '').strip():
                iss.append('%s: every entity needs a name.' % tag)
                continue
            ch = e.get('change', 'none')
            if ch not in CHANGES:
                iss.append('%s: change of "%s" must be up, down or none.' % (tag, e['name']))
                continue
            if ch == 'up' and not direction_stated(text, e['name'], UP_RE):
                iss.append('%s: the sentence states no increase near "%s"; set change to "none" unless the sentence says it rose.' % (tag, e['name']))
            if ch == 'down' and not direction_stated(text, e['name'], DOWN_RE):
                iss.append('%s: the sentence states no decrease near "%s"; set change to "none" unless the sentence says it fell.' % (tag, e['name']))
            eff = e.get('effectOf') if e.get('effectOf') in EFFECTS else ('intervention' if u.get('intervention') else 'disease')
            ents.append({'name': str(e['name']).strip(), 'change': ch, 'where': e.get('where') or None, 'effectOf': eff})
        proc = str(u.get('process') or '').strip()
        if _words(proc) > 8:
            iss.append('%s: process has more than 8 words.' % tag)
        units.append({'id': None, 'section': sec['id'], 'sids': sids, 'text': text, 'pmids': pmids, 'reviewPmids': rv,
                      'design': design if design in DESIGNS else 'none', 'evidence': ev if ev in SOURCES else 'none',
                      'species': u.get('species') or None, 'compartment': u.get('compartment') or None, 'stage': u.get('stage') or None,
                      'intervention': u.get('intervention') or None, 'rescue': rescue, 'entities': ents, 'process': proc or None,
                      'hedged': u.get('hedged') is True or bool(HEDGE_RE.search(text) and not pmids),
                      'contrast': u.get('contrast') is True, 'limitation': u.get('limitation') is True})
        by_paper = u.get('primaryEvidence')
        if by_paper is not None:
            primary = set(pmids) - set(rv)
            if not isinstance(by_paper, dict) or set(by_paper) != primary or any(v not in ('human', 'model', 'both') for v in by_paper.values()):
                iss.append('%s: primaryEvidence must assign a setting to each primary PMID and only those PMIDs.' % tag)
            elif ev != 'both' or not ({'human', 'model'} <= set(by_paper.values()) or 'both' in by_paper.values()):
                iss.append('%s: primaryEvidence is for units with both human and model findings.' % tag)
            else:
                units[-1]['primaryEvidence'] = by_paper
        if sec.get('source'):
            units[-1]['source'] = sec['source']
    missing = [s for s in want if s not in seen]
    if missing:
        iss.append('These sentences have no unit; annotate every sid: %s.' % ', '.join(missing))
    return units, iss


# ------------------------------------------------------------------------------------------ gate B
def gate_b(pack, units, out):
    """Validate the stage B answer. Returns (map, issues)."""
    iss = []
    if not isinstance(out, dict):
        return None, ['Return one JSON object.']
    for k in ('axes', 'mechanisms', 'contextNodes', 'evidence', 'implications', 'gaps', 'excluded', 'conflicts'):
        if not isinstance(out.get(k), list):
            iss.append('"%s" must be a list.' % k)
    if iss:
        return None, iss
    U = {u['id']: u for u in units}
    S = {s['id']: s for s in pack['sections']}
    prot_ids = {p['id'] for p in pack['proteins']}
    A = {a.get('id'): a for a in out['axes'] if isinstance(a, dict)}
    M = {m.get('id'): m for m in out['mechanisms'] if isinstance(m, dict)}
    C = {c.get('id'): c for c in out['contextNodes'] if isinstance(c, dict)}
    E = {e.get('id'): e for e in out['evidence'] if isinstance(e, dict)}
    T = {t.get('id'): t for t in out['implications'] if isinstance(t, dict)}
    G = {g.get('id'): g for g in out['gaps'] if isinstance(g, dict)}
    for name, coll, d, rx in (('axis', out['axes'], A, r'^[A-Z]$'), ('mechanism', out['mechanisms'], M, r'^[A-Z]\d+$'),
                              ('context node', out['contextNodes'], C, r'^[DO]\d+$'), ('evidence link', out['evidence'], E, r'^E\d+$'),
                              ('implication', out['implications'], T, r'^T\d+$'), ('gap', out['gaps'], G, r'^q\d+$')):
        if len(d) != len(coll):
            iss.append('Every %s needs a unique id.' % name)
        for k in d:
            if not re.match(rx, str(k)):
                iss.append('%s id "%s" must match %s.' % (name.capitalize(), k, rx))
    units_of = lambda ids: [U[i] for i in ids if i in U]  # noqa: E731

    def vocab(mids):
        """Symbols a text about these mechanisms may use: their proteins and the symbols in their sections' pathway names."""
        out = set()
        for x in mids:
            if x in M:
                out.update(M[x].get('proteinIds') or [])
                out.update(t for sid in (M[x].get('sections') or []) if sid in S for t in SYM_RE.findall(S[sid]['name']))
        return out

    def check_units(where, ids, allow_empty=False):
        ids = ids if isinstance(ids, list) else []
        bad = [i for i in ids if i not in U]
        if bad:
            iss.append('%s cites unknown units: %s.' % (where, ', '.join(map(str, bad))))
        if not ids and not allow_empty:
            iss.append('%s cites no unit.' % where)
        return [i for i in ids if i in U]

    def tag_ok(where, tag, kinds, limit):
        if tag is None:
            return
        if not isinstance(tag, dict) or tag.get('kind') not in kinds:
            iss.append('%s: kind must be one of %s.' % (where, ', '.join(kinds)))
            return
        key = 'label' if 'label' in tag else 'note'
        if not str(tag.get(key) or '').strip() or _words(tag.get(key)) > limit:
            iss.append('%s needs a %s of at most %d words.' % (where, key, limit))

    # mechanisms
    for mid, m in M.items():
        w = 'Mechanism %s' % mid
        if m.get('axisId') not in A:
            iss.append('%s: axisId "%s" is not an axis.' % (w, m.get('axisId')))
        elif not str(mid).startswith(str(m.get('axisId'))):
            iss.append('%s: its id must start with its axis letter %s.' % (w, m.get('axisId')))
        mu = check_units(w, m.get('unitIds'))
        secs = m.get('sections') if isinstance(m.get('sections'), list) else []
        for s in secs:
            if s not in S:
                iss.append('%s: unknown section %s.' % (w, s))
            elif not any(U[i]['section'] == s for i in mu):
                iss.append('%s claims section %s (%s) but cites no unit from it; drop the section or cite its units.' % (w, s, S[s]['name']))
        allowed = {p for s in secs if s in S for p in S[s]['members']}
        extra = [p for p in (m.get('proteinIds') or []) if p not in allowed]
        if extra:
            iss.append('%s lists proteins that are not members of its sections: %s.' % (w, ', '.join(extra)))
        allowed |= {t for s in secs if s in S for t in SYM_RE.findall(S[s]['name'])}
        iss += text_issues('%s title' % w, m.get('title'), units_of(mu), 6, allow=allowed)
        iss += text_issues('%s summary' % w, m.get('summary'), units_of(mu), 80, allow=allowed)
        if not isinstance(m.get('keywords'), list) or not (1 <= len(m['keywords']) <= 3):
            iss.append('%s needs 1-3 keywords.' % w)
        tag_ok('%s flag' % w, m.get('flag'), ('conflict', 'gap', 'caveat'), 4)
        if isinstance(m.get('flag'), dict) and len(str(m['flag'].get('label') or '')) > 28:
            iss.append('%s flag label "%s" is longer than 28 characters; shorten it to fit the badge.' % (w, m['flag'].get('label')))
    # axes
    owner = {}
    for aid, a in A.items():
        w = 'Axis %s' % aid
        mids = a.get('mechanismIds') if isinstance(a.get('mechanismIds'), list) else []
        for x in mids:
            if x not in M:
                iss.append('%s lists unknown mechanism %s.' % (w, x))
            elif M[x].get('axisId') != aid:
                iss.append('%s lists %s, whose axisId is %s.' % (w, x, M[x].get('axisId')))
            owner[x] = aid
        au = [i for x in mids if x in M for i in (M[x].get('unitIds') or []) if i in U]
        allow = vocab(mids)
        iss += text_issues('%s title' % w, a.get('title'), units_of(au), 5, allow=allow)
        iss += text_issues('%s key' % w, a.get('key'), units_of(au), 45, allow=allow)
        iss += text_issues('%s limitation' % w, a.get('limitation'), units_of(au), 45, allow=allow)
    for mid in M:
        if mid not in owner:
            iss.append('Mechanism %s is in no axis.' % mid)
    # context nodes
    for cid, c in C.items():
        role = 'driver' if str(cid).startswith('D') else 'outcome'
        if c.get('role') != role:
            iss.append('Context node %s must have role "%s".' % (cid, role))
        if not str(c.get('title') or '').strip() or _words(c.get('title')) > 5:
            iss.append('Context node %s needs a title of at most 5 words.' % cid)
    # evidence links
    linked = {}
    marked_units, link_units = set(), {}
    for eid, e in E.items():
        w = 'Link %s' % eid
        f, t = e.get('from'), e.get('to')
        ends = [x for x in (f, t) if x in M]
        ok = (f in C and str(f).startswith('D') and t in M) or (f in M and t in C and str(t).startswith('O')) or (f in M and t in M and f != t)
        if not ok:
            iss.append('%s must go driver → mechanism, mechanism → outcome or mechanism → mechanism (got %s → %s).' % (w, f, t))
        eu = check_units(w, e.get('unitIds'))
        pool = {i for x in ends for i in (M[x].get('unitIds') or [])}
        outside = [i for i in eu if i not in pool]
        if ends and outside:
            iss.append('%s cites %s, which are not units of %s; a link may only use the evidence of the mechanism it touches.' % (w, ', '.join(outside), ' or '.join(ends)))
        for x in ends:
            linked.setdefault(x, []).append(eid)
        link_units[eid] = eu
        us = units_of(eu)
        human_only = bool(us) and all(u['evidence'] == 'human' or not _primary(u) for u in us) and any(u['evidence'] == 'human' for u in us)
        weak = bool(us) and all(u['hedged'] or not _primary(u) for u in us)
        allow = vocab(ends)
        iss += text_issues('%s label' % w, e.get('label'), us, 8, allow=allow)
        iss += text_issues('%s claim' % w, e.get('claim'), us, 45, allow=allow, human_only=human_only, keep_hedge=weak)
        if weak and 'propos' not in str(e.get('claim', '')).lower():
            iss.append('%s rests only on hedged or review sentences: write "proposed" in the claim.' % w)
        if weak and not isinstance(e.get('mark'), dict):
            iss.append('%s rests only on hedged or review sentences: give it a Gap mark (or a Conflict / Caveat mark if its sentences disagree).' % w)
        tag_ok('%s mark' % w, e.get('mark'), ('Conflict', 'Gap', 'Caveat'), 30)
        resc = [u for u in us if u['rescue']]
        if resc and not str(e.get('rescueNote') or '').strip():
            iss.append('%s cites a rescue unit (%s): add a rescueNote.' % (w, resc[0]['id']))
        if e.get('rescueNote') and not resc:
            iss.append('%s has a rescueNote but cites no rescue unit; set it to null.' % w)
        if e.get('rescueNote') and resc:
            iss += text_issues('%s rescueNote' % w, e['rescueNote'], resc, 22, allow=allow)
        mark = e.get('mark') if isinstance(e.get('mark'), dict) else None
        if mark:
            marked_units.update(eu)
        for key, a_, b_ in opposite_pairs(us):
            same = _where_group(a_[1]) == _where_group(b_[1]) and a_[2]['evidence'] == b_[2]['evidence']
            need = ('Conflict',) if same else ('Conflict', 'Caveat')
            if not mark or mark.get('kind') not in need:
                iss.append('%s merges opposite findings for "%s": %s (%s, %s) is %s, %s (%s, %s) is %s. Split them into separate links or add a %s mark naming the difference.' % (
                    w, key, a_[2]['id'], a_[1] or 'unspecified', a_[2]['evidence'], a_[0], b_[2]['id'], b_[1] or 'unspecified', b_[2]['evidence'], b_[0], ' or '.join(need)))
        for u in us:
            if u['contrast'] and not mark:
                iss.append('%s cites %s, whose sentence reports findings that differ by condition; add a Conflict or Caveat mark naming the difference.' % (w, u['id']))
    for mid in M:
        if mid not in linked:
            iss.append('Mechanism %s has no evidence link; every mechanism needs at least one.' % mid)
    # mechanism-level disagreements must be visible
    for mid, m in M.items():
        flag = m.get('flag') if isinstance(m.get('flag'), dict) else None
        if flag and flag.get('kind') in ('conflict', 'caveat'):
            continue
        for key, a_, b_ in opposite_pairs(units_of(m.get('unitIds') or [])):
            carried = any(a_[2]['id'] in link_units.get(x, []) and isinstance(E[x].get('mark'), dict) for x in linked.get(mid, [])) and \
                any(b_[2]['id'] in link_units.get(x, []) and isinstance(E[x].get('mark'), dict) for x in linked.get(mid, []))
            if not carried:
                iss.append('Mechanism %s holds opposite findings for "%s" (%s %s vs %s %s) without a conflict or caveat flag, and its links do not mark both; flag it or mark the links.' % (
                    mid, key, a_[2]['id'], a_[0], b_[2]['id'], b_[0]))
    # implications
    for tid, t in T.items():
        w = 'Implication %s' % tid
        kind = t.get('kind')
        if kind not in ('model', 'prognostic', 'explore', 'caution', 'gap'):
            iss.append('%s: kind must be model, prognostic, explore, caution or gap.' % w)
        links = t.get('links') if isinstance(t.get('links'), list) else []
        if kind in ('model', 'prognostic', 'gap') and not links:
            iss.append('%s (%s) needs at least one link.' % (w, kind))
        tu = []
        for l in links:
            mid, eid = (l or {}).get('mechanismId'), (l or {}).get('evidenceId')
            if mid not in M or eid not in E:
                iss.append('%s links unknown mechanism or evidence (%s, %s).' % (w, mid, eid))
                continue
            if mid not in (E[eid].get('from'), E[eid].get('to')):
                iss.append('%s links %s through %s, which does not touch %s.' % (w, mid, eid, mid))
            us = units_of(link_units.get(eid, []))
            tu += us
            if kind == 'model' and not any(u['evidence'] in ('model', 'both') and _primary(u) for u in us):
                iss.append('%s is "model" but %s cites no model study.' % (w, eid))
            if kind == 'prognostic' and not any(u['evidence'] in ('human', 'both') and _primary(u) for u in us):
                iss.append('%s is "prognostic" but %s cites no human study.' % (w, eid))
        tu += [U[i] for l in links if (l or {}).get('mechanismId') in M for i in (M[l['mechanismId']].get('unitIds') or []) if i in U]
        allow = set(t.get('proteinIds') or []) | vocab([(l or {}).get('mechanismId') for l in links])
        bad = [p for p in (t.get('proteinIds') or []) if prot_ids and p not in prot_ids]
        if bad:
            iss.append('%s lists proteins that are not disease-associated proteins of this analysis: %s.' % (w, ', '.join(bad)))
        if not str(t.get('tag') or '').strip() or _words(t.get('tag')) > 4:
            iss.append('%s needs a tag of at most 4 words.' % w)
        iss += text_issues('%s title' % w, t.get('title'), tu, 8, allow=allow)
        iss += text_issues('%s body' % w, t.get('body'), tu, 65, allow=allow)
    # gaps
    in_gap = set()
    for gid, g in G.items():
        w = 'Gap %s' % gid
        if g.get('status') not in ('Not addressed', 'Partial', 'Resolved'):
            iss.append('%s: status must be "Not addressed", "Partial" or "Resolved".' % w)
        gu = check_units(w, g.get('unitIds'), allow_empty=True)
        in_gap.update(gu)
        if g.get('status') == 'Resolved' and not any(_primary(U[i]) for i in gu):
            iss.append('%s is "Resolved" but cites no primary study; use "Partial" or "Not addressed".' % w)
        scope = g.get('scope') if isinstance(g.get('scope'), list) else []
        for r in scope:
            k, i = (r or {}).get('kind'), (r or {}).get('id')
            if not ((k == 'mechanism' and i in M) or (k == 'axis' and i in A) or (k == 'protein' and (not prot_ids or i in prot_ids))):
                iss.append('%s scope has an unknown %s "%s".' % (w, k, i))
        su = [U[i] for r in scope if (r or {}).get('kind') == 'mechanism' and r.get('id') in M for i in (M[r['id']].get('unitIds') or []) if i in U]
        allow = {r.get('id') for r in scope if (r or {}).get('kind') == 'protein'} | vocab([r.get('id') for r in scope if (r or {}).get('kind') == 'mechanism'])
        iss += text_issues('%s question' % w, g.get('question'), units_of(gu) + su, 25, allow=allow)
        iss += text_issues('%s answer' % w, g.get('answer'), units_of(gu) + su, 55, allow=allow)
    # excluded, coverage, contrast and limitation units
    excl = set()
    for x in out['excluded']:
        i = (x or {}).get('unitId')
        if i not in U:
            iss.append('Excluded entry cites unknown unit %s.' % i)
        elif not str(x.get('reason') or '').strip():
            iss.append('Excluded unit %s needs a reason.' % i)
        else:
            excl.add(i)
    placed = {i for m in M.values() for i in (m.get('unitIds') or [])} | in_gap | excl
    lost = [u['id'] for u in units if u['id'] not in placed]
    if lost:
        iss.append('These units are in no mechanism, gap or "excluded" list: %s. Place every unit.' % ', '.join(lost))
    flagged_mech_units = {i for m in M.values() if isinstance(m.get('flag'), dict) for i in (m.get('unitIds') or [])}
    for u in units:
        if (u['contrast'] or u['limitation']) and u['id'] not in (in_gap | excl | marked_units | flagged_mech_units):
            iss.append('Unit %s states a %s; carry it in a gap, a marked link or a flagged mechanism.' % (u['id'], 'contrast' if u['contrast'] else 'limitation'))
    listed = []
    for c in out['conflicts']:
        ids = (c or {}).get('unitIds') or []
        bad = [i for i in ids if i not in U]
        if bad:
            iss.append('Conflict entry cites unknown units: %s.' % ', '.join(map(str, bad)))
        single = len(ids) == 1 and ids[0] in U and U[ids[0]]['contrast']
        if (len(ids) < 2 and not single) or not str((c or {}).get('about') or '').strip():
            iss.append('Every conflict entry needs an "about" and at least two unitIds (one is enough when that sentence itself reports the contrast).')
        listed.append(set(ids))
    # every disagreement between units, also across mechanisms, is listed and visible on the map
    cmarked = {i for eid, e in E.items() if isinstance(e.get('mark'), dict) and e['mark'].get('kind') in ('Conflict', 'Caveat') for i in link_units.get(eid, [])}
    cflagged = {i for m in M.values() if isinstance(m.get('flag'), dict) and m['flag'].get('kind') in ('conflict', 'caveat') for i in (m.get('unitIds') or [])}
    for key, a_, b_ in opposite_pairs(units):
        ua, ub = a_[2]['id'], b_[2]['id']
        if ua in excl or ub in excl:
            continue
        if not any({ua, ub} <= c for c in listed):
            iss.append('Units %s and %s report opposite changes in "%s" (%s: up%s; %s: down%s): list them together in "conflicts" and say what differs.' % (
                ua, ub, key, ua, ' in ' + a_[1] if a_[1] else '', ub, ' in ' + b_[1] if b_[1] else ''))
        hidden = [i for i in (ua, ub) if i not in cmarked and i not in cflagged and i not in in_gap]
        if hidden:
            iss.append('The disagreement on "%s" (%s vs %s) is not visible on the map for %s: give the links citing %s a Conflict or Caveat mark, flag the mechanism, or cite it in a gap.' % (
                key, ua, ub, ', '.join(hidden), 'it' if len(hidden) == 1 else 'them'))
    return out, iss


STOPWORDS = {'of', 'the', 'and', 'in', 'to', 'a', 'an', 'with', 'by', 'for', 'on', 'at', 'or', 'its', 'their'}
# words that name how a molecule is measured, not what it is ("SNAP25 levels" = "SNAP25 expression" = "SNAP25")
GENERIC = {'level', 'levels', 'expression', 'activity', 'abundance', 'amount', 'concentration', 'concentrations', 'content', 'protein', 'signaling', 'signalling'}


def _core(name):
    out = set()
    for t in re.findall(r'[a-z0-9]+', str(name).lower()):
        if len(t) > 4 and t.endswith('ies'):
            t = t[:-3] + 'y'
        elif len(t) > 3 and t.endswith('s') and not t.endswith('ss'):
            t = t[:-1]
        if t not in STOPWORDS and t not in GENERIC:
            out.add(t)
    return frozenset(out)


def same_entity(a, b):
    """Same molecule or process: the same content words once measurement words are dropped ("neuronal activity" =
    "neuronal activities", "SNAP25 expression" = "SNAP25"). Deliberately strict: "amyloid beta generation" and
    "amyloid beta clearance" are different processes, and stage B lists the disagreements this test cannot see."""
    ca, cb = _core(a), _core(b)
    return bool(ca) and ca == cb


def opposite_pairs(us):
    """(entity, (change, where, unit), (change, where, unit)) for every pair of units reporting opposite disease-state
    changes in the same entity (changes caused by an intervention are not disagreements)."""
    items = [(e, u) for u in us for e in u['entities'] if e['change'] in ('up', 'down') and e.get('effectOf', 'disease') == 'disease']
    pairs, seen = [], set()
    for i, (e1, u1) in enumerate(items):
        for e2, u2 in items[i + 1:]:
            if u1['id'] == u2['id'] or e1['change'] == e2['change'] or not same_entity(e1['name'], e2['name']):
                continue
            (eu, uu), (ed, ud) = ((e1, u1), (e2, u2)) if e1['change'] == 'up' else ((e2, u2), (e1, u1))
            key = (uu['id'], ud['id'])
            if key in seen:
                continue
            seen.add(key)
            pairs.append((eu['name'], ('up', eu.get('where') or uu.get('compartment'), uu), ('down', ed.get('where') or ud.get('compartment'), ud)))
    return pairs


# ------------------------------------------------------------------------------------------ run
class Pending(Exception):
    """A manual-backend response is missing; the prompt has been written."""


class GateFailed(Exception):
    pass


def ask(generate, key, prompt, check, max_revisions, log, record):
    p, issues = prompt, []
    for attempt in range(max_revisions + 1):
        k = key if attempt == 0 else '%s.r%d' % (key, attempt)
        text = generate(p, P.SYSTEM, k)
        out, err = parse_json(text)
        if err:
            value, issues = None, ['The answer is not valid JSON (%s). Return one JSON object only.' % err]
        else:
            value, issues = check(out)
        record.append({'call': k, 'issues': issues})
        if not issues:
            log('  %s passed the gate%s' % (k, '' if attempt == 0 else ' after %d revision(s)' % attempt))
            return value
        log('  %s rejected: %d issue(s)' % (k, len(issues)))
        p = P.REVISION.substitute(prompt=prompt, previous=(text or '')[:24000], issues='\n'.join('- ' + i for i in issues[:60]))
    raise GateFailed('%s still fails the gate after %d revisions:\n%s' % (key, max_revisions, '\n'.join('- ' + i for i in issues[:60])))


def curate(pack, generate, max_revisions=1, log=print, model=None, backend=None):
    """Run stages A and B with the gate. generate(prompt, system, key) -> str."""
    record, units, pending = [], [], []
    for sec in pack['sections']:
        if not any(x['cue'] for x in sec['sentences']):
            continue
        try:
            units += ask(generate, 'A-' + sec['id'], prompt_stage_a(pack, sec), lambda out, s=sec: gate_a(pack, s, out), max_revisions, log, record)
        except Pending as e:
            pending.append(str(e))
    if pending:
        raise Pending('\n'.join(pending))
    for i, u in enumerate(units, 1):
        u['id'] = 'U%d' % i
    mp = ask(generate, 'B', prompt_stage_b(pack, units), lambda out: gate_b(pack, units, out), max_revisions, log, record)
    return {'kind': 'biorelay-curation', 'prompts': P.PROMPT_VERSION,
            'generatedAt': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            'model': model, 'backend': backend, 'source': pack['source'], 'disease': pack['disease'], 'diseaseId': pack.get('diseaseId'),
            'sections': [dict({k: s[k] for k in ('id', 'kind', 'title', 'name', 'termId', 'members', 'nProteins')}, **({'source': s['source']} if s.get('source') else {}))
                         for s in pack['sections']],
            'units': units, 'map': mp, 'gate': {'status': 'passed', 'calls': record}, 'warnings': pack['warnings'],
            **({'supplementRefs': {p: pack['refs'][p] for p in pack['supplementRefs']}} if pack.get('supplementRefs') else {})}


def cached_generate(call, workdir):
    """generate(prompt, system, key) over call(prompt, system) -> str (None = manual: write the prompt and stop). Every
    prompt and answer is kept in workdir as <key>.prompt.md / <key>.response.json, so a re-run never asks twice; an answer
    whose prompt has changed since (new report, parser or prompt version) is set aside as <key>.response.stale.json."""
    os.makedirs(workdir, exist_ok=True)

    def generate(prompt, system, key):
        rf = os.path.join(workdir, key + '.response.json')
        hf = os.path.join(workdir, key + '.prompt.sha256')
        digest = hashlib.sha256((system + '\n\n' + prompt).encode('utf-8')).hexdigest()
        if os.path.exists(rf):
            if not os.path.exists(hf) or open(hf).read().strip() == digest:
                return open(rf, encoding='utf-8').read()
            os.replace(rf, os.path.join(workdir, key + '.response.stale.json'))
        with open(os.path.join(workdir, key + '.prompt.md'), 'w', encoding='utf-8') as f:
            f.write('# SYSTEM\n\n%s\n\n# USER\n\n%s\n' % (system, prompt))
        with open(hf, 'w') as f:
            f.write(digest)
        if call is None:
            raise Pending(rf)
        text = call(prompt, system)
        with open(rf, 'w', encoding='utf-8') as f:
            f.write(text)
        return text
    return generate


def minimal_base(proteins, pathways=(), disease_id=None, name=None):
    """The part of a workspace that parse_source reads, built from a pipeline's own data: proteins as symbols, dicts
    ({id|gene|symbol, name, hr}) or {symbol: {...}}; pathways as dicts ({termId|native, proteinIds|intersections|genes})."""
    out = []
    items = proteins.items() if isinstance(proteins, dict) else ((None, p) for p in proteins or [])
    for k, p in items:
        if isinstance(p, str):
            p = {'id': p}
        p = dict(p or {})
        sym = p.get('id') or p.get('gene') or p.get('symbol') or k
        if sym:
            hr = p.get('hr', p.get('HR', p.get('hazard_ratio')))
            try:
                hr = float(hr) if hr is not None else None
            except (TypeError, ValueError):
                hr = None
            out.append({'id': str(sym), 'name': p.get('name') or p.get('desc') or p.get('description'), 'hr': hr})
    pws = []
    for w in pathways or []:
        tid = w.get('termId') or w.get('native') or w.get('term_id')
        mem = w.get('proteinIds') or w.get('intersections') or w.get('genes') or []
        if isinstance(mem, str):
            mem = re.findall(r"[A-Za-z0-9-]+", mem)
        if tid:
            pws.append({'termId': tid, 'proteinIds': list(mem)})
    return {'id': disease_id, 'name': name, 'proteins': out, 'pathways': pws}


# ------------------------------------------------------------------------------------------ merge into a workspace
MAP_TEXT = ('Select a protein, a pathway, a mechanism or a therapeutic implication. Everything on its chain stays highlighted and the rest '
            'fades; hover anything to preview it.')
EVIDENCE_TEXT = ('Each link of the map with its evidence type, primary studies and marks. Open a link to read the report sentences behind it, '
                 'with the conditions each finding was observed under.')


NAME_GENERIC = {'protein', 'polypeptide', 'chain', 'subunit', 'family', 'member', 'isoform', 'precursor', 'homolog', 'like', 'type',
                'domain', 'containing', 'putative', 'probable', 'factor'}


NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split())}
NAME_SYNONYMS = ((re.compile(r'\bmetallopeptidase'), 'metalloproteinase'),
                 (re.compile(r'\bcomplement component (\d+)\b'), r'complement component c\1'))


# Alternate names used in the 0411 hypertension report, keyed by the exact gene.
PROTEIN_ALIASES = {
    'MMP7': re.compile(r'\bmatrix metallo(?:proteinase|peptidase)[ -](?:7|seven)\b', re.I),
    'IL6ST': re.compile(r'\b(?:gp[ -]?130|glycoprotein[ -](?:130|one hundred (?:and )?thirty))\b', re.I),
}


def protein_named(symbol, name, text):
    """Does the text name the protein: its symbol, or every core word of its name ("neurofilament light chain" names
    NEFL, "Neurofilament light polypeptide")? Spelled-out numbers count as digits and "metallopeptidase" as
    "metalloproteinase", so "matrix metallopeptidase nine" names MMP9 ("Matrix metalloproteinase-9") and "galectin three"
    names LGALS3 ("Galectin-3")."""
    if re.search(r'(?<![A-Za-z0-9])%s(?![A-Za-z0-9])' % re.escape(symbol), text):
        return True
    alias = PROTEIN_ALIASES.get(symbol)
    if alias and alias.search(text):
        return True
    low = re.sub(r'\b(%s)\b' % '|'.join(NUMBER_WORDS), lambda m: NUMBER_WORDS[m.group(1)], text.lower())
    for rx, repl in NAME_SYNONYMS:
        low = rx.sub(repl, low)
    core = [t for t in re.findall(r'[a-z0-9]+', str(name or '').lower()) if t not in NAME_GENERIC and t not in STOPWORDS]

    def found(i, t):
        if t.isdigit() and i > 0:  # a number belongs to the word before it ("galectin 3"), at most one word apart ("chemokine ligand 16")
            return re.search(r'\b%s\w*(?:[\s-]+\w+)?[\s-]+%s\b' % (re.escape(core[i - 1]), t), low)
        return re.search(r'\b%s\b' % re.escape(t) if len(t) <= 2 else r'\b%s' % re.escape(t), low)
    return bool(core) and all(found(i, t) for i, t in enumerate(core))


def _n(n, one, many=None):
    return '%d %s' % (n, one if n == 1 else (many or one + 's'))


DISEASE_CTX_RE = re.compile(r'arthrit|disease|syndrome|infection|steatohepatitis|lupus|sclerosis|diabetes|models?\b', re.I)


def conditions(u):
    parts = [u['source']] if u.get('source') else []
    if u['design'] == 'review':
        parts.append('Review')
    elif u['design'] == 'mixed':
        parts.append('Primary + review')
    elif u['design'] == 'none':
        parts.append('Report statement, no citation')
    sp = u.get('species')
    parts.append(sp[:1].upper() + sp[1:] if sp else {'human': 'Human', 'model': 'Model system', 'both': 'Human + model'}.get(u['evidence'], ''))
    st = u.get('stage')
    # the report's disease context (e.g. osteoarthritis evidence in an arthritis report) is kept in "stage"; label it as such
    st = st and (('disease: ' if DISEASE_CTX_RE.search(st) else 'stage: ') + st)
    for x in (u.get('compartment'), st):
        if x:
            parts.append(x)
    if u.get('intervention'):
        parts.append('intervention: %s%s' % (u['intervention'], ' → rescue' if u.get('rescue') else ''))
    if u.get('hedged'):
        parts.append('hedged')
    if u.get('contrast'):
        parts.append('findings differ by condition')
    if u.get('limitation'):
        parts.append('states a limitation')
    return ' · '.join(p for p in parts if p)


def disease_label(cur, w):
    """Disease name for generated text. A report that opens with a descriptive sentence instead of '<name> (Disease code: …)'
    yields a whole sentence as the parsed name; then use the workspace's own name."""
    d = cur.get('disease')
    return d if d and len(d.split()) <= 6 else (w.get('_diseaseName') or w.get('name') or (cur.get('source') or {}).get('code') or 'the disease')


def apply_curation(w, cur, v1_path=None, allow_failed=False, curation_file=None, *, v3_path=None):
    """Write the generated mechanism layer into a report-derived workspace (in place): axes, mechanisms, drivers and
    outcomes, evidence links (with the report sentences behind them), implications and gaps, plus the links from
    proteins, pathways and references. Evidence types, study counts and rescue flags are computed from the units.
    Needs w['pathways'], w['proteins'], w['drugs'], w['references'] and w['implications'].
    Returns (status line, meta): meta holds the explorer tries, provenance and counts, or None when not applied."""
    status = (cur.get('gate') or {}).get('status')
    if status != 'passed' and not allow_failed:
        return 'not applied: gate status is %s (use --allow-failed-curation to apply it anyway)' % status, None
    source_format = cur['source'].get('format', 'v1')
    source_path = v3_path if source_format == 'v3' else v1_path
    if source_format == 'v3' and not source_path:
        return 'not applied: the v3 source report is required', None
    if source_path and _sha256(source_path) != cur['source']['sha256']:
        return 'not applied: the curation was made from another source report (SHA-256 differs); run curate_v1.py again on this report', None
    U = {u['id']: u for u in cur['units']}
    mp = cur['map']
    S = {s['id']: s for s in cur['sections']}
    term2pw = {p['termId']: p for p in w['pathways']}
    terms = {t['termId']: t for t in (w.get('enrichment') or []) + (w.get('supportingTerms') or [])}
    prot = {p['id']: p for p in w['proteins']}

    def strength(ids):
        us = [U[i] for i in ids if i in U]
        pm = list(dict.fromkeys(x for u in us for x in _primary(u)))
        rv = [x for u in us for x in u['reviewPmids'] if x not in pm]
        model = [x for u in us for x in _primary(u) if (u.get('primaryEvidence') or {}).get(x, u['evidence']) in ('model', 'both')]
        human = [x for u in us for x in _primary(u) if (u.get('primaryEvidence') or {}).get(x, u['evidence']) in ('human', 'both')]
        typ = 'mixed' if model and human else 'experimental' if model else 'human' if human else 'hypothesis'
        resc = list(dict.fromkeys(x for u in us if u['rescue'] for x in (_primary(u) or u['pmids'])))
        return {'type': typ, 'primary': pm, 'refs': list(dict.fromkeys(pm + rv)), 'model': list(dict.fromkeys(model)),
                'human': list(dict.fromkeys(human)), 'rescue': resc, 'interventions': list(dict.fromkeys(u['intervention'] for u in us if u['rescue'] and u['intervention']))}

    def ref_of(i):
        return {'kind': 'driver' if i.startswith('D') else 'outcome' if i.startswith('O') else 'mechanism', 'id': i}

    gaps_src = mp['gaps']
    evidence = []
    for e in mp['evidence']:
        st = strength(e['unitIds'])
        evidence.append({'id': e['id'], 'from': ref_of(e['from']), 'to': ref_of(e['to']), 'type': st['type'], 'studies': len(st['primary']),
                         'rescue': bool(st['rescue']), 'rescueNote': e.get('rescueNote') if st['rescue'] else None,
                         'label': e['label'], 'claim': e['claim'], 'refs': st['refs'], 'mark': e.get('mark') or None,
                         'gapIds': [g['id'] for g in gaps_src if set(g.get('unitIds') or []) & set(e['unitIds'])
                                    or any(r.get('kind') == 'mechanism' and r.get('id') in (e['from'], e['to']) for r in g.get('scope') or [])],
                         'sources': [{'text': U[i]['text'], 'refs': U[i]['pmids'], 'conditions': conditions(U[i])} for i in e['unitIds'] if i in U]})
    ev_of = {}
    for e in evidence:
        for r in (e['from'], e['to']):
            if r['kind'] == 'mechanism':
                ev_of.setdefault(r['id'], []).append(e['id'])

    mechanisms, mech_tags = [], {}
    for m in mp['mechanisms']:
        st = strength(m['unitIds'])
        pw = [term2pw[S[s]['termId']]['id'] for s in m['sections'] if S[s].get('termId') in term2pw]
        related = []
        for s in m['sections']:
            tid = S[s].get('termId')
            if tid and tid not in term2pw:
                t = terms.get(tid) or {}
                related.append({'source': t.get('source') or tid.split(':')[0], 'name': S[s]['name'], 'p': ('%.2g' % t['p']) if t.get('p') is not None else ''})
        tags = []
        if st['model']:
            tags.append({'kind': 'model', 'label': 'Tested in models'})
        if st['human']:
            tags.append({'kind': 'human', 'label': 'Associative in humans'})
        if not tags:
            tags.append({'kind': 'hypothesis', 'label': 'Proposed only'})
        mech_tags[m['id']] = tags
        marks = []
        if st['model'] and not st['human']:
            marks.append({'kind': 'untested', 'label': 'Not studied in humans in the cited papers'})
        prots = [p for p in m.get('proteinIds') or [] if p in prot]
        text = ' '.join(U[i]['text'] for i in m['unitIds'] if i in U)
        unnamed = [p for p in prots if not protein_named(p, prot[p].get('name'), text)]
        if unnamed:
            marks.append({'kind': 'gap', 'label': 'The cited sentences do not name %s' % ' or '.join(unnamed) if len(unnamed) < 3
                          else 'The cited sentences do not name %s or %s' % (', '.join(unnamed[:-1]), unnamed[-1])})
        drivers = [e['from']['id'] for e in evidence if e['to'] == {'kind': 'mechanism', 'id': m['id']} and e['from']['kind'] == 'driver']
        outcomes = [e['to']['id'] for e in evidence if e['from'] == {'kind': 'mechanism', 'id': m['id']} and e['to']['kind'] == 'outcome']
        mechanisms.append({'id': m['id'], 'axisId': m['axisId'], 'title': m['title'],
                           'subtitle': ' · '.join(list(m.get('keywords') or [])[:3] + [_n(len(st['refs']), 'paper')]),
                           'summary': m['summary'], 'pathwayIds': pw, 'proteinIds': prots, 'driverIds': list(dict.fromkeys(drivers)),
                           'outcomeIds': list(dict.fromkeys(outcomes)), 'evidenceIds': ev_of.get(m['id'], []), 'gapIds': [], 'refs': st['refs'],
                           'tags': tags, 'flag': m.get('flag') or None,
                           'rescue': {'count': len(st['rescue']), 'label': ' · '.join(st['interventions'][:3]) or 'rescue in models'} if st['rescue'] else None,
                           'relatedTerms': related, 'marks': marks})
    M = {m['id']: m for m in mechanisms}

    axes = []
    for a in mp['axes']:
        mids = [x for x in a['mechanismIds'] if x in M]
        st = strength([i for x in mp['mechanisms'] if x['id'] in mids for i in x['unitIds']])
        kinds = []
        for x in mids:
            for t in mech_tags[x]:
                if t['kind'] in ('model', 'human') and t not in kinds:
                    kinds.append(t)
        axes.append({'id': a['id'], 'title': a['title'], 'key': a['key'], 'limitation': a['limitation'],
                     'pathwayIds': list(dict.fromkeys(p for x in mids for p in M[x]['pathwayIds'])), 'mechanismIds': mids, 'tags': kinds,
                     'balance': {'human': {'label': 'Associative' if st['human'] else 'Not studied',
                                           'detail': _n(len(st['human']), 'study', 'studies') if st['human'] else 'No human study cited'},
                                 'model': {'label': 'Experimental' if st['model'] else 'Not tested',
                                           'detail': (_n(len(st['model']), 'study', 'studies') + (' · ' + _n(len(st['rescue']), 'rescue experiment') if st['rescue'] else ''))
                                           if st['model'] else 'No model study cited'}}})

    gaps = []
    for g in gaps_src:
        scope = [{'kind': r['kind'], 'id': r['id']} for r in g.get('scope') or []]
        gaps.append({'id': g['id'], 'question': g['question'], 'status': g['status'], 'answer': g['answer'], 'scope': scope,
                     'refs': list(dict.fromkeys(x for i in g.get('unitIds') or [] if i in U for x in U[i]['pmids']))})
        for r in scope:
            if r['kind'] == 'mechanism' and r['id'] in M:
                M[r['id']]['gapIds'].append(g['id'])
    for m in mechanisms:
        for g in gaps_src:
            if g['id'] not in m['gapIds'] and set(g.get('unitIds') or []) & set(next(x for x in mp['mechanisms'] if x['id'] == m['id'])['unitIds']):
                m['gapIds'].append(g['id'])

    supp = cur['source'].get('supplements') or []
    src_note = 'Mechanism map generated from the %s report (%s)%s with the BioRELAY curation prompts (%s) and checked by the evidence gate.' % (
        source_format, cur['source']['file'], ''.join(' and the literature sections of the %s (%s)' % (x['label'], x['file']) for x in supp), cur.get('prompts'))
    ev = {e['id']: e for e in evidence}
    imps = []
    for t in mp['implications']:
        links = [{'mechanismId': l['mechanismId'], 'evidenceId': l.get('evidenceId')} for l in t.get('links') or []]
        evids = [l['evidenceId'] for l in links if l['evidenceId']]
        mids = list(dict.fromkeys(l['mechanismId'] for l in links))
        imps.append({'id': t['id'], 'group': 'map', 'kind': t['kind'], 'tag': t['tag'], 'title': t['title'], 'body': t['body'],
                     'proteinIds': [p for p in t.get('proteinIds') or [] if p in prot], 'mechanismIds': mids, 'mechanismLinks': links,
                     'pathwayIds': list(dict.fromkeys(p for x in mids if x in M for p in M[x]['pathwayIds'])), 'drugIds': [],
                     'evidenceIds': evids, 'refs': list(dict.fromkeys(r for x in evids for r in ev[x]['refs'])), 'source': src_note,
                     'note': 'Generated; not reviewed by a curator.'})
    # drug records (DGIdb) for proteins of the map: a line without evidence weight
    drugs = [d for d in w.get('drugs') or [] if d.get('kind') == 'drug']
    on_map = {p for m in mechanisms for p in m['proteinIds']}
    targets = sorted({g for d in drugs for g in d['targetIds'] if g in on_map})
    # a drug line goes only to mechanisms whose cited sentences name the target protein
    mtext = {m['id']: ' '.join(U[i]['text'] for i in m['unitIds'] if i in U) for m in mp['mechanisms']}
    drug_mechs = [m['id'] for m in mechanisms if any(g in m['proteinIds'] and protein_named(g, prot[g].get('name'), mtext[m['id']]) for g in targets)]
    if targets:
        ds = [d for d in drugs if set(d['targetIds']) & set(targets)]
        tid = 'T%d' % (max([int(x['id'][1:]) for x in imps if x['id'][1:].isdigit()] or [0]) + 1)
        imps.append({'id': tid, 'group': 'map', 'kind': 'caution', 'tag': 'Drug records', 'title': 'DGIdb drugs act on %s' % ', '.join(targets),
                     'body': 'DGIdb lists %d drug%s acting on %s. These are drug–gene records from the run, not evidence that any of them treats %s.' % (
                         len(ds), '' if len(ds) == 1 else 's', ', '.join(targets), disease_label(cur, w)),
                     'proteinIds': targets, 'mechanismIds': drug_mechs, 'mechanismLinks': [{'mechanismId': x, 'evidenceId': None} for x in drug_mechs],
                     'pathwayIds': [], 'drugIds': [d['id'] for d in ds], 'evidenceIds': [], 'refs': [], 'source': 'DGIdb drug–gene interactions (v3 report)',
                     'note': 'A drug record, not evidence of benefit.'})

    # write into the workspace
    w['axes'], w['mechanisms'], w['evidence'], w['gaps'] = axes, mechanisms, evidence, gaps
    w['contextNodes'] = [{'id': c['id'], 'role': c['role'], 'title': c['title'], 'subtitle': c.get('subtitle') or '', 'note': None} for c in mp['contextNodes']]
    w['implications'] = [t for t in w.get('implications') or [] if t.get('group') != 'map'] + imps
    for p in w['proteins']:
        p['mechanismIds'] = [m['id'] for m in mechanisms if p['id'] in m['proteinIds']]
        p['gapIds'] = list(dict.fromkeys([g['id'] for g in gaps if {'kind': 'protein', 'id': p['id']} in g['scope']] +
                                         [g for m in mechanisms if p['id'] in m['proteinIds'] for g in m['gapIds']]))
    for pw in w['pathways']:
        ms = [m for m in mechanisms if pw['id'] in m['pathwayIds']]
        pw['mechanismIds'] = [m['id'] for m in ms]
        pw['axisId'] = ms[0]['axisId'] if ms else None
    cited = {x for u in cur['units'] for x in u['pmids']}
    have = {r['id'] for r in w.get('references') or []}
    for pm, r in (cur.get('supplementRefs') or {}).items():
        if pm in cited and pm not in have:  # papers of the supplementary report that the map cites; n = None keeps them out of the report's count
            w['references'].append({'id': pm, 'n': None, 'authors': r.get('authors') or '', 'title': r.get('title') or '', 'journal': r.get('journal') or '',
                                    'year': r.get('year') or '', 'design': None, 'designGroup': None, 'finding': None, 'cites': [], 'sections': []})
    refs = {r['id']: r for r in w.get('references') or []}
    for kind, coll in (('mechanism', mechanisms), ('evidence', evidence), ('gap', gaps)):
        for x in coll:
            for pm in x['refs']:
                if pm in refs and {'kind': kind, 'id': x['id']} not in refs[pm]['cites']:
                    refs[pm]['cites'].append({'kind': kind, 'id': x['id']})
    # suggested starting points for the explorer
    tries = []
    lab = {**{m['id']: m['title'] for m in mechanisms}, **{c['id']: c['title'] for c in w['contextNodes']}}
    best = max(mechanisms, key=lambda m: len(m['refs']), default=None)
    if best:
        tries.append({'label': best['title'], 'why': 'The mechanism with the most cited papers', 'focus': {'kind': 'mechanism', 'id': best['id']}})
    conf = next((e for e in evidence if e['mark'] and e['mark']['kind'] == 'Conflict'), None)
    if conf:
        tries.append({'label': '%s → %s' % (lab.get(conf['from']['id']), lab.get(conf['to']['id'])), 'why': 'Findings disagree, and the map keeps both',
                      'focus': {'kind': 'evidence', 'id': conf['id']}})
    hyp = next((e for e in evidence if e['type'] == 'hypothesis'), None)
    if hyp:
        tries.append({'label': '%s → %s' % (lab.get(hyp['from']['id']), lab.get(hyp['to']['id'])), 'why': 'A proposed link with no primary study',
                      'focus': {'kind': 'evidence', 'id': hyp['id']}})
    meta = {'tries': tries, 'note': src_note + ' Not reviewed by a curator.',
            'counts': {'mechanisms': len(mechanisms), 'axes': len(axes), 'links': len(evidence), 'implications': len(imps), 'gaps': len(gaps),
                       'marked': sum(1 for e in evidence if e['mark']), 'conflicts': len(mp.get('conflicts') or [])},
            'provenance': dict({'method': 'generated', 'model': cur.get('model'), 'prompts': cur.get('prompts'), 'gate': status, 'reviewed': False,
                                'file': curation_file or 'curation.json', 'source': cur['source']['file'], 'generatedAt': cur.get('generatedAt')},
                               **({'supplements': [{k: x[k] for k in ('file', 'label', 'sha256')} for x in cur['source']['supplements']]}
                                  if cur["source"].get("supplements") else {}))}
    return 'applied: %d axes, %d mechanisms, %d links (%d marked), %d implications, %d gaps' % (
        len(axes), len(mechanisms), len(evidence), meta['counts']['marked'], len(imps), len(gaps)), meta


# ------------------------------------------------------------------------------------------ cli
def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
