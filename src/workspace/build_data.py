#!/usr/bin/env python3
"""Build the unified Disease Schema (schema/disease.schema.json) for every BioRELAY disease workspace.

The last step of a BioRELAY generation: S* and R (run.py), D (generate_v3.py) and the mechanism layer read from R
(WorkspaceAgent, run.py step 9) are merged into one workspace JSON per disease.

  python run.py --disease alzheimer depression --result-dir results_<name>      # S*, R, <stem>.curation.json
  python generate_v3.py --batch --html-dir results_<name>                       # D: <stem>_v3_auto.html
  python workspace/build_data.py --results results_<name>                       # -> results_<name>/workspace/
  python workspace/validate.py --data results_<name>/workspace

Every value comes from a BioRELAY run folder; nothing is typed in by hand except the display metadata in DISEASES and,
when given, a hand-curated layer (--ad-curated, the approved AD mechanism & evidence canvas of BioRELAY-workspace).

Per disease folder the script reads <name>_v1.html (narrative report + references), <name>_v3_auto.html (interactive report:
protein ranking, displayed pathways, PPI, DGIdb drugs, candidate targets), cache/ranked_significant_pubmed_df.csv (every
enriched term), cache/supporting_evidence.csv (non-pathway evidence terms) and the STRING images in imgs/.
Output (default <results>/workspace/): index.json, diseases/<id>.json, img/<id>/*.

A report-derived workspace gets a mechanism layer (axes, mechanisms, typed evidence links, implications, research questions)
from <name>.curation.json in the run folder (written by WorkspaceAgent), or from <id>.curation.json in --curations, which
wins when both exist. Either way it is applied only if its gate passed and its source SHA-256 matches the report it was
made from. See docs/CURATION.md. Rebuild one disease into a scratch folder with
  python workspace/build_data.py --results <run> --only depression --out /tmp/data

This file is BioRELAY-workspace's etl/build_data.py (commit 17870dc) with these changes: run folders are found under
run.py's names as well as the earlier ones (run_folder); the curation WorkspaceAgent wrote beside the report is read
(curation_file); the hand-curated AD layer is optional (--ad-curated); a disease is pending when its folder holds no
report, and one without a run folder, or with R but no D, is left out of the build instead of stopping it; --out
defaults to <results>/workspace.
"""
import argparse, ast, csv, datetime, hashlib, html, json, math, os, re, shutil, subprocess, sys

csv.field_size_limit(10 ** 9)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from curate_v1 import EVIDENCE_TEXT, MAP_TEXT, apply_curation  # noqa: E402
SCHEMA_VERSION = '1.0.0'
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.append(ROOT)
from agents import disease_names  # noqa: E402  (run.py's folder names; standard library only)
UKB = 'UK Biobank Pharma Proteomics Project (UKB-PPP)'

DISEASES = [
    dict(id='alzheimers-disease', csv='Alzheimer_disease.csv', name="Alzheimer's disease", abbr='AD', endpoint='Alzheimer disease', category='Neurodegenerative disease', icon='brain', folder='alzheimer', curated=True),
    dict(id='rheumatoid-arthritis', csv='Rheumatoid_arthritis.csv', name='Rheumatoid arthritis', abbr='RA', endpoint='Rheumatoid arthritis', category='Autoimmune disease', icon='joint', folder='arthritis'),
    dict(id='depression', csv='Depression.csv', name='Depression', abbr=None, endpoint='Depression', category='Mental disorder', icon='mind', folder='depression'),
    dict(id='type-2-diabetes', csv='Type_2_diabetes_without_complications.csv', name='Type 2 diabetes', abbr='T2D', endpoint='Type 2 diabetes without complications', category='Metabolic disease', icon='pancreas', folder='diabetes'),
    dict(id='heart-failure', csv='Heart_failure,_strict.csv', name='Heart failure', abbr='HF', endpoint='Heart failure, strict', category='Cardiovascular disease', icon='heart', folder='heartfailure'),
    dict(id='parkinsons-disease', csv="Parkinson's_disease.csv", name="Parkinson's disease", abbr='PD', endpoint="Parkinson's disease", category='Neurodegenerative disease', icon='neuron', folder='parkinsons'),
    dict(id='stroke', csv='Stroke,_including_SAH.csv', name='Stroke', abbr=None, endpoint='Stroke, including SAH', category='Cerebrovascular disease', icon='stroke', folder='stroke'),
    dict(id='atrial-fibrillation', csv='Atrial_fibrillation_and_flutter.csv', name='Atrial fibrillation & flutter', abbr='AF', endpoint='Atrial fibrillation and flutter', category='Cardiac arrhythmia', icon='rhythm', folder='arrhythmia'),
    dict(id='chronic-kidney-disease', csv='Chronic_kidney_disease.csv', name='Chronic kidney disease', abbr='CKD', endpoint='Chronic kidney disease', category='Kidney disease', icon='kidney', folder='kidneydisease'),
    dict(id='essential-hypertension', csv='Hypertension,_essential.csv', name='Essential hypertension', abbr='HTN', endpoint='Hypertension, essential', category='Cardiovascular disease', icon='pressure', folder='hypertension'),
    dict(id='liver-cirrhosis', csv='Fibrosis_and_cirrhosis_of_liver.csv', name='Liver cirrhosis', abbr='LC', endpoint='Liver cirrhosis', category='Chronic liver disease', icon='liver', folder='livercirrhosis'),
]

SOURCE_NAMES = {'GO:BP': 'GO biological process', 'GO:MF': 'GO molecular function', 'GO:CC': 'GO cellular component', 'REAC': 'Reactome',
                'KEGG': 'KEGG', 'WP': 'WikiPathways', 'HPA': 'Human Protein Atlas', 'HP': 'Human Phenotype Ontology', 'TF': 'TRANSFAC',
                'CORUM': 'CORUM', 'MIRNA': 'miRTarBase'}


def run_folder(results, cfg):
    """The run folder of a disease: run.py's name for its CSV (agents/disease_names.py, e.g. alzheimer_disease), or the
    name earlier generations used (cfg['folder'], e.g. alzheimer). The first that exists; run.py's name otherwise."""
    names = [disease_names.folder(cfg['csv'])] if cfg.get('csv') else []
    names += [cfg['folder']] if cfg['folder'] not in names else []
    for name in names:
        if os.path.isdir(os.path.join(results, name)):
            return os.path.join(results, name)
    return os.path.join(results, names[0])


def report_file(folder, suffix):
    found = sorted(f for f in os.listdir(folder) if f.endswith(suffix)) if os.path.isdir(folder) else []
    return os.path.join(folder, found[0]) if found else None


def curation_file(cfg, folder, curations=None):
    """(path, label) of the curation to apply, or None. A file in --curations (<id>.curation.json: hand-edited, or made
    elsewhere) wins over the one WorkspaceAgent wrote beside the report (<name>.curation.json)."""
    if curations:
        path = os.path.join(curations, cfg['id'] + '.curation.json')
        if os.path.exists(path):
            return path, (os.path.relpath(path, ROOT) if os.path.abspath(path).startswith(ROOT + os.sep) else os.path.basename(path))
    v1 = report_file(folder, '_v1.html')
    if v1:
        path = v1[:-len('_v1.html')] + '.curation.json'
        if os.path.exists(path):
            return path, os.path.join(os.path.basename(folder), os.path.basename(path))
    return None

# ----------------------------------------------------------------------------------------------- text helpers
SUP = str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻', '0123456789-')
PUBMED_A = re.compile(r'<a\b[^>]*href="https?://pubmed\.ncbi\.nlm\.nih\.gov/(\d+)/?"[^>]*>(.*?)</a>', re.S)


def plain(fragment):
    t = re.sub(r'<br\s*/?>', ' ', fragment or '')
    t = re.sub(r'<[^>]+>', '', t)
    t = html.unescape(t).replace('\xa0', ' ')
    return re.sub(r'\s+', ' ', t).strip()


def rich(fragment):
    """HTML fragment -> RichText: PubMed anchors become [@PMID] citation tokens, everything else plain text."""
    t = PUBMED_A.sub(lambda m: ' [@%s] ' % m.group(1), fragment or '')
    t = plain(t)
    t = re.sub(r'\s+([.,;:)])', r'\1', t)
    t = re.sub(r'\(\s+', '(', t)
    return t


def pmids_in(fragment):
    return list(dict.fromkeys(re.findall(r'pubmed\.ncbi\.nlm\.nih\.gov/(\d+)', fragment or '')))


def cites_in(text):
    return list(dict.fromkeys(re.findall(r'\[@(\d+)\]', text or '')))


def num(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return None if (isinstance(v, float) and math.isnan(v)) else v
    s = str(v).strip().replace(',', '')
    if s in ('', 'nan', 'None', 'NaN', '—', '-'):
        return None
    m = re.fullmatch(r'([\d.]+)\s*[×x]\s*10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹\-0-9]+)', s)
    if m:
        return float(m.group(1)) * 10 ** int(m.group(2).translate(SUP))
    try:
        return float(s)
    except ValueError:
        return None


def intn(v):
    x = num(v)
    return int(x) if x is not None else None


def slugify(s, used):
    base = re.sub(r'[^a-z0-9]+', '-', s.lower()).strip('-')[:60] or 'section'
    k, i = base, 2
    while k in used:
        k, i = '%s-%d' % (base, i), i + 1
    used.add(k)
    return k


def first_sentence(text):
    m = re.match(r'(.+?[.])(\s+[A-Z(]|$)', text)
    return (m.group(1) if m else text).strip()


def strip_code(text):
    return re.sub(r'\s*\((?:[Dd]isease code|coded as)[^)]*\)', '', text).replace(' ,', ',').strip()


# ----------------------------------------------------------------------------------------------- v1 narrative report
AUTH = r"[^,.]{1,60} [A-Z][A-Za-z]{0,3}(?:-[A-Z]{1,2})?(?: (?:Sr|Jr|2nd|3rd|II|III|IV))?"


def parse_refs(refs_html):
    refs = {}
    for m in re.finditer(r'<p><a href="https://pubmed\.ncbi\.nlm\.nih\.gov/(\d+)">(\d+)</a>\s*(.*?)</p>', refs_html, re.S):
        pmid, n, body = m.group(1), int(m.group(2)), m.group(3)
        jm = re.search(r'<em>(.*?)</em>\.?\s*(.*)$', body, re.S)
        pre = plain(body[:jm.start()] if jm else body)
        journal = plain(jm.group(1)) if jm else ''
        date = plain(jm.group(2)).rstrip('.') if jm else ''
        authors, title = '', pre
        for dm in re.finditer(r'\. ', pre):
            head = pre[:dm.start()]
            if all(re.fullmatch(AUTH, a) for a in head.split(', ')):
                authors, title = head.strip(), pre[dm.end():].strip()
            break
        title = re.sub(r'\.\.+$', '.', title).strip()
        if title and not title.endswith(('.', '?', '!')):
            title += '.'
        ym = re.search(r'(19|20)\d\d', date)
        if pmid not in refs:
            refs[pmid] = {'id': pmid, 'n': n, 'authors': authors, 'title': title, 'journal': journal, 'year': ym.group(0) if ym else ''}
    return refs


def parse_table(tbl_html):
    rows = re.findall(r'<tr.*?</tr>', tbl_html, re.S)
    cells = [[plain(c) for c in re.findall(r'<t[hd][^>]*>(.*?)</t[hd]>', r, re.S)] for r in rows]
    cells = [r for r in cells if r]
    return (cells[0], cells[1:]) if cells else ([], [])


def parse_v1(path):
    s = open(path, encoding='utf-8').read()
    body = s.split('<body>', 1)[-1]
    main, _, refs_html = body.partition('<h2>References</h2>')
    refs = parse_refs(refs_html)
    sections, used, cur, caption = [], set(), None, None
    tables = []
    for m in re.finditer(r'<(h2|h3)[^>]*>(.*?)</\1>|<p[^>]*>(.*?)</p>|<table.*?</table>|<(h4|strong)[^>]*>(.*?)</\4>', main, re.S):
        if m.group(1):
            title = plain(m.group(2))
            cur = {'id': slugify(title, used), 'title': title, 'level': int(m.group(1)[1]), 'blocks': []}
            sections.append(cur)
            caption = None
        elif m.group(3) is not None:
            txt = rich(m.group(3))
            if not txt or cur is None:
                continue
            if re.match(r'Table \d', txt) or (len(txt) < 48 and not txt.endswith('.')):
                caption = txt if caption is None or re.match(r'Table \d', txt) else caption + ' · ' + txt
                if re.match(r'Table \d', txt):
                    continue
                continue
            cur['blocks'].append({'type': 'p', 'text': txt})
        elif m.group(4):
            txt = plain(m.group(5))
            if txt and len(txt) < 120:
                caption = txt if caption is None or re.match(r'Table \d', txt) else caption
        else:
            cols, rows = parse_table(m.group(0))
            if cur is not None and cols:
                cap = caption or 'Table'
                cur['blocks'].append({'type': 'table', 'caption': cap, 'columns': cols, 'rows': rows})
                tables.append({'caption': cap, 'columns': cols, 'rows': rows, 'section': cur['id']})
            caption = re.sub(r' · .*$', '', caption) if caption and caption.startswith('Table') else None
    intro = next((sec for sec in sections if sec['title'].lower() == 'introduction'), None)
    intro_txt = ' '.join(b['text'] for b in intro['blocks'] if b['type'] == 'p') if intro else ''
    info = {}
    m = re.search(r'([\d,]+) controls and ([\d,]+) cases', intro_txt)
    if m:
        info['controls'], info['cases'] = int(m.group(1).replace(',', '')), int(m.group(2).replace(',', ''))
    m = re.search(r'([\d,]+) (?:significantly )?enriched (?:biological )?(?:pathways|terms)', intro_txt) or re.search(r'([\d,]+) significantly enriched', intro_txt)
    if m:
        info['enriched'] = int(m.group(1).replace(',', ''))
    m = re.search(r'levels of ([\d,]+) plasma proteins', intro_txt)
    if m:
        info['proteins'] = int(m.group(1).replace(',', ''))
    m = re.search(r'P\s*<\s*(0\.0*1|1\s*×\s*10⁻⁹)', intro_txt)
    info['threshold'] = 'P < 1 × 10⁻⁹' if m else None
    info['description'] = strip_code(first_sentence(intro_txt)) if intro_txt else ''
    # citation -> section map (for reference "cited in")
    for sec in sections:
        sec['cites'] = list(dict.fromkeys(c for b in sec['blocks'] if b['type'] == 'p' for c in cites_in(b['text'])))
    return {'sections': sections, 'refs': refs, 'tables': tables, 'info': info}


# ----------------------------------------------------------------------------------------------- v3 interactive report
def extract_vars(path, tmpdir):
    out = os.path.join(tmpdir, re.sub(r'[^A-Za-z0-9]+', '_', os.path.basename(path)) + '.json')
    subprocess.run(['node', os.path.join(HERE, 'extract_vars.cjs'), path, out], check=True, capture_output=True)
    return json.load(open(out))


def els_of(data):
    nodes, edges = [], []
    for e in data.get('elements') or []:
        d = e.get('data', e)
        (edges if 'source' in d and 'target' in d else nodes).append(d)
    return nodes, edges


def first_table_after(s, marker):
    i = s.find(marker)
    if i < 0:
        return None, -1
    j = s.find('<table', i)
    k = s.find('</table>', j)
    if j < 0 or k < 0 or j - i > 4000:
        return None, -1
    return s[j:k + 8], i


def parse_v3_html(path):
    s = open(path, encoding='utf-8').read()
    out = {'candidates': [], 'axes': [], 'caution': None, 'cautionRefs': [], 'summaries': {}, 'images': {}, 'candidateNote': None}
    tbl, i = first_table_after(s, 'Candidate drug targets</h3>')
    if tbl:
        note = re.search(r'</h3>\s*(?:<p[^>]*>)?(.*?)(?:</p>|<table|<div)', s[i:i + 3000], re.S)
        out['candidateNote'] = plain(note.group(1)) if note else None
        for r in re.findall(r'<tr.*?</tr>', tbl, re.S)[1:]:
            cells = re.findall(r'<td[^>]*>(.*?)</td>', r, re.S)
            if len(cells) < 4:
                continue
            first = cells[0]
            gm = re.match(r'\s*(?:<[^>]+>\s*)*([A-Za-z0-9\-\.]+)', first)
            gene = gm.group(1) if gm else plain(first).split(' ')[0]
            name = plain(first)[len(gene):].strip() or None
            ev = plain(cells[1])
            hr = re.search(r'HR=([\d.]+)', ev)
            p = re.search(r'P=([\d.eE\-+]+)', ev)
            out['candidates'].append({'gene': gene, 'name': name, 'evidence': ev, 'drugEvidence': plain(cells[2]), 'tier': plain(cells[3]),
                                      'hr': num(hr.group(1)) if hr else None, 'p': num(p.group(1)) if p else None})
    i = s.find('Drug/pathway-level therapeutic context</h3>')
    if i >= 0:
        ul = re.search(r'<ul class="axis-list">(.*?)</ul>', s[i:i + 20000], re.S)
        for li in re.findall(r'<li>(.*?)</li>', ul.group(1) if ul else '', re.S):
            title = re.search(r'<strong>(.*?)</strong>', li, re.S)
            spans = re.findall(r'<span[^>]*>(.*?)</span>', li, re.S)
            meta = plain(spans[0]) if spans else ''
            pw = re.search(r'pathways:\s*(.*?)(?:;\s*candidate proteins:|$)', meta)
            cp = re.search(r'candidate proteins:\s*(.*)$', meta)
            out['axes'].append({'title': plain(title.group(1)) if title else '', 'pathways': [x.strip() for x in pw.group(1).split(',')] if pw else [],
                                'proteins': [x.strip() for x in cp.group(1).split(',') if x.strip()] if cp else [],
                                'text': plain(spans[-1]) if len(spans) > 1 else ''})
    i = s.find('Clinical-practice caution</h3>')
    if i >= 0:
        cm = re.search(r'<div class="clinical-caution">(.*?)</div>', s[i:i + 6000], re.S)
        out['caution'] = plain(cm.group(1)) if cm else None
        sup = re.search(r'PubMed support for the candidate target evidence summarized here:(.*?)</p>', s[i:i + 20000], re.S)
        out['cautionRefs'] = pmids_in(sup.group(1)) if sup else []
    # displayed pathway sections: agent summary + STRING image
    k = s.find('Key Enriched Pathways')
    heads = [(m.start(), plain(m.group(1))) for m in re.finditer(r'<h3[^>]*>(.*?)</h3>', s[k:], re.S)] if k >= 0 else []
    for n, (pos, title) in enumerate(heads):
        tm = re.search(r'\(([A-Za-z]+:[^)]+)\)\s*$', title)
        if not tm or not re.match(r'\d+\.', title):
            continue
        end = heads[n + 1][0] if n + 1 < len(heads) else pos + 60000
        chunk = s[k + pos:k + end]
        txt = plain(chunk)
        am = re.search(r'Agent Summary:\s*(.*?)\s*Read Context', txt)
        if am:
            out['summaries'][tm.group(1)] = rich(re.split(r'Agent Summary:', chunk, maxsplit=1)[1].split('Read Context')[0]) if 'Agent Summary:' in chunk else am.group(1)
        im = re.search(r'<img[^>]+src="([^"]+)"', chunk)
        if im:
            out['images'][tm.group(1)] = os.path.basename(im.group(1))
    return out


# ----------------------------------------------------------------------------------------------- enrichment csv
def read_enrichment(path, displayed_terms):
    if not path or not os.path.exists(path):
        return []
    out = []
    for r in csv.DictReader(open(path, encoding='utf-8')):
        try:
            prots = ast.literal_eval(r.get('intersections') or '[]')
        except (ValueError, SyntaxError):
            prots = re.findall(r"'([^']+)'", r.get('intersections') or '')
        out.append({'termId': r['native'], 'name': r['name'], 'source': SOURCE_NAMES.get(r.get('source'), r.get('source')),
                    'group': r.get('group_label') or None, 'p': num(r.get('p_value')), 'score': num(r.get('score')),
                    'termSize': intn(r.get('term_size')), 'overlap': intn(r.get('intersection_size')) or len(prots),
                    'proteinIds': list(prots), 'displayed': r['native'] in displayed_terms})
    out.sort(key=lambda t: (t['p'] if t['p'] is not None else 1))
    return out


# ----------------------------------------------------------------------------------------------- images
def copy_image(src, dest_dir, name):
    """Copy a report image as WebP named <name>-<content hash>: a new run's image never reuses an older render, and browsers never keep a stale copy."""
    os.makedirs(dest_dir, exist_ok=True)
    digest = hashlib.sha1(open(src, 'rb').read()).hexdigest()[:8]
    base = '%s-%s' % (name, digest)
    for ext in ('.webp', '.png'):
        if os.path.exists(os.path.join(dest_dir, base + ext)):
            return base + ext
    same = re.compile(r'^%s(-[0-9a-f]{8})?\.(webp|png)$' % re.escape(name))
    for f in os.listdir(dest_dir):
        if same.match(f):
            os.remove(os.path.join(dest_dir, f))
    name = base
    try:
        from PIL import Image
        im = Image.open(src)
        im.load()
        if im.mode not in ('RGB', 'RGBA'):
            im = im.convert('RGBA')
        if im.width > 1400:
            im = im.resize((1400, round(im.height * 1400 / im.width)), Image.LANCZOS)
        dest = os.path.join(dest_dir, name + '.webp')
        im.save(dest, 'WEBP', quality=80, method=4)
    except Exception:
        dest = os.path.join(dest_dir, name + '.png')
        shutil.copyfile(src, dest)
    return os.path.basename(dest)


def term_slug(term):
    return re.sub(r'[^A-Za-z0-9]+', '-', term).strip('-').lower()


# ----------------------------------------------------------------------------------------------- shared assembly
def reference_list(v1refs, extra):
    refs = dict(v1refs)
    for pmid, r in extra.items():
        if pmid not in refs:
            refs[pmid] = r
    return refs


def finish_references(refs, proteins, pathways, sections, extra_cites=None):
    cites = {pmid: [] for pmid in refs}
    def add(pmid, kind, id_):
        if pmid in cites and {'kind': kind, 'id': id_} not in cites[pmid]:
            cites[pmid].append({'kind': kind, 'id': id_})
    for p in proteins:
        for pm in p['refs']:
            add(pm, 'protein', p['id'])
    for w in pathways:
        for pm in w['refs']:
            add(pm, 'pathway', w['id'])
    for kind, id_, pms in (extra_cites or []):
        for pm in pms:
            add(pm, kind, id_)
    out = []
    for pmid, r in refs.items():
        sec = [s_['id'] for s_ in sections if pmid in s_.get('cites', [])]
        out.append({'id': pmid, 'n': r.get('n'), 'authors': r.get('authors', ''), 'title': r.get('title', ''), 'journal': r.get('journal', ''),
                    'year': r.get('year', ''), 'design': r.get('design'), 'designGroup': r.get('designGroup'), 'finding': r.get('finding'),
                    'cites': cites.get(pmid, []), 'sections': sec})
    out.sort(key=lambda r: (r['n'] is None, r['n'] or 0, r['id']))
    return out


def report_sections(v1):
    return [{'id': s_['id'], 'title': s_['title'], 'level': s_['level'], 'blocks': s_['blocks']} for s_ in v1['sections']]


def methods_info(curated):
    steps = [
        {'step': 'Protein–disease association', 'detail': 'Plasma proteins associated with incident disease in the ' + UKB + ' after Bonferroni correction (P < 1 × 10⁻⁹); effect sizes are hazard ratios (HR).'},
        {'step': 'Functional enrichment', 'detail': 'Associated proteins are tested against GO (BP, MF, CC), Reactome, KEGG, WikiPathways, Human Protein Atlas, HPO and regulatory resources; terms are ranked by a combined score (lower = better).'},
        {'step': 'Literature grounding', 'detail': 'PubMed is searched for each top-ranked term; every narrative statement carries the PubMed IDs it rests on.'},
        {'step': 'Protein literature ranking', 'detail': 'Proteins are ranked by the number of distinct PubMed references that mention them across the displayed pathway sections.'},
        {'step': 'Network and drug context', 'detail': 'STRING protein–protein interactions (retained high-confidence edges) and recorded drug–target interactions.'},
    ]
    if curated:
        steps.append({'step': 'Curated mechanism layer', 'detail': 'Mechanisms, typed evidence links, therapeutic implications and research questions were curated from the narrative and interactive reports; every claim keeps its PubMed IDs.'})
    return {'summary': 'UKB-PPP · Association screening · Pathway enrichment · STRING · PubMed · Drug targets', 'sources': '', 'pipeline': steps, 'caveats': [
        'Plasma associations do not establish causality or the direction of effect.',
        'Enrichment suggests involvement of a biological process, not a role for any single protein.',
        'Literature counts are section-linked (papers in a protein’s pathway sections), not protein-specific.',
        'Drug links in the report are not treatment recommendations.']}


def n_report_refs(w):
    """Papers of the run's own report; papers added from a supplementary report (n = None) are counted separately."""
    return len([r for r in w['references'] if r['n'] is not None])


def supplement_note(w):
    extra = len(w['references']) - n_report_refs(w)
    supp = ((w.get('_curation') or {}).get('provenance') or {}).get('supplements') or []
    return (' The mechanism map also draws on the literature sections of the %s, adding %d cited papers.' % (' and '.join(x['label'] for x in supp), extra)) if supp else ''


def counts_of(w):
    return {'proteins': len(w['proteins']) if w['proteins'] else w['_proteinCount'], 'pathwaysEnriched': w['_enriched'],
            'pathwaysDisplayed': len(w['pathways']), 'references': n_report_refs(w),
            'participants': (w['cohort']['cases'] or 0) + (w['cohort']['controls'] or 0) if w['cohort']['cases'] else None,
            'cases': w['cohort']['cases'], 'mechanisms': len(w['mechanisms']), 'implications': len([t for t in w['implications'] if t['group'] == 'map']),
            'candidates': len(w['candidates']), 'drugs': len([d for d in w['drugs'] if d['kind'] == 'drug']), 'gaps': len(w['gaps'])}


def fmt_p(p):
    if p is None:
        return '—'
    if p >= 0.001:
        return ('%.3f' % p).rstrip('0')
    m, e = ('%.1e' % p).split('e')
    return '%s × 10%s' % (m, str(int(e)).translate(str.maketrans('0123456789-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻')))


def fmt_hr(hr):
    return '%.2f' % hr if hr is not None else '—'


# ----------------------------------------------------------------------------------------------- report-derived workspace
def apply_page(w, page, v1):
    """Overlay hand-written page texts on a report-derived workspace: overview takeaway, brief, an introduction laid out from the
    report's own paragraphs ({"from": {"section": <v1 section id>, "paragraphs": [i, ...]}}), therapeutics texts, clinical
    implications and guide entries. Every field is optional; the mechanism layer and the data are not touched."""
    ov = page.get('overview') or {}
    for k in ('takeaway', 'caveats'):
        if k in ov:
            w['overview'][k] = ov[k]
    if page.get('brief'):
        w['overview']['brief'] = page['brief']
    if page.get('introduction'):
        secs = {s_['id']: [b['text'] for b in s_['blocks'] if b['type'] == 'p'] for s_ in v1['sections']}
        intro = []
        for x in page['introduction']:
            src = x.get('from')
            paras = list(x.get('paragraphs') or [])
            if src:
                pool = secs[src['section']]
                paras += [pool[i] for i in src['paragraphs']]
            intro.append({'id': x['id'], 'title': x['title'], 'paragraphs': [tidy_numbers(t) for t in paras], 'caption': x.get('caption'), 'note': x.get('note')})
        w['introduction'] = intro
    if page.get('therapeutics'):
        w['therapeutics'].update(page['therapeutics'])
    for n, c in enumerate(page.get('clinical') or [], 1):
        w['implications'].append({'id': 'C%d' % n, 'group': 'clinical', 'kind': 'clinical', 'tag': 'Clinical implication', 'title': c['title'], 'body': c['body'],
                                  'proteinIds': c.get('proteinIds', []), 'mechanismIds': c.get('mechanismIds', []), 'mechanismLinks': [], 'pathwayIds': [], 'drugIds': [],
                                  'evidenceIds': c.get('evidenceIds', []), 'refs': c.get('refs', []), 'source': c.get('source', 'Clinical implications (v1 report, curated page text)'), 'note': None})
    for view, g in (page.get('guide') or {}).items():
        if isinstance(g, dict) and isinstance(w['guide'].get(view), dict):
            w['guide'][view].update(g)
        else:
            w['guide'][view] = g
    w['provenance']['notes'].append('Overview, introduction layout, therapeutic summary and clinical implications are hand-written page texts (%s.page.json) drawn from the report and the generated map.' % w['id'])


def state_gaps(state, proteins, pathways, references):
    """Resolve each gap to the claims that address it and their recorded publications."""
    by_protein = {p['id']: p for p in proteins}
    by_term = {p['termId']: p['id'] for p in pathways}
    answers = {}
    for claim in state.claims.values():
        gap_id = claim.qualifiers.get('resolves_gap')
        if gap_id:
            answers.setdefault(gap_id, []).append(claim)
    rows = []
    for gap in state.gaps.values():
        claims = answers.get(gap.id, [])
        pmids = []
        for claim in claims:
            for eid in claim.evidence_ids:
                record = state.evidence.get(eid)
                if record and record.pmid and record.pmid not in pmids:
                    pmids.append(record.pmid)
                    references.setdefault(record.pmid, {'title': record.title, 'journal': record.journal, 'year': record.year})
        scope = []
        gene = state.entity(gap.payload.get('protein'))
        if gene and gene.label in by_protein:
            scope.append({'kind': 'protein', 'id': gene.label})
            by_protein[gene.label]['gapIds'].append(gap.id)
        term = state.entity(gap.payload.get('term'))
        native = term.attributes.get('native', term.curie) if term else None
        if native in by_term:
            scope.append({'kind': 'pathway', 'id': by_term[native]})
        status = 'Resolved' if gap.resolved else 'Partial' if pmids else 'Not addressed'
        rows.append({'id': gap.id, 'question': gap.description, 'status': status,
                     'answer': '\n\n'.join(c.text for c in claims), 'scope': scope, 'refs': pmids})
    return rows


def build_report(cfg, folder, tmp, imgdir, curation=None, page=None, state=None):
    """Workspace from the report files of one run folder. `curation` = {'doc', 'file', 'allowFailed'}: a mechanism layer made
    by WorkspaceAgent / workspace/curate_v1.py from this folder's v1 or v3 report (applied only if its gate passed and its source SHA-256 matches)."""
    v1path = report_file(folder, '_v2.html' if state is not None else '_v1.html')
    v3path = report_file(folder, '_v3_auto.html')
    v1 = parse_v1(v1path)
    data = extract_vars(v3path, tmp)
    v3 = parse_v3_html(v3path)
    nodes, edges = els_of(data)
    pnode = {n['id']: n for n in nodes if n.get('type') == 'protein'}
    wnode = [n for n in nodes if n.get('type') == 'pathway']
    members = data.get('pathwayProteins') or {}
    glr = data.get('geneLitRefs') or {}
    cand = {c['gene']: c for c in v3['candidates']}
    lit_rows = data.get('litRankData') or []

    # Pathway membership. Some v3 reports (e.g. results_0411) list the proteins mentioned in a pathway section ("pathway_context")
    # under pathwayProteins as well; their "pathway member" edges match the enrichment intersections, so they define membership.
    # The v3 literature counts are unions of pathway reference lists over that inflated membership, so they are recomputed.
    edge_mem = {}
    for e in edges:
        if e.get('edge_type') == 'pathway':
            edge_mem.setdefault(e['target'], []).append(e['source'])
    membership_fix = None
    if edge_mem and any(set(members.get(k, [])) != set(v) for k, v in edge_mem.items()):
        added = {k: sorted(set(members.get(k, [])) - set(v)) for k, v in edge_mem.items()}
        members = {k: [g for g in members.get(k, []) if g in set(v)] + [g for g in v if g not in set(members.get(k, []))] for k, v in edge_mem.items()}
        pref = {k: set(re.findall(r'pubmed\.ncbi\.nlm\.nih\.gov/(\d+)', ' '.join(v if isinstance(v, list) else [str(v)])))
                for k, v in (data.get('pathwayRefs') or {}).items()}
        lit = {}
        for r in lit_rows:
            g = r['gene']
            lit[g] = set().union(*[pref.get(k, set()) for k, v in members.items() if g in v])
        hr_of = {r['gene']: num(r.get('hr_val')) for r in lit_rows}
        order = sorted(lit_rows, key=lambda r: (-len(lit[r['gene']]), -(hr_of[r['gene']] or 0)))
        changed = sum(1 for r in lit_rows if len(lit[r['gene']]) != intn(r.get('lit_count')))
        lit_rows = [dict(r, lit_count=len(lit[r['gene']]), rank=i) for i, r in enumerate(order, 1)]
        glr = {g: [x for x in lst if x['pmid'] in lit.get(g, set())] for g, lst in glr.items()}
        n_added = sum(len(v) for v in added.values())
        membership_fix = ('The v3 report lists %d pathway-section mentions as pathway members (e.g. %s); membership here follows its “pathway member” edges, '
                          'which match the enrichment table, and the literature counts of %d proteins were recomputed from the pathway reference lists.' % (
                              n_added, ', '.join(sorted({g for v in added.values() for g in v}))[:120].rsplit(',', 1)[0] + ', …', changed))

    # pathways carried into the report
    ctx = {}
    for e in edges:
        if e.get('edge_type') == 'pathway_context':
            ctx.setdefault(e['target'], []).append(e['source'])
    sec_by_term = {}
    for s_ in v1['sections']:
        tm = re.search(r'\(([A-Za-z]+:[^)]+)\)\s*$', s_['title'])
        if tm:
            sec_by_term[tm.group(1)] = s_
    pathways = []
    for rank, n in enumerate(sorted(wnode, key=lambda n: int(n['id'][1:])), 1):
        term = n['termId']
        sec = sec_by_term.get(term)
        detail = rich(n.get('context', '')) if n.get('context') else None
        refs = list(dict.fromkeys(pmids_in(n.get('citationHtml')) + (sec['cites'] if sec else []) + cites_in(detail)))
        img = None
        if term in v3['images']:
            src = os.path.join(folder, 'imgs', v3['images'][term])
            if os.path.exists(src):
                fn = copy_image(src, os.path.join(imgdir, cfg['id']), 'string-' + term_slug(term))
                img = {'src': 'img/%s/%s' % (cfg['id'], fn), 'caption': 'STRING network of the %d pathway member proteins (image from the report run).' % len(members.get(n['id'], []))}
        pathways.append({'id': n['id'], 'termId': term, 'name': n['name'], 'short': None, 'source': n.get('source') or '', 'p': num(n.get('pval')),
                         'score': num(n.get('score')), 'rank': rank, 'proteinIds': list(members.get(n['id'], [])),
                         'contextProteinIds': sorted(set(ctx.get(n['id'], [])) - set(members.get(n['id'], []))), 'termSize': None,
                         'summary': v3['summaries'].get(term) or None, 'detail': detail, 'refs': refs, 'image': img, 'axisId': None,
                         'mechanismIds': [], 'reportSection': sec['id'] if sec else None})
    wid = {w['termId']: w['id'] for w in pathways}

    # proteins: every significant protein (literature ranking covers the full set)
    proteins = []
    for r in lit_rows:
        g = r['gene']
        n = pnode.get(g, {})
        c = cand.get(g, {})
        hr = num(r.get('hr_val'))
        if hr is None:
            hr = num(n.get('hr')) or c.get('hr')
        p = num(n.get('pval')) if n.get('pval') else c.get('p')
        proteins.append({'id': g, 'name': n.get('desc') or c.get('name') or None, 'hr': hr, 'p': p,
                         'direction': None if hr is None else ('risk' if hr > 1 else 'protective' if hr < 1 else None),
                         'litCount': intn(r.get('lit_count')) or 0, 'litRank': intn(r.get('rank')),
                         'pathwayIds': [w['id'] for w in pathways if g in w['proteinIds']], 'mechanismIds': [],
                         'summary': None, 'refs': [x['pmid'] for x in glr.get(g, [])], 'keyRefs': [],
                         'evidenceProfile': None, 'verdict': None, 'tier': c.get('tier') or None, 'theme': None, 'gapIds': []})
    pid = {p['id'] for p in proteins}

    # references: v1 list + any extra PubMed record carried by the v3 per-protein lists
    extra = {}
    for g, lst in glr.items():
        for x in lst:
            if x['pmid'] not in v1['refs'] and x['pmid'] not in extra:
                t = x.get('title') or ''
                extra[x['pmid']] = {'id': x['pmid'], 'n': intn(x.get('num')), 'authors': '', 'title': t, 'journal': x.get('journal', ''), 'year': x.get('year', '')}
    refs = reference_list(v1['refs'], extra)

    # enrichment tables
    shown = {w['termId'] for w in pathways}
    if state is None:
        enrichment = read_enrichment(os.path.join(folder, 'cache', 'ranked_significant_pubmed_df.csv'), shown)
        supporting = read_enrichment(os.path.join(folder, 'cache', 'supporting_evidence.csv'), set())
    else:
        from agents.utils.source_taxonomy import RANKED_GROUPS
        enrichment, supporting = [], []
        for term in state.terms():
            attrs = term.attributes
            native = attrs.get('native', term.curie)
            genes = [g.label for g in state.genes_for_term(term.curie)]
            rows = enrichment if attrs.get('evidence_group') in RANKED_GROUPS else supporting
            rows.append({'termId': native, 'name': term.label, 'source': attrs.get('evidence_label') or '',
                         'group': attrs.get('evidence_label'), 'p': num(attrs.get('p_value')),
                         'score': num(attrs.get('score')), 'termSize': intn(attrs.get('term_size')),
                         'overlap': intn(attrs.get('intersection_size')) or len(genes),
                         'proteinIds': genes, 'displayed': native in shown})
    for w in pathways:
        t = next((e for e in enrichment if e['termId'] == w['termId']), None)
        if t:
            w['termSize'] = t['termSize']

    # drugs + candidates
    dnode = {n['id']: n for n in nodes if n.get('type') == 'drug'}
    targets = {}
    for e in edges:
        if e.get('edge_type') in ('pharmaco', 'drug_cat') and e['target'] in dnode:
            targets.setdefault(e['target'], []).append(e['source'])
    drugs = []
    for did, n in dnode.items():
        kind = 'category' if n.get('subtype') == 'category' else 'drug'
        drugs.append({'id': did, 'name': n['name'], 'kind': kind,
                      'approved': None if n.get('approved') is None else str(n.get('approved')).lower() == 'true',
                      'phase': intn(n.get('max_phase')), 'source': (n.get('record_source') or 'Source not recorded') if kind == 'drug' else 'Keyword-derived drug category',
                      'targetIds': sorted(set(targets.get(did, []))), 'note': None})
    drugs.sort(key=lambda d: (d['kind'] != 'drug', d['name'].lower()))
    candidates = []
    for c in v3['candidates']:
        dids = [d['id'] for d in drugs if d['kind'] == 'drug' and c['gene'] in d['targetIds'] and d['name'].lower() in c['drugEvidence'].lower()]
        candidates.append({'proteinId': c['gene'], 'theme': None, 'tier': c['tier'], 'evidence': c['evidence'], 'drugEvidence': c['drugEvidence'], 'drugIds': dids})

    # implications: pathway-level therapeutic context + caution (report text, not curated)
    implications = []
    for n_, a in enumerate(v3['axes'], 1):
        implications.append({'id': 'X%d' % n_, 'group': 'context', 'kind': 'context', 'tag': 'Pathway-level context', 'title': a['title'], 'body': a['text'],
                             'proteinIds': [p for p in a['proteins'] if p in pid], 'mechanismIds': [], 'mechanismLinks': [],
                             'pathwayIds': [w['id'] for w in pathways if w['name'] in a['pathways']], 'drugIds': [], 'evidenceIds': [], 'refs': [],
                             'source': 'Drug/pathway-level therapeutic context (v3 report)', 'note': None})
    if v3['caution']:
        implications.append({'id': 'X0', 'group': 'caution', 'kind': 'caution', 'tag': 'Clinical-practice caution', 'title': 'Hypothesis generation only', 'body': v3['caution'],
                             'proteinIds': [], 'mechanismIds': [], 'mechanismLinks': [], 'pathwayIds': [], 'drugIds': [], 'evidenceIds': [], 'refs': v3['cautionRefs'],
                             'source': 'Clinical-practice caution (v3 report)', 'note': None})

    interactions = []
    seen = set()
    for e in edges:
        if e.get('edge_type') == 'ppi':
            k = tuple(sorted((e['source'], e['target'])))
            if k not in seen:
                seen.add(k)
                interactions.append({'a': k[0], 'b': k[1], 'score': num(e.get('score')), 'evidence': 'STRING'})

    info = dict(v1['info'])
    if state is not None:
        info.update(cases=intn(state.attributes.get('n_case')), controls=intn(state.attributes.get('n_control')))
        threshold = state.attributes.get('significance_level')
        info['threshold'] = str(threshold) if threshold is not None else 'Not recorded'
    w = {'id': cfg['id'], 'cohort': {'source': UKB, 'cases': info.get('cases'), 'controls': info.get('controls'), 'threshold': info.get('threshold') or 'P < 1 × 10⁻⁹'},
         'description': info.get('description', ''), 'proteins': proteins, 'pathways': pathways, 'enrichment': enrichment, 'supportingTerms': supporting,
         'axes': [], 'mechanisms': [], 'contextNodes': [], 'evidence': [], 'implications': implications, 'candidates': candidates, 'drugs': drugs,
         'gaps': [], 'interactions': interactions, 'report': report_sections(v1)}
    extra_cites = [('implication', 'X0', v3['cautionRefs'])] if v3['caution'] else []
    if state is not None:
        w['gaps'] = state_gaps(state, proteins, pathways, refs)
        extra_cites.extend(('gap', g['id'], g['refs']) for g in w['gaps'])
    w['references'] = finish_references(refs, proteins, pathways, v1['sections'], extra_cites)
    w['_curation'] = None
    w['_diseaseName'] = disease_noun(cfg)
    if curation:
        msg, w['_curation'] = apply_curation(w, curation['doc'], v1path, curation['allowFailed'], curation['file'], v3_path=v3path)
        print('%-24s curation %s: %s' % (cfg['id'], curation['file'], msg))
    hdr = data.get('header') or {}
    w['_enriched'] = info.get('enriched') or hdr.get('enriched') or len(enrichment)
    w['_proteinCount'] = len(proteins)
    checks = {'proteins (v1 intro vs literature ranking)': (info.get('proteins'), len(proteins)),
              'enriched terms (v1 intro vs enrichment table)': (info.get('enriched'), len(enrichment) if enrichment else info.get('enriched')),
              'significant proteins (v3 header)': (hdr.get('significant'), len(proteins))}
    w['_checks'] = checks
    w['overview'] = generated_overview(cfg, w)
    w['overview']['brief'] = generated_brief(cfg, w)
    w['introduction'] = generated_intro(v1)
    w['therapeutics'] = generated_therapeutics(cfg, w, v3)
    w['guide'] = generated_guide(w)
    w['methods'] = methods_info(False)
    w['methods'].update(generated_methods(cfg, w, info, narrative='R2' if state is not None else 'R1'))
    if w['_curation']:
        w['methods']['caveats'].append('The mechanism map was generated by an LLM from the report sentences and checked by a deterministic gate, not reviewed by a curator: '
                                       'open a link to read the report sentences and conditions behind it.')
    gen = w['_curation']
    w['provenance'] = {'sources': [{'label': 'Narrative report (v1)', 'file': os.path.basename(v1path)}, {'label': 'Interactive report (v3)', 'file': os.path.basename(v3path)},
                                   {'label': 'Enrichment table', 'file': 'cache/ranked_significant_pubmed_df.csv'}, {'label': 'Supporting evidence terms', 'file': 'cache/supporting_evidence.csv'}] +
                                  ([{'label': 'Generated mechanism layer (LLM, gate-checked)', 'file': gen['provenance']['file']}] if gen else []) +
                                  [{'label': 'Supplementary literature (%s)' % x['label'], 'file': x['file']} for x in ((gen or {}).get('provenance') or {}).get('supplements') or []],
                       'notes': ([gen['note']] if gen else ['Workspace generated from the report data; mechanisms, typed evidence links and research gaps have not been curated for this disease yet.']) +
                                ([v3['candidateNote']] if v3['candidateNote'] else []) + ([membership_fix] if membership_fix else [])}
    if membership_fix:
        w['methods']['caveats'].append(membership_fix)
    if state is not None:
        w['provenance']['sources'] = [
            {'label': 'Finalized evidence state', 'file': 'cache/state.json'},
            {'label': 'Final narrative report (R2)', 'file': os.path.basename(v1path)},
            {'label': 'Interactive topology (D)', 'file': os.path.basename(v3path)}]
        w['provenance']['notes'] = ['The portable reader exposes claims, linked studies and unresolved gaps from the finalized state.']
    if gen:
        w['provenance']['curation'] = gen['provenance']
    if page:
        apply_page(w, page, v1)
    return w


def generated_overview(cfg, w):
    nm = cfg['name'] if cfg['name'].isupper() else cfg['name'][0].lower() + cfg['name'][1:] if not cfg['name'].startswith(('Alzheimer', 'Parkinson')) else cfg['name']
    pw = sorted(w['pathways'], key=lambda x: x['p'] if x['p'] is not None else 1)
    top = ', '.join('[[pathway:%s|%s]]' % (x['id'], x['name']) for x in pw[:2]) + (' and [[pathway:%s|%s]]' % (pw[2]['id'], pw[2]['name']) if len(pw) > 2 else '')
    c = w['cohort']
    take = '%d plasma proteins are associated with %s (%s cases, %s controls); among the %d pathways carried into the report, the strongest enrichment signals are %s.' % (
        len(w['proteins']), nm, '{:,}'.format(c['cases']) if c['cases'] else '—', '{:,}'.format(c['controls']) if c['controls'] else '—', len(pw), top)
    kf = []
    lit = [p for p in sorted(w['proteins'], key=lambda p: p['litRank'] or 1e9) if p['litCount'] > 0][:3]
    if lit:
        kf.append({'id': 'K1', 'title': 'Most literature-supported proteins', 'tone': 'neutral', 'focus': {'kind': 'protein', 'id': lit[0]['id']},
                   'text': ', '.join('[[protein:%s|%s]] (%d refs, HR %s)' % (p['id'], p['id'], p['litCount'], fmt_hr(p['hr'])) for p in lit) +
                           ' are mentioned in the most PubMed references across the displayed pathway sections.'})
    if pw:
        x = pw[0]
        kf.append({'id': 'K2', 'title': 'Strongest pathway signal', 'tone': 'neutral', 'focus': {'kind': 'pathway', 'id': x['id']},
                   'text': '[[pathway:%s|%s]] (%s) has the lowest enrichment p among displayed pathways (p = %s, %d member proteins).' % (x['id'], x['name'], x['termId'], fmt_p(x['p']), len(x['proteinIds']))})
    hrs = [p for p in w['proteins'] if p['hr'] is not None]
    if hrs:
        hi = max(hrs, key=lambda p: p['hr'])
        lo = min(hrs, key=lambda p: p['hr'])
        kf.append({'id': 'K3', 'title': 'Largest effect sizes', 'tone': 'neutral', 'focus': {'kind': 'protein', 'id': hi['id']},
                   'text': '[[protein:%s|%s]] has the highest hazard ratio (HR %s); [[protein:%s|%s]] the lowest (HR %s). Effect size and literature support rank proteins differently.' % (
                       hi['id'], hi['id'], fmt_hr(hi['hr']), lo['id'], lo['id'], fmt_hr(lo['hr']))})
    hi_c = [c_ for c_ in w['candidates'] if c_['tier'].lower().startswith('higher')]
    if w['candidates']:
        names = ', '.join('[[protein:%s|%s]]' % (c_['proteinId'], c_['proteinId']) for c_ in (hi_c or w['candidates'])[:3])
        kf.append({'id': 'K4', 'title': 'Drug-linked candidates', 'tone': 'hypothesis', 'focus': {'kind': 'protein', 'id': (hi_c or w['candidates'])[0]['proteinId']},
                   'text': '%d candidate targets were scored; %d reach “Higher translational evidence” (e.g., %s). Drug–target links are hypothesis-generating, not treatment evidence.' % (
                       len(w['candidates']), len(hi_c), names)})
    gen = w.get('_curation')
    if gen:
        axes = ', '.join('[[axis:%s|%s]]' % (a['id'], a['title']) for a in w['axes'])
        c = gen['counts']
        kf.insert(0, {'id': 'K0', 'title': 'Generated mechanism map', 'tone': 'mixed', 'focus': {'kind': 'axis', 'id': w['axes'][0]['id']} if w['axes'] else None,
                      'text': 'The report sentences were grouped into %d %s: %s. %d of %d evidence %s carry a conflict, caveat or gap mark; disagreeing findings stay separate. Generated, not reviewed by a curator.' % (
                          len(w['axes']), 'axis' if len(w['axes']) == 1 else 'axes', axes, c['marked'], c['links'], 'link' if c['links'] == 1 else 'links')})
    return {'takeaway': take, 'generated': True, 'keyFindings': kf,
            'caveats': [('The mechanism map was generated from the report sentences by an LLM and checked by a deterministic evidence gate; it has not been reviewed by a curator.'
                         if gen else 'Generated from report data: no mechanism synthesis, evidence typing or research-gap review has been curated for this disease yet.'),
                        'Plasma associations do not establish causality or the direction of effect.',
                        'Literature counts are section-linked, not protein-specific.']}



def disease_noun(cfg):
    n = cfg['name']
    return n if n.startswith(('Alzheimer', 'Parkinson')) else n[0].lower() + n[1:]


def generated_brief(cfg, w):
    c = w['cohort']
    n_ppi = len(w['interactions'])
    drugs = [d for d in w['drugs'] if d['kind'] == 'drug']
    gen = w.get('_curation')
    tail = ('The mechanism map (%d mechanisms in %d axes, %d typed evidence links, %d research questions) was generated from the report sentences by an LLM '
            'and checked by a deterministic evidence gate: findings that disagree or hold only under different conditions stay separate and marked. It has not '
            'been reviewed by a curator.' % (len(w['mechanisms']), len(w['axes']), len(w['evidence']), len(w['gaps']))) if gen else (
            'Mechanisms, typed evidence links and research gaps have not been curated for this disease yet, so this workspace shows the report-level evidence '
            'chain: proteins → enriched pathways → therapeutic context.')
    return ('In the UK Biobank Pharma Proteomics Project, %d plasma proteins were associated with %s (%s cases, %s controls). %s tested them for '
            'functional enrichment (%d significant terms), carried the top %d pathways into a PubMed-grounded report with %d cited papers, and added %d '
            'retained STRING interactions and %d drug–target records. ') % (
        len(w['proteins']), disease_noun(cfg), '{:,}'.format(c['cases']) if c['cases'] else '—', '{:,}'.format(c['controls']) if c['controls'] else '—',
        cfg.get('system', 'BioInsight'), w['_enriched'], len(w['pathways']), n_report_refs(w), n_ppi, len(drugs)) + tail


# Level-2 report sections that are not narrative introduction: they are read in the full report (TOC) instead.
INTRO_SKIP = ('references', 'enriched pathways analysis', 'significant proteins outside the analysed pathways', 'follow-up on unresolved questions')


SUPN = str.maketrans('0123456789-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻')
SUPR = {v: k for k, v in zip('0123456789-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻')}


def tidy_numbers(text):
    """Round over-precise p-values in report prose for display: '1.33535077008264 × 10⁻²⁸' → '1.3 × 10⁻²⁸', '1.036e-06' → '1.0 × 10⁻⁶';
    exponents written inline are raised: 'p < 4.77 × 10−22' → 'p < 4.77 × 10⁻²²'."""
    def sci(m, e):
        return '%.1f × 10%s' % (float(m), str(int(e)).translate(SUPN))
    text = re.sub(r'(\d+\.\d{3,})\s*×\s*10\s*([⁻−\-]?)([⁰¹²³⁴⁵⁶⁷⁸⁹\d]+)',
                  lambda m: sci(m.group(1), ('-' if m.group(2) else '') + ''.join(SUPR.get(c, c) for c in m.group(3))), text)
    text = re.sub(r'×\s*10\s*[−\-](\d+)\b', lambda m: '× 10' + ('-' + m.group(1)).translate(SUPN), text)
    return re.sub(r'(?<![\w.])(\d\.\d+)e([-+]?\d+)\b', lambda m: sci(m.group(1), m.group(2)), text)


def generated_intro(v1):
    out = []
    for s_ in v1['sections']:
        if s_['level'] != 2 or s_['title'].lower() in INTRO_SKIP:
            continue
        paras = [tidy_numbers(b['text']) for b in s_['blocks'] if b['type'] == 'p']
        if not paras:
            continue
        title = 'Disease and study population' if s_['title'].lower() == 'introduction' else s_['title']
        out.append({'id': s_['id'], 'title': title, 'paragraphs': paras, 'caption': None, 'note': None})
    if out:
        out[0]['note'] = 'cohort'
    return out


def generated_therapeutics(cfg, w, v3):
    cands = w['candidates']
    linked = [c for c in cands if c['drugIds']]
    if linked:
        headline = 'Drug links provide leads for further research'
        symbols = ', '.join('[[protein:%s|%s]]' % (c['proteinId'], c['proteinId']) for c in linked)
        summary = ('Researchers have recorded drug interactions involving %s. Whether those drugs help people with %s '
                   'is a separate question.' % (symbols, disease_noun(cfg)))
    elif cands:
        headline = 'Candidate proteins for further research'
        summary = 'The analysis identified proteins to study further. None of the candidates had a recorded drug link in the displayed evidence.'
    else:
        headline = 'Therapeutic research context'
        summary = 'This analysis did not rank candidate proteins for drug follow-up.'
    ctx = [t for t in w['implications'] if t['kind'] == 'context']
    return {'headline': headline, 'summary': summary, 'caution': v3['caution'], 'cautionRefs': v3['cautionRefs'],
            'candidatesSummary': '%d candidate proteins, %d with recorded drug links.' % (len(cands), len(linked)),
            'candidatesNote': 'Drug links carry the source recorded for each drug.',
            'clinicalSummary': 'Not curated for this disease yet.',
            'contextSummary': '%d topics across the %d displayed pathways.' % (len(ctx), len(w['pathways'])),
            'contextNote': 'A pathway can appear under several topics. These groups suggest questions for further study.'}


def generated_guide(w):
    prots = sorted([p for p in w['proteins'] if p['pathwayIds']], key=lambda p: p['litRank'] or 1e9)
    pws = sorted(w['pathways'], key=lambda x: x['p'] if x['p'] is not None else 1)
    hrs = [p for p in w['proteins'] if p['hr'] is not None]
    hi = max(hrs, key=lambda p: p['hr']) if hrs else None
    lo = min(hrs, key=lambda p: p['hr']) if hrs else None
    cand = next((c for c in w['candidates'] if c['drugIds']), None)
    def t(label, why, kind, id_):
        return {'label': label, 'why': why, 'focus': {'kind': kind, 'id': id_}}
    map_t = []
    if prots:
        map_t.append(t(prots[0]['id'], 'Most literature-supported protein (%d papers)' % prots[0]['litCount'], 'protein', prots[0]['id']))
    if pws:
        map_t.append(t(pws[0]['name'], 'Lowest enrichment p among displayed pathways', 'pathway', pws[0]['id']))
    if cand:
        map_t.append(t(cand['proteinId'], 'Candidate target with drug–target links', 'protein', cand['proteinId']))
    prot_t = [x for x in [t(hi['id'], 'Highest hazard ratio (HR %.2f)' % hi['hr'], 'protein', hi['id']) if hi else None,
                          t(lo['id'], 'Lowest hazard ratio (HR %.2f)' % lo['hr'], 'protein', lo['id']) if lo else None,
                          t(prots[0]['id'], 'Most literature-supported', 'protein', prots[0]['id']) if prots else None] if x]
    deg = {}
    for x in w['interactions']:
        deg[x['a']] = deg.get(x['a'], 0) + 1
        deg[x['b']] = deg.get(x['b'], 0) + 1
    hubs = sorted(deg.items(), key=lambda kv: -kv[1])[:3]
    str_t = [t(g, '%d retained STRING partners' % n, 'protein', g) for g, n in hubs]
    ev_t = [t(x['name'], '%d papers cited for this pathway' % len(x['refs']), 'pathway', x['id']) for x in sorted(w['pathways'], key=lambda x: -len(x['refs']))[:3]]
    gen = w.get('_curation')
    if gen:
        return {'map': {'text': MAP_TEXT, 'tries': gen['tries'] or map_t},
                'proteins': {'text': 'Proteins are ranked by literature attention; compare that with the plasma effect. Select one for its pathways, mechanisms, literature, drug links and STRING relations.', 'tries': prot_t},
                'evidence': {'text': EVIDENCE_TEXT, 'tries': gen['tries'][1:] or gen['tries'] or ev_t},
                'string': {'text': 'STRING associations are reference data, not mechanism relations. Select a protein to see its retained STRING partners, or switch between the pathway networks.', 'tries': str_t},
                'proteinsNote': '',
                'evidenceNote': 'Generated from the report sentences by an LLM and checked by the evidence gate; not reviewed by a curator.'}
    return {'map': {'text': 'Select a protein, a pathway or a therapeutic context. Everything on its chain stays highlighted and the rest fades; hover anything to preview it.', 'tries': map_t},
            'proteins': {'text': 'Proteins are ranked by literature attention; compare that with the plasma effect. Select one for its pathways, literature, drug links and STRING relations.', 'tries': prot_t},
            'evidence': {'text': 'Every paper cited by the report, linked to the proteins and pathways it supports. Typed evidence links have not been curated for this disease yet.', 'tries': ev_t},
            'string': {'text': 'STRING associations are reference data, not mechanism relations. Select a protein to see its retained STRING partners, or switch between the pathway networks.', 'tries': str_t},
            'proteinsNote': '',
            'evidenceNote': 'Papers cited by the report, linked to the proteins and pathways they support.'}


def generated_methods(cfg, w, info, narrative='R1'):
    c = w['cohort']
    up = sum(1 for p in w['proteins'] if p['hr'] is not None and p['hr'] > 1)
    down = sum(1 for p in w['proteins'] if p['hr'] is not None and p['hr'] < 1)
    drugs = [d for d in w['drugs'] if d['kind'] == 'drug']
    tot = (c['cases'] or 0) + (c['controls'] or 0)
    return {'summary': 'UKB-PPP · Association screening · Pathway enrichment · STRING · PubMed · Drug targets',
            'pipeline': [{'step': 'UKB-PPP plasma proteome', 'detail': '%s cases and %s controls (%s participants).' % ('{:,}'.format(c['cases']) if c['cases'] else '—', '{:,}'.format(c['controls']) if c['controls'] else '—', '{:,}'.format(tot) if tot else '—')},
                         {'step': 'Association screening', 'detail': 'Bonferroni-corrected P < 1×10⁻⁹ → %d proteins (%d with HR > 1, %d with HR < 1). Point estimates only; 95%% CIs not reported.' % (len(w['proteins']), up, down)},
                         {'step': 'Pathway enrichment', 'detail': 'GO, Reactome, KEGG, WikiPathways, Human Protein Atlas and HPO → %d significant terms; the top %d pathways carried into the report, other term types kept as supporting evidence.' % (w['_enriched'], len(w['pathways']))},
                         {'step': 'STRING network', 'detail': '%d retained high-confidence protein–protein edges among the displayed proteins.' % len(w['interactions'])},
                         {'step': 'PubMed literature', 'detail': '%d cited references across the pathway sections; literature rank = distinct references mentioning a protein across those sections.' % n_report_refs(w)},
                         {'step': 'drug–target links', 'detail': '%d drug–target records for %d proteins.' % (len(drugs), len({t for d in drugs for t in d['targetIds']}))}] +
                        ([{'step': 'Generated mechanism layer', 'detail': 'An LLM annotated each cited report sentence (design, human or model, compartment, stage, intervention, direction) and grouped them into %d mechanisms with %d evidence links; '
                                                                       'a deterministic gate rejected merged conflicts, ungrounded numbers or genes and dropped hedging. Evidence types and study counts are computed from the cited sentences. Not reviewed by a curator.' % (len(w['mechanisms']), len(w['evidence']))
                                                                       + supplement_note(w)}]
                         if w.get('_curation') else []),
            'sources': 'Sources: %s %s reports %s and D (UKB-PPP), %d cited PubMed papers, STRING and drug–target records.' % (cfg.get('system', 'BioInsight'), cfg['endpoint'], narrative, n_report_refs(w)) + supplement_note(w)}

# ----------------------------------------------------------------------------------------------- curated AD workspace
TAGKIND = {'Model-causal': 'model', 'Human-assoc': 'human', 'Hypothesis': 'hypothesis', 'Untested': 'untested', 'Conflict': 'conflict', 'Gap': 'gap', 'Caveat': 'caveat'}
ETYPE = {'exp': 'experimental', 'hum': 'human', 'mix': 'mixed', 'hyp': 'hypothesis'}
TKIND = {'caution': 'caution', 'model': 'model', 'explore': 'explore', 'prog': 'prognostic', 'gap': 'gap'}
DESIGN_GROUP = {'tissue': 'Human tissue & omics', 'cohort': 'Human cohort & biomarker', 'model': 'Experimental model', 'review': 'Review',
                'other': 'Protein biology (not AD)', 'unk': 'Design not classified'}


def eref(x):
    if x[0] == 'D':
        return {'kind': 'driver', 'id': x}
    if x[0] == 'O':
        return {'kind': 'outcome', 'id': x}
    if x[0] == 'T':
        return {'kind': 'implication', 'id': x}
    if re.fullmatch(r'P\d+', x):
        return {'kind': 'pathway', 'id': x}
    return {'kind': 'mechanism', 'id': x}


def build_ad(cfg, cur, page, v1path, v3path, folder, tmp, imgdir, string_dir):
    v1 = parse_v1(v1path)
    data = extract_vars(v3path, tmp)
    v3 = parse_v3_html(v3path)
    nodes, edges = els_of(data)
    wnode = {n['id']: n for n in nodes if n.get('type') == 'pathway'}
    PROTS, LIT = cur['PROTS'], cur['LIT']
    litrank = {g: i + 1 for i, (g, _, _) in enumerate(LIT)}
    litcount = {g: c for g, c, _ in LIT}
    cand = {c[0]: c for c in cur['CAND']}
    v3cand = {c['gene']: c for c in v3['candidates']}
    mech_of = {}
    for m in cur['MECHS']:
        for r in m['ro']:
            mech_of.setdefault(r[0], []).append(m['id'])
    prof_labels = ['Blood & CSF', 'Brain tissue', 'Models & protein biology', 'Specificity']
    proteins = []
    for pr in sorted(PROTS, key=lambda p: litrank[p[0]]):
        g = pr[0]
        comp = cur['COMP'].get(g)
        c = cand.get(g)
        proteins.append({'id': g, 'name': pr[1], 'hr': pr[2], 'p': num(pr[4]), 'direction': 'risk' if pr[2] > 1 else 'protective',
                         'litCount': litcount[g], 'litRank': litrank[g], 'pathwayIds': pr[6], 'mechanismIds': mech_of.get(g, []),
                         'summary': cur['PFUNC'].get(g), 'refs': cur['GENELIT'].get(g, []), 'keyRefs': pr[9],
                         'evidenceProfile': [{'label': l, 'value': v} for l, v in zip(prof_labels, comp[0])] if comp else None,
                         'verdict': {'mark': comp[1][0], 'text': comp[1][1]} if comp else None,
                         'tier': c[2] if c else None, 'theme': (c[1] or None) if c else None, 'gapIds': pr[10]})
    axis_of_pw = {pw: a for a, X in cur['AX'].items() for pw in X['pws']}
    mech_pw = cur['MECH_PW']
    pathways = []
    strn = {x[0]: x for x in cur['STRNETS']}
    for rank, (pid_, (src, name, pdisp)) in enumerate(sorted(cur['PATHWAYS'].items(), key=lambda kv: float(cur['PSCORE'][kv[0]])), 1):
        n = wnode.get(pid_, {})
        img = None
        if pid_ in strn:
            # STRING images of the approved canvas (results_0411/alzheimer/imgs), kept in the repository; the run's own render only as a fallback
            srcimg = os.path.join(string_dir, strn[pid_][1])
            if not os.path.exists(srcimg):
                own = v3['images'].get(cur['PIDFULL'][pid_]) or strn[pid_][1]
                srcimg = os.path.join(folder, 'imgs', own)
            if os.path.exists(srcimg):
                fn = copy_image(srcimg, os.path.join(imgdir, cfg['id']), 'string-' + term_slug(cur['PIDFULL'][pid_]))
                img = {'src': 'img/%s/%s' % (cfg['id'], fn), 'caption': strn[pid_][3]}
        sec = next((s_ for s_ in v1['sections'] if cur['PIDFULL'][pid_] in s_['title']), None)
        pathways.append({'id': pid_, 'termId': cur['PIDFULL'][pid_], 'name': name, 'short': cur['PSHORT'][pid_], 'source': n.get('source') or src,
                         'p': num(n.get('pval')) or num(pdisp), 'score': float(cur['PSCORE'][pid_]), 'rank': rank, 'proteinIds': cur['PMEM'][pid_],
                         'contextProteinIds': [], 'termSize': None, 'summary': None, 'detail': rich(n.get('context')) if n.get('context') else None,
                         'refs': cur['PATHLIT'].get(pid_, []), 'image': img, 'axisId': axis_of_pw.get(pid_),
                         'mechanismIds': [m for m, pws in mech_pw.items() if pid_ in pws], 'reportSection': sec['id'] if sec else None})
    # pathway summary: the first sentence of the report section
    for w_ in pathways:
        sec = next((s_ for s_ in v1['sections'] if s_['id'] == w_['reportSection']), None)
        para = next((b['text'] for b in sec['blocks'] if b['type'] == 'p'), None) if sec else None
        w_['summary'] = first_sentence(re.sub(r'\s*\[@\d+\]', '', para)) if para else None
    # enrichment terms itemized in the v1 tables (Table 1 = displayed pathways, Table 2 = supporting evidence)
    enrichment, supporting = [], []
    for t in v1['tables']:
        cols = t['columns']
        for row in t['rows']:
            r = dict(zip(cols, row))
            term = r.get('Term ID')
            if not term:
                continue
            rec = {'termId': term, 'name': r.get('Name', ''), 'source': r.get('Evidence Type', ''), 'group': None if t['caption'].startswith('Table 1') else re.sub(r'^.*· ', '', t['caption']),
                   'p': num(r.get('p-value')), 'score': num(r.get('Ranking Score (lower=better)')), 'termSize': None,
                   'overlap': intn(r.get('Associated Proteins Counts')) or 0,
                   'proteinIds': next((w_['proteinIds'] for w_ in pathways if w_['termId'] == term), []),
                   'displayed': any(w_['termId'] == term for w_ in pathways)}
            (enrichment if rec['displayed'] else supporting).append(rec)
    enrichment = enrichment + supporting
    enrichment.sort(key=lambda t: t['p'] if t['p'] is not None else 1)
    itemized = len(enrichment)
    # The run's own enrichment cache lists every significant term; use it when it is the same run (same term count as the report).
    cached = read_enrichment(os.path.join(folder, 'cache', 'ranked_significant_pubmed_df.csv'), {w_['termId'] for w_ in pathways})
    if cached and len(cached) == v1['info'].get('enriched'):
        for t_ in cached:
            t_['name'] = t_['name'].strip()
        enrichment = cached

    AX = cur['AX']
    tri = cur['TRITEXT']
    axes = [{'id': a, 'title': X['title'], 'key': X['key'], 'limitation': X['lim'], 'pathwayIds': X['pws'], 'mechanismIds': X['mechs'],
             'tags': [{'kind': TAGKIND[t[0]], 'label': t[1]} for t in X['tags']],
             'balance': {'human': {'label': tri[a][0], 'detail': tri[a][1]}, 'model': {'label': tri[a][2], 'detail': tri[a][3]}}} for a, X in AX.items()]
    E = cur['EDGES']
    nodes_ctx = []
    for nd in cur['NODES']:
        nodes_ctx.append({'id': nd[0], 'role': nd[1], 'title': nd[2], 'subtitle': nd[3], 'note': nd[8] or None})
    mechanisms = []
    for m in cur['MECHS']:
        mx = cur['MX'][m['id']]
        mechanisms.append({'id': m['id'], 'axisId': m['ax'], 'title': m['title'], 'subtitle': m['sub'], 'summary': m['syn'],
                           'pathwayIds': mech_pw[m['id']], 'proteinIds': [r[0] for r in m['ro']],
                           'driverIds': [e[1] for e in E if e[2] == m['id'] and e[1].startswith('D')],
                           'outcomeIds': [e[2] for e in E if e[1] == m['id'] and e[2].startswith('O')],
                           'evidenceIds': [e[0] for e in E if m['id'] in (e[1], e[2])], 'gapIds': m['qs'], 'refs': m['pmids'],
                           'tags': [{'kind': TAGKIND[t[0]], 'label': t[1]} for t in m['tags']],
                           'flag': {'kind': TAGKIND[m['badge'][0]], 'label': m['badge'][1]} if m['badge'] else None,
                           'rescue': {'count': mx['rescue'][0], 'label': mx['rescue'][1]} if mx.get('rescue') and mx['rescue'][0] else None,
                           'relatedTerms': [{'source': t[0], 'name': t[1], 'p': t[2]} for t in mx['enr'] if not isinstance(t, str)],
                           'marks': [{'kind': TAGKIND[b[0]], 'label': b[1]} for b in mx.get('bad', [])]})
    MARK = cur['MARKTEXT']
    evidence = []
    for e in E:
        mk = MARK.get(e[0])
        resc = e[5] == 'rescue' or bool(mk and mk[0] == 'rescue')
        evidence.append({'id': e[0], 'from': eref(e[1]), 'to': eref(e[2]), 'type': ETYPE[e[3]], 'studies': e[4], 'rescue': resc,
                         'rescueNote': mk[1] if mk and mk[0] == 'rescue' else None, 'label': e[7], 'claim': e[8], 'refs': e[9],
                         'mark': {'kind': mk[0], 'note': mk[1]} if mk and mk[0] != 'rescue' else None,
                         'gapIds': cur['EQ'].get(e[0], [])})
    drugs = [{'id': 'DG%d' % i, 'name': nm_, 'kind': 'drug', 'approved': ph == 4, 'phase': ph, 'source': 'DGIdb', 'targetIds': ['SNAP25'],
              'note': 'Cleaves SNAP25 (botulinum neurotoxin).'} for i, (nm_, ph) in enumerate(cur['DGIDB'], 1)]
    implications = []
    for t in cur['THERA']:
        implications.append({'id': t['id'], 'group': 'map', 'kind': TKIND[t['tk']], 'tag': t['tag'], 'title': t['title'], 'body': t['body'],
                             'proteinIds': t['prots'], 'mechanismIds': [l[0] for l in t['lines']], 'pathwayIds': [],
                             'mechanismLinks': [{'mechanismId': l[0], 'evidenceId': l[1]} for l in t['lines']],
                             'drugIds': [d['id'] for d in drugs] if t['id'] == 'T1' else [], 'evidenceIds': [l[1] for l in t['lines'] if l[1]],
                             'refs': t['pmids'], 'source': t['src'], 'note': t['none'] or None})
    for i, (title, body, pm) in enumerate(cur['IMPL'], 1):
        implications.append({'id': 'C%d' % i, 'group': 'clinical', 'kind': 'clinical', 'tag': 'Clinical implication', 'title': title, 'body': body,
                             'proteinIds': [p[0] for p in PROTS if re.search(r'\b%s\b' % p[0], title + ' ' + body)], 'mechanismIds': [], 'pathwayIds': [],
                             'mechanismLinks': [], 'drugIds': [], 'evidenceIds': [], 'refs': pm, 'source': 'Clinical implications (v1, v3)', 'note': None})
    for i, (name, pws, cands, imp) in enumerate(cur['TC'], 1):
        implications.append({'id': 'X%d' % i, 'group': 'context', 'kind': 'context', 'tag': 'Pathway-level context', 'title': name, 'body': imp,
                             'proteinIds': cands, 'mechanismIds': [], 'pathwayIds': pws, 'mechanismLinks': [], 'drugIds': [], 'evidenceIds': [],
                             'refs': [], 'source': 'Drug/pathway-level therapeutic context (v3 report)', 'note': None})
    candidates = []
    for g, theme, tier, deg in cur['CAND']:
        vc = v3cand.get(g, {})
        candidates.append({'proteinId': g, 'theme': theme or None, 'tier': tier,
                           'evidence': vc.get('evidence') or 'STRING degree %d; %d displayed pathway links.' % (deg, len(next(p for p in PROTS if p[0] == g)[6])),
                           'drugEvidence': vc.get('drugEvidence') or ('DGIdb: 8 botulinum toxin products cleave SNAP25 (none indicated for AD).' if g == 'SNAP25' else 'No DGIdb drug–gene link retained.'),
                           'drugIds': [d['id'] for d in drugs] if g == 'SNAP25' else []})
    gaps = []
    mech_qs = {q: m['id'] for m in cur['MECHS'] for q in m['qs']}
    for q in cur['QS']:
        scope = [{'kind': 'axis', 'id': q[1]}] if q[1] in AX else []
        if q[0] in mech_qs:
            scope.append({'kind': 'mechanism', 'id': mech_qs[q[0]]})
        scope += [{'kind': 'protein', 'id': p[0]} for p in PROTS if q[0] in p[10]]
        gaps.append({'id': q[0], 'question': q[3], 'status': q[2], 'answer': q[4], 'scope': scope, 'refs': q[5]})
    # references: v1 list + curated design classification and one-line findings
    refs = {}
    for pmid, r in cur['LITREF'].items():
        d = cur['DESIGN'].get(pmid)
        refs[pmid] = {'id': pmid, 'n': r['n'], 'authors': r['au'], 'title': r['t'], 'journal': r['j'], 'year': r['y'],
                      'design': d[1] if d else None, 'designGroup': DESIGN_GROUP.get(cur['PAPERS'].get(pmid, {}).get('g')) if pmid in cur['PAPERS'] else None,
                      'finding': cur['FIND'].get(pmid)}
    extra = []
    for pmid, cl in cur['CLAIMS'].items():
        for e in cl['e']:
            extra.append(('evidence', e, [pmid]))
        for m in cl['m']:
            extra.append(('mechanism', m, [pmid]))
        for q in cl['q']:
            extra.append(('gap', q, [pmid]))
    for t in cur['THERA']:
        extra.append(('implication', t['id'], t['pmids']))
    interactions, seen = [], set()
    for a, lst in cur['PARTNERS'].items():
        for b, sc, ev in lst:
            k = tuple(sorted((a, b)))
            if k not in seen:
                seen.add(k)
                interactions.append({'a': k[0], 'b': k[1], 'score': float(sc), 'evidence': ev})
    info = v1['info']
    w = {'id': cfg['id'], 'cohort': {'source': UKB, 'cases': info.get('cases'), 'controls': info.get('controls'), 'threshold': info.get('threshold') or 'P < 1 × 10⁻⁹'},
         'description': info.get('description', ''), 'proteins': proteins, 'pathways': pathways, 'enrichment': enrichment,
         'supportingTerms': supporting, 'axes': axes, 'mechanisms': mechanisms, 'contextNodes': nodes_ctx, 'evidence': evidence,
         'implications': implications, 'candidates': candidates, 'drugs': drugs, 'gaps': gaps, 'interactions': interactions, 'report': report_sections(v1)}
    w['references'] = finish_references(refs, proteins, pathways, v1['sections'], extra)
    hdr = data.get('header') or {}
    w['_enriched'] = hdr.get('enriched') or info.get('enriched')
    w['_proteinCount'] = len(proteins)
    w['_checks'] = {'proteins (v1 intro)': (info.get('proteins'), len(proteins)), 'enriched terms (v1 intro vs v3 header)': (info.get('enriched'), hdr.get('enriched')),
                    'references (v1 list)': (150, len(w['references'])), 'participants': (53020, info.get('cases', 0) + info.get('controls', 0))}
    FOCUS = {'A': {'kind': 'axis', 'id': 'A'}, 'B': {'kind': 'axis', 'id': 'B'}, 'C': {'kind': 'axis', 'id': 'C'}, '!': {'kind': 'protein', 'id': 'MENT'}}
    TONE = {'A': 'mixed', 'B': 'supported', 'C': 'hypothesis', '!': 'gap'}
    w['overview'] = {'takeaway': '10 plasma proteins point to [[axis:A|synaptic failure]] (causal in models, associative in humans) and [[axis:B|glial–axonal injury]] (best replicated in humans, not AD-specific).',
                     'generated': False,
                     'keyFindings': [{'id': 'K' + f[0] if f[0] != '!' else 'K4', 'title': f[1], 'text': f[2], 'focus': FOCUS[f[0]], 'tone': TONE[f[0]]} for f in cur['FINDINGS']],
                     'caveats': cur['CAVEATS']}
    w['methods'] = methods_info(True)
    w['methods'].update(page['methods'])
    w['overview']['brief'] = page['brief']
    w['introduction'] = page['introduction']
    w['therapeutics'] = dict(page['therapeutics'], cautionRefs=[])
    w['guide'] = page['guide']
    w['provenance'] = {'sources': [{'label': 'Narrative report (v1)', 'file': 'Alzheimer_disease_v1.html'}, {'label': 'Interactive report (v3)', 'file': 'Alzheimer_disease_v3_auto.html'},
                                   {'label': 'Curated mechanism & evidence layer', 'file': 'etl/curated/alzheimers-disease.curated.json'}],
                       'notes': ['Curated workspace: mechanisms, typed evidence links, therapeutic implications and 24 research questions were curated from the two AD reports; every claim keeps its PubMed IDs.',
                                 ('The enrichment table lists all %d significant terms from the run\'s enrichment cache; %d of them are itemized in the v1 report tables.' % (len(enrichment), itemized))
                                 if len(enrichment) > itemized else
                                 ('%d of the %s enriched terms are not itemized in the source reports, so the enrichment table lists the %d that are.' % ((v1['info'].get('enriched') or itemized) - itemized, v1['info'].get('enriched'), itemized))]}
    return w


# ----------------------------------------------------------------------------------------------- main
def summary_of(cfg, w, status, run=None):
    tag = (w['description'] if w else '') or ''
    return {'id': cfg['id'], 'name': cfg['name'], 'abbr': cfg['abbr'], 'endpoint': cfg['endpoint'], 'category': cfg['category'], 'icon': cfg['icon'],
            'status': status, 'tagline': tag, 'run': run, 'counts': counts_of(w) if w else None}


def run_of(folder):
    """The BioRELAY run a disease folder belongs to: GENERATION.json of the results directory when present (e.g. R3), else the directory name."""
    parent = os.path.dirname(os.path.realpath(folder))
    name = os.path.basename(parent)
    gen = os.path.join(parent, 'GENERATION.json')
    if os.path.exists(gen):
        g = json.load(open(gen))
        return {'id': g.get('generation') or name, 'date': g.get('designated'), 'directory': name}
    return {'id': name, 'date': None, 'directory': name}


def build_time():
    """generatedAt of a build. SOURCE_DATE_EPOCH (reproducible-builds.org) pins it: the clock is the only thing that
    differs between two builds of the same run folder, so with it set a rebuild is byte-identical and can be checked by
    digest (tools/rebuild_views.py does). Unset, the current time, as before."""
    epoch = os.environ.get('SOURCE_DATE_EPOCH', '').strip()
    moment = datetime.datetime.fromtimestamp(int(epoch), datetime.timezone.utc) if epoch else datetime.datetime.now(datetime.timezone.utc)
    return moment.strftime('%Y-%m-%dT%H:%M:%SZ')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split('\n\n', 1)[1])
    ap.add_argument('--results', required=True, help='a results directory written by run.py (one folder per disease)')
    ap.add_argument('--ad-curated', help="hand-curated AD layer (BioRELAY-workspace etl/curated/alzheimers-disease.curated.json); without it AD is built from its reports like every other disease")
    ap.add_argument('--ad-v1', help='AD narrative report (needed with --ad-curated)')
    ap.add_argument('--ad-v3', help='AD interactive report (needed with --ad-curated)')
    ap.add_argument('--ad-page', help='page texts of the hand-curated AD workspace (needed with --ad-curated)')
    ap.add_argument('--ad-string', help='STRING images for the AD pathways (file names as in the curated STRNETS; with --ad-curated)')
    ap.add_argument('--curations',
                    help='folder with <disease id>.curation.json (and optional <disease id>.page.json) files; a curation here wins over '
                         'the one WorkspaceAgent wrote in the run folder')
    ap.add_argument('--allow-failed-curation', action='store_true', help='also apply curations whose evidence gate did not pass')
    ap.add_argument('--only', default='', help='comma-separated disease ids to build; the other workspaces already in --out are kept')
    ap.add_argument('--from-state', action='store_true', help='build from each run’s cache/state.json and its R2 and D projections')
    ap.add_argument('--force-report', default='', help='comma-separated disease ids to build from their reports even if a hand-curated layer exists')
    ap.add_argument('--out', help='output folder (default: <results>/workspace)')
    ap.add_argument('--tmp', default='/tmp/biorelay-etl')
    a = ap.parse_args()
    a.out = a.out or os.path.join(a.results, 'workspace')
    only = {x for x in a.only.split(',') if x}
    if a.from_state and (a.ad_curated or a.curations):
        ap.error('--from-state and report curation must be run separately')
    force = {x for x in a.force_report.split(',') if x}
    unknown = (only | force) - {c['id'] for c in DISEASES}
    if unknown:
        ap.error('unknown disease id(s): %s' % ', '.join(sorted(unknown)))
    if a.ad_curated and any(c.get('curated') and c['id'] not in force and (not only or c['id'] in only) for c in DISEASES) and not (a.ad_v1 and a.ad_v3 and a.ad_page and a.ad_string):
        ap.error('--ad-curated needs --ad-v1, --ad-v3, --ad-page and --ad-string (or leave AD out with --only / build it from its reports with --force-report)')
    os.makedirs(a.tmp, exist_ok=True)
    ddir, imgdir = os.path.join(a.out, 'diseases'), os.path.join(a.out, 'img')
    prev = {}
    if only:
        ix = os.path.join(a.out, 'index.json')
        prev = {d['id']: d for d in json.load(open(ix))['diseases']} if os.path.exists(ix) else {}
    else:
        shutil.rmtree(ddir, ignore_errors=True)
    os.makedirs(ddir, exist_ok=True)
    os.makedirs(imgdir, exist_ok=True)
    now = build_time()
    # Frozen generations retain the product name used in their published artifacts.
    record = os.path.join(a.results, 'GENERATION.json')
    system = 'BioInsight'
    if os.path.isfile(record):
        with open(record, encoding='utf-8') as handle:
            system = json.load(handle).get('system', 'BioRELAY')
    index = []
    for cfg in DISEASES:
        cfg = dict(cfg, system=system)
        if only and cfg['id'] not in only:
            if cfg['id'] in prev:
                index.append(prev[cfg['id']])
            continue
        folder = run_folder(a.results, cfg)
        if not os.path.isdir(folder):
            print('%-24s no run folder (%s) in %s: not in this build' % (cfg['id'], os.path.basename(folder), a.results))
            continue
        state = None
        narrative_suffix = '_v2.html' if a.from_state else '_v1.html'
        if a.from_state:
            from agents.state import EvidenceState
            state = EvidenceState.load(os.path.join(folder, 'cache', 'state.json'))
            if not state.attributes.get('report_r2') or not report_file(folder, narrative_suffix) or not report_file(folder, '_v3_auto.html'):
                ap.error(f'{folder}: generate R2 and D from the finalized state first')
        hand_curated = bool(cfg.get('curated') and a.ad_curated and cfg['id'] not in force)
        if not hand_curated and not report_file(folder, '_v3_auto.html') and report_file(folder, narrative_suffix):
            print('%-24s %s has R but no D: run generate_v3.py --batch --html-dir %s first; not in this build' % (cfg['id'], os.path.basename(folder), a.results))
            continue
        if not report_file(folder, narrative_suffix):
            enr = read_enrichment(os.path.join(folder, 'cache', 'ranked_significant_pubmed_df.csv'), set())
            s_ = summary_of(cfg, None, 'pending', run_of(folder))
            s_['tagline'] = 'Enrichment finished (%d terms); the narrative report has not been generated yet.' % len(enr) if enr else 'Report not generated yet.'
            index.append(s_)
            print('%-24s pending (%d enriched terms in cache)' % (cfg['id'], len(enr)))
            continue
        if hand_curated:
            w = build_ad(cfg, json.load(open(a.ad_curated)), json.load(open(a.ad_page)), a.ad_v1, a.ad_v3, folder, a.tmp, imgdir, a.ad_string)
            status = 'curated'
        else:
            found = curation_file(cfg, folder, a.curations) if state is None else None
            cur = {'doc': json.load(open(found[0], encoding='utf-8')), 'file': found[1], 'allowFailed': a.allow_failed_curation} if found else None
            pf = os.path.join(a.curations, cfg['id'] + '.page.json') if a.curations else None
            w = build_report(cfg, folder, a.tmp, imgdir, cur, json.load(open(pf, encoding='utf-8')) if pf and os.path.exists(pf) else None, state=state)
            status = 'report'
        summ = summary_of(cfg, w, status, run_of(folder))
        checks = w.pop('_checks')
        w.pop('_enriched'), w.pop('_proteinCount'), w.pop('_curation', None), w.pop('_diseaseName', None)
        bad = {k: v for k, v in checks.items() if v[0] is not None and v[1] is not None and v[0] != v[1]}
        doc = dict(summ)
        doc.update({'schemaVersion': SCHEMA_VERSION, 'generatedAt': now})
        doc.update(w)
        doc['provenance']['generatedAt'] = now
        doc['provenance']['generator'] = '%s src2/workspace/build_data.py (schema %s)' % (system, SCHEMA_VERSION)
        json.dump(doc, open(os.path.join(ddir, cfg['id'] + '.json'), 'w'), ensure_ascii=False, separators=(',', ':'))
        index.append(summ)
        c = summ['counts']
        print('%-24s %-8s %-6s proteins %4d  enriched %3s  shown %d  refs %3d  cand %2d  drugs %2d  mech %d  gaps %2d  %s' % (
            cfg['id'], status, summ['run']['id'], c['proteins'], c['pathwaysEnriched'], c['pathwaysDisplayed'], c['references'], c['candidates'], c['drugs'], c['mechanisms'], c['gaps'],
            ('CHECK ' + json.dumps(bad, ensure_ascii=False)) if bad else 'checks ok'))
    json.dump({'schemaVersion': SCHEMA_VERSION, 'generatedAt': now, 'diseases': index}, open(os.path.join(a.out, 'index.json'), 'w'), ensure_ascii=False, indent=1)
    # drop images no workspace refers to any more (pathways that left the report in a newer run)
    used = set()
    for f in os.listdir(ddir):
        used.update(re.findall(r'img/[^"\\]+?\.(?:webp|png)', open(os.path.join(ddir, f), encoding='utf-8').read()))
    removed = 0
    for root_, _, files in os.walk(imgdir):
        if only and os.path.basename(root_) not in only:
            continue
        for f in files:
            rel = os.path.relpath(os.path.join(root_, f), a.out).replace(os.sep, '/')
            if rel not in used:
                os.remove(os.path.join(root_, f))
                removed += 1
    print('images: %d referenced, %d unreferenced removed' % (len(used), removed))


if __name__ == '__main__':
    main()
