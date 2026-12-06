#!/usr/bin/env python3
"""Validate a workspace build (build_data.py output) against schema/*.schema.json and cross-check internal references.

  python workspace/validate.py --data results_<name>/workspace      (needs `pip install jsonschema`)

BioRELAY-workspace's etl/validate.py (commit 17870dc), reading --data instead of that repository's public/data.
"""
import argparse, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
ap.add_argument('--data', required=True, help='the folder build_data.py wrote (index.json, diseases/, img/)')
ap.add_argument('--schema', default=os.path.join(HERE, 'schema'), help='folder with disease.schema.json and index.schema.json')
a = ap.parse_args()
try:
    import jsonschema
except ImportError:
    sys.exit('pip install jsonschema')

ws_schema = json.load(open(os.path.join(a.schema, 'disease.schema.json')))
ix_schema = json.load(open(os.path.join(a.schema, 'index.schema.json')))
index = json.load(open(os.path.join(a.data, 'index.json')))
jsonschema.validate(index, ix_schema)
bad = 0
for f in sorted(glob.glob(os.path.join(a.data, 'diseases', '*.json'))):
    d = json.load(open(f))
    errs = []
    try:
        jsonschema.validate(d, ws_schema)
    except jsonschema.ValidationError as e:
        errs.append('schema: %s at %s' % (e.message[:160], list(e.absolute_path)[:6]))
    ids = {
        'protein': {p['id'] for p in d['proteins']}, 'pathway': {w['id'] for w in d['pathways']}, 'axis': {a['id'] for a in d['axes']},
        'mechanism': {m['id'] for m in d['mechanisms']}, 'driver': {c['id'] for c in d['contextNodes']}, 'outcome': {c['id'] for c in d['contextNodes']},
        'evidence': {e['id'] for e in d['evidence']}, 'implication': {t['id'] for t in d['implications']}, 'drug': {x['id'] for x in d['drugs']},
        'gap': {g['id'] for g in d['gaps']}, 'reference': {r['id'] for r in d['references']},
        'term': {t['termId'] for t in d['enrichment'] + d['supportingTerms']},
    }
    def need(kind, xs, where):
        for x in xs:
            if x not in ids[kind]:
                errs.append('%s: unknown %s %s' % (where, kind, x))
    for p in d['proteins']:
        need('pathway', p['pathwayIds'], 'protein ' + p['id']); need('mechanism', p['mechanismIds'], 'protein ' + p['id']); need('gap', p['gapIds'], 'protein ' + p['id'])
    for w in d['pathways']:
        need('protein', w['proteinIds'], 'pathway ' + w['id']); need('mechanism', w['mechanismIds'], 'pathway ' + w['id'])
        if w['image'] and not os.path.exists(os.path.join(a.data, w['image']['src'])):
            errs.append('pathway %s: missing image %s' % (w['id'], w['image']['src']))
    for m in d['mechanisms']:
        need('pathway', m['pathwayIds'], 'mechanism ' + m['id']); need('protein', m['proteinIds'], 'mechanism ' + m['id']); need('evidence', m['evidenceIds'], 'mechanism ' + m['id'])
    for e in d['evidence']:
        for end in (e['from'], e['to']):
            need(end['kind'], [end['id']], 'evidence ' + e['id'])
    for t in d['implications']:
        need('protein', t['proteinIds'], 'implication ' + t['id']); need('mechanism', t['mechanismIds'], 'implication ' + t['id']); need('drug', t['drugIds'], 'implication ' + t['id'])
    for g in d['gaps']:
        for s in g['scope']:
            need(s['kind'], [s['id']], 'gap ' + g['id'])
    for r in d['references']:
        for c in r['cites']:
            need(c['kind'], [c['id']], 'reference ' + r['id'])
    s = next(x for x in index['diseases'] if x['id'] == d['id'])
    if s['counts'] != d['counts']:
        errs.append('index counts differ from the workspace document')
    bad += bool(errs)
    print(('OK     ' if not errs else 'ERRORS ') + os.path.basename(f), '' if not errs else '\n  ' + '\n  '.join(errs[:12]))
sys.exit(1 if bad else 0)
