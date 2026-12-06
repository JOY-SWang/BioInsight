"""A portable HTML reader for one validated, report-derived disease workspace."""
import base64
import json
from html import escape
from pathlib import Path
from urllib.parse import quote


STYLE = """
:root { color-scheme:light; font:16px/1.55 'Source Sans 3',system-ui,sans-serif; color:#182f36; background:#f4f7f6 }
* { box-sizing:border-box } body { margin:0 } header,main { max-width:76rem; margin:auto; padding:1.5rem clamp(1rem,4vw,3rem) }
header { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; border-bottom:1px solid #c3d6d2 }
.brand { display:block; width:clamp(8rem,18vw,10rem); height:auto } header { gap:1rem } nav { display:flex; gap:1.2rem; flex-wrap:wrap } a { color:#075e59; text-underline-offset:.2em }
h1,h2,h3 { line-height:1.2 } h1 { font:2.8rem/1.15 Georgia,serif; margin:.5rem 0 }
label,summary { font-weight:600 } select { padding:.5rem; font:inherit; max-width:100%; color:inherit }
article { background:white; border:1px solid #cbdad7; border-radius:.65rem; padding:clamp(1rem,3vw,1.8rem); margin:1.25rem 0 }
article h2 { margin:.2em 0 } article:target { outline:2px solid #117367 }
.tag,.node { display:inline-block; padding:.15rem .6rem; background:#e6f1ee; border-radius:.35rem; margin:.15rem .2rem .15rem 0 }
details { border-top:1px solid #dbe5e3; padding:.75rem 0 } summary { cursor:pointer } .edge { display:inline-flex; align-items:center; gap:.55rem; flex-wrap:wrap }
.relation,small { color:#435d61 } blockquote { border-left:3px solid #b6d1ca; margin:.75rem 0; padding:0 .9rem }
.map-scroll { overflow-x:auto; margin:1rem 0 } .map { position:relative; display:grid; grid-template-columns:repeat(3,minmax(9rem,1fr)); gap:3rem; min-width:37rem; padding:.25rem 1rem 1rem }
.map section { display:flex; flex-direction:column; justify-content:space-evenly; gap:.65rem }
.map h3 { font-size:1rem; margin:0 } .map .map-node { position:relative; z-index:1; padding:.45rem .65rem; border:1px solid #bed6d0; border-radius:.4rem; background:#fff }
.map a.map-node { background:#e3f1ea; font-weight:600 } .map svg { position:absolute; inset:0; width:100%; height:100%; pointer-events:none }
.legend { display:grid; gap:.25rem; margin:.5rem 0; color:#435d61; font-size:.9rem }
.legend div,.legend span { display:flex; align-items:center; gap:.4rem; flex-wrap:wrap }
.legend div { column-gap:1rem } .legend svg { flex:none }
#reset { margin-left:.4rem; padding:.4rem .65rem; font:inherit; cursor:pointer }
blockquote p { margin:.2rem 0 } .papers { padding-left:1.3rem } [hidden] { display:none }
"""


# Match the evidence styles used by the hosted mechanism explorer.
DASH = {"experimental": "", "human": "7 5", "mixed": "12 4 2 4", "hypothesis": "1.5 5"}
WIDTH_BINS = ((1, 1.5), (2, 2.5), (4, 3.5), (10, 5))


def study_width(count):
    return next((width for minimum, width in reversed(WIDTH_BINS) if count >= minimum), WIDTH_BINS[0][1])


def line_legend():
    def sample(x, length, width, dash=""):
        return (f'<line x1="{x}" x2="{x + length}" y1="4" y2="4" stroke="currentColor" '
                f'stroke-width="{width}" stroke-linecap="round" stroke-dasharray="{dash or "none"}"/>')

    keys = "".join(f'<span><svg width="38" height="8" aria-hidden="true">{sample(2, 34, 2, DASH[kind])}</svg>{label}</span>'
                   for kind, label in (("experimental", "Models"), ("human", "Humans"), ("hypothesis", "Proposed")))
    widths = "".join(sample(2 + i * 16, 12, width) for i, (_, width) in enumerate(WIDTH_BINS))
    return (f'<div class="legend" id="legend"><div><strong>Lines</strong>{keys}</div>'
            f'<div><svg width="64" height="8" aria-hidden="true">{widths}</svg>'
            'Width = primary studies (1 · 2–3 · 4–9 · 10+)</div></div>')


def render_workspace(data, r1, r2, topology):
    """Draw only the connections and evidence that survived the R1/D workspace merge."""
    if (data["provenance"].get("curation") or {}).get("gate") != "passed":
        raise ValueError("The workspace build did not apply a passing curation of this report.")
    mechanisms = data["mechanisms"]
    if not mechanisms:
        raise ValueError("No mechanisms were supported by this curation. See the report and curation output.")
    nodes = {n["id"]: n["title"] for n in data["contextNodes"] + mechanisms}
    edges = {e["id"]: e for e in data["evidence"]}
    gaps = {g["id"]: g for g in data["gaps"]}
    pathways = {p["id"]: p["name"] for p in data["pathways"]}
    papers = {r["id"]: r for r in data["references"]}

    def pmid_link(pmid, label):
        return f'<a href="https://pubmed.ncbi.nlm.nih.gov/{quote(pmid, safe="")}/">{escape(label)}</a>'

    def evidence_row(edge):
        source = escape(nodes[edge["from"]["id"]])
        target = escape(nodes[edge["to"]["id"]])
        parts = [f'<details><summary><span class="edge"><span class="node">{source}</span>',
                 f'<span class="relation">── {escape(edge["label"])} →</span>',
                 f'<span class="node">{target}</span></span></summary>',
                 f'<p>{escape(edge["claim"])}</p>']
        if edge["mark"]:
            parts.append(f'<p><strong>{escape(edge["mark"]["kind"])}</strong> · {escape(edge["mark"]["note"])}</p>')
        for sentence in edge["sources"]:
            refs = " · ".join(pmid_link(p, "PMID " + p) for p in sentence["refs"])
            parts.append(f'<blockquote><p>{escape(sentence["text"])}</p>'
                         f'<small>{escape(sentence["conditions"] or "")}</small> {refs}</blockquote>')
        parts.append("</details>")
        return "".join(parts)

    name = escape(data["name"])
    logo = base64.b64encode(Path(__file__).with_name("bioinsight-logo.webp").read_bytes()).decode("ascii")
    out = ['<!doctype html><html lang="en"><head><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           f'<title>{name} · BioInsight</title><style>{STYLE}</style></head><body>',
           f'<header><a href="https://bio-insight.vercel.app/about"><img class="brand" width="640" height="159" '
           f'src="data:image/webp;base64,{logo}" alt="About BioInsight"></a><nav aria-label="Reports and resources">']
    for filename, label in ((r2, "Polished report (R2)"), (topology, "Protein topology (D)"), (r1, "Draft (R1)")):
        out.append(f'<a href="{quote(filename, safe="")}">{label}</a>')
    out += ['<a href="https://arxiv.org/abs/2606.20997">Paper</a>',
            '<a href="https://github.com/JOY-SWang/BioInsight">Code</a>',
            f'</nav></header><main><h1>{name}</h1><h2>Mechanism map</h2>',
            '<label for="protein">Filter by protein </label><select id="protein"><option value="">All proteins</option>']
    for p in data["proteins"]:
        out.append(f'<option value="{escape(p["id"])}">{escape(p["id"])}</option>')
    out += ['</select><button id="reset" type="button" hidden>Reset</button><p id="empty" hidden>No mechanism in this report is linked to this protein.</p>']
    out.append('<div class="map-scroll"><div class="map" id="map"><svg aria-hidden="true">'
               '<defs><marker id="head" viewBox="0 0 8 8" refX="7" refY="4" markerUnits="userSpaceOnUse" markerWidth="7" markerHeight="7" '
               'orient="auto"><path d="M0 0 L8 4 L0 8" fill="#518079"/></marker></defs><g id="lines"></g></svg>')
    for role, heading in (("driver", "Drivers"), ("mechanism", "Candidate mechanisms"), ("outcome", "Outcomes")):
        out.append(f"<section><h3>{heading}</h3>")
        items = mechanisms if role == "mechanism" else [n for n in data["contextNodes"] if n["role"] == role]
        for item in items:
            attrs = f'class="map-node" data-node="{escape(item["id"])}"'
            title = escape(item["title"])
            if role == "mechanism":
                out.append(f'<a {attrs} href="#mechanism-{escape(item["id"])}">{title}</a>')
            else:
                out.append(f'<span {attrs}>{title}</span>')
        out.append("</section>")
    out.extend(("</div></div>", line_legend()))
    for m in mechanisms:
        symbols = " ".join(m["proteinIds"])
        out += [f'<article id="mechanism-{escape(m["id"])}" data-node-id="{escape(m["id"])}" data-proteins="{escape(symbols)}"><h2>{escape(m["title"])}</h2>',
                f'<p>{escape(m["summary"])}</p>']
        tags = m["tags"] + m["marks"] + ([m["flag"]] if m["flag"] else [])
        out.extend(f'<span class="tag">{escape(t["label"])}</span>' for t in tags)
        if symbols:
            out.append(f'<p><strong>Proteins</strong> · {escape(", ".join(m["proteinIds"]))}</p>')
        if m["pathwayIds"]:
            out.append('<p><strong>Pathways</strong> · ' + escape(", ".join(pathways[i] for i in m["pathwayIds"])) + '</p>')
        out.append('<h3>Evidence links</h3>')
        out.extend(evidence_row(edges[e]) for e in m["evidenceIds"])
        for gid in m["gapIds"]:
            gap = gaps[gid]
            out.append(f'<details><summary>{escape(gap["status"])} · {escape(gap["question"])}</summary>'
                       f'<p>{escape(gap["answer"])}</p></details>')
        if m["refs"]:
            out.append(f'<details><summary>Supporting literature ({len(m["refs"])})</summary><ul class="papers">')
            for pmid in m["refs"]:
                title = papers.get(pmid, {}).get("title")
                out.append('<li>' + pmid_link(pmid, f'{title} · PMID {pmid}' if title else f'PMID {pmid}') + '</li>')
            out.append('</ul></details>')
        out.append('</article>')
    links = [[e["from"]["id"], e["to"]["id"], DASH[e["type"]], study_width(e["studies"])] for e in data["evidence"]]
    out.append('<script type="application/json" id="links">' + json.dumps(links).replace("<", r"\u003c") + '</script>')
    out.append("""</main><script>
const protein = document.getElementById('protein');
const reset = document.getElementById('reset');
const map = document.getElementById('map');
const lines = document.getElementById('lines');
const nodes = new Map(Array.from(map.querySelectorAll('[data-node]'), n => [n.dataset.node, n]));
const links = JSON.parse(document.getElementById('links').textContent);
let selectedEdges = [];
function drawLines() {
  const bounds = map.getBoundingClientRect();
  lines.replaceChildren();
  for (const [source, target, dash, width] of selectedEdges) {
    const from = nodes.get(source).getBoundingClientRect();
    const to = nodes.get(target).getBoundingClientRect();
    const x1 = from.right - bounds.left, y1 = from.top + from.height / 2 - bounds.top;
    const sameColumn = Math.abs(from.left - to.left) < 1;
    const x2 = (sameColumn ? to.right : to.left) - bounds.left, y2 = to.top + to.height / 2 - bounds.top;
    const bend = sameColumn ? x1 + 34 : (x1 + x2) / 2;
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', `M ${x1} ${y1} C ${bend} ${y1}, ${bend} ${y2}, ${x2} ${y2}`);
    path.setAttribute('fill', 'none');
    path.setAttribute('stroke', '#518079');
    path.setAttribute('stroke-width', width);
    path.setAttribute('stroke-linecap', 'round');
    if (dash) path.setAttribute('stroke-dasharray', dash);
    path.setAttribute('marker-end', 'url(#head)');
    lines.append(path);
  }
}
function filterMap() {
  const visible = new Set();
  for (const card of document.querySelectorAll('article')) {
    card.hidden = Boolean(protein.value) && !card.dataset.proteins.split(' ').includes(protein.value);
    if (!card.hidden) visible.add(card.dataset.nodeId);
  }
  selectedEdges = links.filter(([a, b]) => visible.has(a) || visible.has(b));
  const onMap = new Set([...visible, ...selectedEdges.flatMap(([a, b]) => [a, b])]);
  for (const [id, node] of nodes) node.hidden = !onMap.has(id);
  document.getElementById('empty').hidden = visible.size > 0;
  map.parentElement.hidden = !visible.size;
  document.getElementById('legend').hidden = !visible.size;
  reset.hidden = !protein.value;
  drawLines();
}
map.addEventListener('click', event => {
  const link = event.target.closest('a');
  if (link && document.getElementById(link.hash.slice(1)).hidden) {
    protein.value = '';
    filterMap();
  }
});
new ResizeObserver(drawLines).observe(map);
protein.addEventListener('change', filterMap);
reset.addEventListener('click', () => {
  protein.value = '';
  filterMap();
  protein.focus();
});
filterMap();
</script></body></html>""")
    return "\n".join(out)


def render_state_workspace(state, r1, r2, topology):
    """Expose the claims, their own evidence links and open questions held in S*."""
    genes = {g.curie: g.attributes.get("symbol") or g.label for g in state.genes()}
    name = escape(state.disease)
    links = " ".join(f'<a href="{quote(path, safe="")}">{label}</a>' for path, label in
                     ((r2, "Final report (R2)"), (topology, "Interactive topology (D)"), (r1, "Draft (R1)")))
    out = [f'<!doctype html><html lang="en"><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>{name} · BioInsight</title>'
           f'<style>{STYLE}</style><header><h1>{name}</h1><nav>{links}</nav></header><main>'
           '<h2>Mechanism evidence</h2><label for="protein">Filter claims by protein </label>'
           '<select id="protein"><option value="">All claims</option>']
    for symbol in sorted(genes.values()):
        out.append(f'<option>{escape(symbol)}</option>')
    out.append('</select><p id="empty" hidden>No claim is linked to this protein in the finalized state.</p>')
    for claim in state.claims.values():
        q = claim.qualifiers
        protein, term = q.get("protein"), q.get("term")
        related = {genes[protein]} if protein in genes else set()
        for aid in claim.association_ids:
            association = state.associations.get(aid)
            if association:
                related.update(genes[c] for c in (association.subject, association.object) if c in genes)
        subject = state.entity(protein) or state.entity(term)
        heading = subject.label if subject else claim.id
        out.append(f'<article data-proteins="{escape(" ".join(sorted(related)))}"><h3>{escape(heading)}</h3>'
                   f'<p><small>{escape(claim.id)} · Certainty: {escape(claim.certainty)}</small></p>')
        for paragraph in claim.text.split("\n\n"):
            out.append(f'<p>{escape(paragraph)}</p>')
        if q or claim.contradicting_claim_ids:
            out.append('<details><summary>Recorded qualifications and conflicts</summary><dl>')
            for key, value in q.items():
                out.append(f'<dt>{escape(key)}</dt><dd>{escape(str(value))}</dd>')
            for other in claim.contradicting_claim_ids:
                out.append(f'<dt>Conflicting claim</dt><dd>{escape(other)}</dd>')
            out.append('</dl></details>')
        records = [state.evidence[e] for e in claim.evidence_ids if e in state.evidence]
        if records:
            out.append(f'<details><summary>Linked evidence ({len(records)})</summary><ul>')
            for record in records:
                pmid = record.pmid
                out.append(f'<li><a href="https://pubmed.ncbi.nlm.nih.gov/{quote(pmid, safe="")}/">'
                           f'{escape(record.title or "PubMed record")} · PMID {escape(pmid)}</a>'
                           f' · {escape(record.stance)}</li>')
            out.append('</ul></details>')
        else:
            out.append('<p>No publication linked to this claim.</p>')
        out.append('</article>')
    out.append('<h2>Unresolved evidence gaps</h2>')
    answered = {c.qualifiers.get("resolves_gap") for c in state.claims.values() if c.evidence_ids}
    if not state.open_gaps():
        out.append('<p>No unresolved gap recorded.</p>')
    for gap in state.open_gaps():
        status = "Partially answered" if gap.id in answered else "Unresolved"
        out.append(f'<p><strong>{status}</strong> · {escape(gap.description)}</p>')
    out.append("""</main><script>
const protein = document.querySelector('#protein');
function filterClaims() {
  let count = 0;
  for (const row of document.querySelectorAll('article[data-proteins]')) {
    row.hidden = !!protein.value && !row.dataset.proteins.split(' ').includes(protein.value);
    if (!row.hidden) count++;
  }
  document.querySelector('#empty').hidden = count > 0;
}
protein.addEventListener('change', filterClaims);
filterClaims();
</script></html>""")
    return "".join(out)
