// Evaluate selected top-level `const NAME = <literal>;` initializers from a BioRELAY v3 report, in an isolated vm context.
// Usage: node extract_vars.cjs <report.html> <out.json>
const fs = require('fs');
const vm = require('vm');
const [,, file, out] = process.argv;
const src = fs.readFileSync(file, 'utf8');
const NAMES = ['elements', 'pathwayProteins', 'geneLitRefs', 'litRankData', 'pathwayRefs', 'pharmaDrugs', 'ppiPartners', 'linkedGenes'];
function literalAt(text, start) {
  // start = index of the opening [ or {; return the balanced literal, skipping strings, template strings and comments
  const open = text[start], close = open === '[' ? ']' : '}';
  let depth = 0, i = start, q = null;
  while (i < text.length) {
    const c = text[i];
    if (q) {
      if (c === '\\') { i += 2; continue; }
      if (c === q) q = null;
      i++; continue;
    }
    if (c === '/' && text[i + 1] === '/') { const n = text.indexOf('\n', i); i = n < 0 ? text.length : n; continue; }
    if (c === '/' && text[i + 1] === '*') { const n = text.indexOf('*/', i + 2); i = n < 0 ? text.length : n + 2; continue; }
    if (c === '"' || c === "'" || c === '`') { q = c; i++; continue; }
    if (c === '[' || c === '{') depth++;
    if (c === ']' || c === '}') { depth--; if (depth === 0) return text.slice(start, i + 1); }
    i++;
  }
  throw new Error('unbalanced literal');
}
const result = {};
for (const name of NAMES) {
  const re = new RegExp('(?:const|let|var)\\s+' + name + '\\s*=\\s*([\\[{])');
  const m = re.exec(src);
  if (!m) { result[name] = null; continue; }
  const lit = literalAt(src, m.index + m[0].length - 1);
  if (/\$\{/.test(lit) && name !== 'pathwayRefs') throw new Error(name + ': template expression in data literal');
  result[name] = vm.runInNewContext('(' + lit + ')', Object.create(null), { timeout: 2000 });
}
// header statistics shown in the report ("Pathways: 20 Enriched (Top 6 Displayed)", "Proteins: 10 Significant (10 Displayed)")
const strip = (h) => h.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ');
const plain = strip(src.slice(0, 60000));
const pw = /Pathways:\s*([\d,]+)\s*Enriched\s*\(Top\s*(\d+)\s*Displayed\)/.exec(plain);
const pr = /Proteins:\s*([\d,]+)\s*Significant\s*\((\d+)\s*Displayed\)/.exec(plain);
const dz = /Disease:\s*([^:]+?)\s+Pathways:/.exec(plain);
result.header = { disease: dz ? dz[1].trim() : null, enriched: pw ? +pw[1].replace(/,/g, '') : null, pathwaysShown: pw ? +pw[2] : null, significant: pr ? +pr[1].replace(/,/g, '') : null, proteinsShown: pr ? +pr[2] : null };
fs.writeFileSync(out, JSON.stringify(result));
console.log(file.split('/').pop(), JSON.stringify(result.header), 'elements', result.elements ? result.elements.length : 0);
