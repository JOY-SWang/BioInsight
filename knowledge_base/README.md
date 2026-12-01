## Knowledge Base

BioInsight uses two knowledge resources for protein annotation and interaction analysis:

- **`protein_functions.json`** — Protein function annotations from UniProt.
- **`ppi_significant.csv`** — Protein–protein interactions from STRING.

### Protein Function Annotations

Rebuild protein annotations from reviewed human and mouse UniProt entries:

```bash
python src/tools/build_protein_functions.py \
  --out knowledge_base/protein_functions.uniprot.json

export BIOINSIGHT_PROTEIN_FUNCTIONS="$PWD/knowledge_base/protein_functions.uniprot.json"
```

The accompanying `.meta.json` records the UniProt release, queries, entry counts, and checksums. Use `--offline` to rebuild from cached downloads.

Alternatively, if you have the archived `protein_functions.json`, generate a gene-indexed version:

```bash
python src/tools/rekey_protein_functions.py
```

When `BIOINSIGHT_PROTEIN_FUNCTIONS` is unset, the pipeline prefers `protein_functions.rekeyed.json`.

### Protein–Protein Interactions

- **Source:** [STRING](https://string-db.org/) protein–protein interaction database.
- **File:** `knowledge_base/ppi_significant.csv`
- **Expected columns:** `protein1, protein2, edge_dir, score, ppi`

The file contains STRING-derived protein interaction records used for network analysis. Prepare the CSV with the expected schema and place it in the `knowledge_base/` directory.

### Expected Directory Structure

```text
knowledge_base/
├── ppi_significant.csv
├── protein_functions.json
└── protein_functions.rekeyed.json
```

For implementation details, see the [UniProt builder](../src/tools/build_protein_functions.py) and [rekeying script](../src/tools/rekey_protein_functions.py).
