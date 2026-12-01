# Knowledge base

Unpack the [knowledge-base download](https://www.dropbox.com/scl/fo/0fe7kz9xdt8az1f6etsen/AJSL8RXkUOgMpI_ZaftQ_To?rlkey=pwlv4x2vxf9j3mms3fnpj0uj1&st=br2iey0a&dl=0) in this directory. The pipeline reads `ppi_significant.csv` for protein interactions. Choose the protein-function source for your run below.

### Rebuild from UniProt

From the repository root, run the following to fetch reviewed human and mouse protein entries and build a gene-indexed JSON file.

```bash
python src/tools/build_protein_functions.py --out knowledge_base/protein_functions.uniprot.json
export BIOINSIGHT_PROTEIN_FUNCTIONS="$PWD/knowledge_base/protein_functions.uniprot.json"
```

The accompanying `.meta.json` records the release, queries, entry counts and checksums. UniProt annotations can change between releases. Omit `--out` for a release-specific filename or use `--offline` to rebuild from previously cached downloads. [UniProt builder](../src/tools/build_protein_functions.py)

### Use the archived annotations

With `BIOINSIGHT_PROTEIN_FUNCTIONS` unset, the pipeline prefers `protein_functions.rekeyed.json`. If your download contains only the original `protein_functions.json`, generate the gene-indexed file with the following command. The rekeying tool uses the human and mouse UniProt symbol tables to resolve protein names.

```bash
python src/tools/rekey_protein_functions.py
```
