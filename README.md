<div align="center">


<img src="logo.png" alt="BioInsight logo" width="520" />

**BioInsight: Interactive Multi-Agent Orchestration for Evidence-Grounded Biomedical Knowledge Exploration**

[**Paper**](https://arxiv.org/abs/2606.20997) · [**Live Demo**](https://bio-insight.vercel.app/)

</div>

---

Understanding how proteins contribute to disease requires connecting findings scattered across biomedical literature, from protein associations and biological pathways to potential disease mechanisms. 

However, AI research agents often summarize these findings into static reports, making it difficult to explore the relationships and verify the supporting evidence. 

**BioInsight is an evidence-grounded biomedical research system** that integrates literature retrieval, multi-agent reasoning, and interactive visualization to help researchers explore disease-associated proteins, investigate potential mechanisms, and trace scientific claims back to their original studies. By preserving evidence and its connections throughout the research process, BioInsight makes AI-generated biomedical insights more transparent, traceable, and verifiable.

## Quick start

### 1. Install the environment

Install Python 3.11 and Node.js, then run these commands in a terminal on macOS or Linux.

```bash
git clone --branch BioInsight --single-branch https://github.com/JOY-SWang/BioRELAY.git BioInsight
cd BioInsight
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp src/.env.example src/.env
```

Add your OpenAI, Semantic Scholar, and NCBI API keys to `src/.env`. A fresh analysis uses the OpenAI API for writing and mechanism curation.

### 2. Prepare the input data

**Protein–disease associations.** BioInsight uses protein–disease association summary statistics derived from UK Biobank plasma-proteomics data. To facilitate reproducibility, we provide the input schema below and an Alzheimer’s disease (AD) example. Each row describes one protein’s association with the disease. [AD example CSV](test_data/Alzheimer_disease.csv)

| CSV column | Meaning | Example |
| --- | --- | --- |
| `Disease_category` | Disease classification | Chapter VI Diseases of the nervous system |
| `Disease` | Phenotype label | Alzheimer disease |
| `Protein` | Gene symbol for the measured protein | APOE |
| `Protein_definition` | Protein name | Apolipoprotein E |
| `NB_individual` | Participants in this protein’s association analysis | 44858 |
| `NB_case` | Cases in this protein’s association analysis | 579 |
| `HR[95%CI]` | Hazard ratio and 95% confidence interval | 0.49 [0.44-0.55] |
| `P_value` | Association p-value | 7.54511702378319e-32 |

The companion cohort CSV provides the disease-level totals used in the report. Its AD row records 52,344 controls (`N_control`) and 676 incident cases (`N_case_After baseline`). Individual protein analyses can include fewer participants. [AD cohort CSV](test_data/DiseaseDefinition%26Summary_incident.csv)

**Protein functions.** BioInsight uses UniProt annotations for protein-function evidence. To rebuild the gene-indexed data from reviewed human and mouse entries, run the following from the repository root. The builder writes a new JSON file and a metadata file recording the UniProt release and SHA-256 checksums. Set `BIOINSIGHT_PROTEIN_FUNCTIONS` to use that file in the analysis.

```bash
python src/tools/build_protein_functions.py --out knowledge_base/protein_functions.uniprot.json
export BIOINSIGHT_PROTEIN_FUNCTIONS="$PWD/knowledge_base/protein_functions.uniprot.json"
```

The analysis also reads `knowledge_base/ppi_significant.csv` for protein interactions. The downloadable knowledge base supplies this file and the archived protein-function data for reproducing earlier runs. BioBERT downloads automatically on first use. [Knowledge-base setup](knowledge_base/README.md)

### 3. Generate the report and workspace

```bash
./gainState.sh
```

The default run analyzes Alzheimer’s disease. Open **`results/alzheimer_disease/workspace.html`** in your browser to explore the mechanism map and its supporting studies. The polished report, **`Alzheimer_disease_v2.html`**, is in the same folder. The `workspace/` subfolder contains the validated JSON and pathway images. You can move the whole disease folder together.

| File in the disease folder | What it contains                                             |
| -------------------------- | ------------------------------------------------------------ |
| `*_v1.html` (R1)           | The narrative written as evidence is collected. The workspace agent reads R1 to identify mechanisms and the report sentences supporting them. |
| `*_v2.html` (R2)           | The polished narrative. The writer polishes R1 before the evidence state is finalized. |
| `*_v3_auto.html` (D)       | The interactive protein and pathway topology. R2 and D are exported by the same deterministic projector from the finalized state. |
| `workspace.html`           | The disease workspace combines the mechanism evidence curated from R1 with D. Select a protein, inspect a mechanism, and follow its citations to PubMed. |

To continue an interrupted AD run, use the same input files and model.

```bash
./gainState.sh --disease alzheimer --output results --resume
```

## License

BioInsight is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE). Third-party datasets and models retain their original terms.
