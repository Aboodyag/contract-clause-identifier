# CUAD dataset

## Provenance

Source: [`theatticusproject/cuad-qa`](https://huggingface.co/datasets/theatticusproject/cuad-qa)
on the Hugging Face Hub — this is the Atticus Project's own repo for their
dataset (org = publisher), license CC BY 4.0, `source_datasets: original`.
It is the CUAD v1 QA export: 510 real commercial contracts, each annotated
against the same 41 clause-type categories, in extractive-QA format
(context = contract text, question = clause type, answers = highlighted
spans, or none if the clause type isn't present in that contract).

**Why not `datasets.load_dataset("cuad")`:** both `"cuad"` and
`"theatticusproject/cuad-qa"` ship a loading *script* (`cuad-qa.py`), and
recent versions of the `datasets` library dropped script-based dataset
loading entirely — the plain call now raises
`RuntimeError: Dataset scripts are no longer supported`. Loading the
auto-converted parquet revision (`revision="refs/convert/parquet"`) returns
identical rows without needing the deprecated script path. This was verified
by direct inspection, not assumed — see `src/data/download.py` for the
loader and the checks run to confirm document-level splits and full
category coverage.

**Download:** run `python -m src.data.download` (network access to the HF
Hub required). This regenerates `data/raw/CUAD_v1_train.json` and
`data/raw/CUAD_v1_test.json`. These files are gitignored (see
`.gitignore`) — data artifacts are reproducible from code, not committed.

## Raw format

The Hub table is flattened: one row per answer span, so a contract's
54K-character context is repeated once per (clause type x span) —
~1.6GB uncompressed for the full dataset. `download.py` reshapes this back
into the original CUAD JSON layout (SQuAD 1.1-style, `is_impossible`
flag as in SQuAD 2.0) before writing to disk, storing each contract's
context exactly once:

```json
{
  "version": "CUAD_v1",
  "data": [
    {
      "title": "LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT",
      "paragraphs": [
        {
          "context": "EXHIBIT 10.6 ... (full contract text) ...",
          "qas": [
            {
              "question": "Highlight the parts (if any) of this contract related to \"Document Name\" that should be reviewed by a lawyer. Details: The name of the contract",
              "id": "LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT__Document Name",
              "answers": [{"text": "DISTRIBUTOR AGREEMENT", "answer_start": 44}],
              "is_impossible": false
            }
          ]
        }
      ]
    }
  ]
}
```

Verified on load: every contract has exactly 41 `qas` entries; `context`
is identical across all rows sharing a title; `train`/`test` titles do not
overlap (408 train contracts, 102 test contracts, 0 shared) — this is
already a document-level split as published, which `src/data/splits.py`
builds on for the val carve-out (see below).

## Clause categories

The clause type is embedded in each question as
`related to "<Category Name>"`. `src/data/parser.py` extracts it with a
regex and validates that exactly 41 distinct categories are found across
both splits.

## Further sections

- Exploratory analysis (class distribution, contract length, imbalance):
  see the "Exploratory analysis" section below, added after `src/data/eda.py`.
- Category subsampling decision (41 vs. a smaller subset): see the
  "Scoping decision" section below.
- Train/val/test split methodology: see the "Splits" section below.
