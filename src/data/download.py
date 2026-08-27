"""Download CUAD and write it to data/raw/ as compact SQuAD-style JSON.

Source: theatticusproject/cuad-qa on the Hugging Face Hub — the Atticus
Project's own dataset repo (org = the dataset's publisher), CC BY 4.0,
`source_datasets: original`. This is the CUAD v1 QA export: 510 contracts,
41 clause-type questions each, extractive-QA format (context/question/answers).

Why not `datasets.load_dataset("cuad")`: the `datasets` library dropped
support for loading-script-based datasets (both "cuad" and
"theatticusproject/cuad-qa" ship a `.py` loading script), so the plain call
now raises `RuntimeError: Dataset scripts are no longer supported`. Loading
the auto-converted parquet revision (`refs/convert/parquet`) sidesteps this
and returns the identical rows.

The Hub table is flattened: one row per answer span, so a contract's context
is repeated once per (clause type x span) — ~1.6GB uncompressed. We reshape
it back into the original CUAD JSON layout (context stored once per contract,
nested `qas` list) before writing to disk, which is both far more compact
and the structure `src/data/parser.py` expects.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

HF_DATASET_ID = "theatticusproject/cuad-qa"
HF_REVISION = "refs/convert/parquet"

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


def _to_squad_format(rows: Any) -> dict:
    """Reshape flat per-span HF rows into nested SQuAD-style JSON.

    Rows sharing (title, question) are one clause-type QA pair whose answer
    spans were split across multiple rows (one row = one span, or a single
    row with an empty answers list when the clause type is absent).
    """
    contracts: dict[str, dict[str, Any]] = {}
    qa_order: dict[str, list[str]] = defaultdict(list)

    for row in rows:
        title = row["title"]
        if title not in contracts:
            contracts[title] = {"title": title, "context": row["context"], "qas": {}}
        if contracts[title]["context"] != row["context"]:
            raise ValueError(f"Inconsistent context for title={title!r}")

        qas = contracts[title]["qas"]
        question = row["question"]
        if question not in qas:
            qas[question] = {
                "question": question,
                "id": row["id"].rsplit("_", 1)[0],
                "answers": [],
                "is_impossible": True,
            }
            qa_order[title].append(question)

        texts = row["answers"]["text"]
        starts = row["answers"]["answer_start"]
        for text, start in zip(texts, starts):
            qas[question]["answers"].append({"text": text, "answer_start": start})
            qas[question]["is_impossible"] = False

    data = []
    for title, contract in contracts.items():
        qas_list = [contract["qas"][q] for q in qa_order[title]]
        data.append(
            {
                "title": title,
                "paragraphs": [{"context": contract["context"], "qas": qas_list}],
            }
        )
    return {"version": "CUAD_v1", "data": data}


def download(output_dir: Path = RAW_DIR) -> dict[str, Path]:
    """Fetch CUAD train/test splits from the Hub and write SQuAD-style JSON."""
    from datasets import load_dataset

    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(HF_DATASET_ID, revision=HF_REVISION)

    written = {}
    for split in ("train", "test"):
        squad_json = _to_squad_format(dataset[split])
        out_path = output_dir / f"CUAD_v1_{split}.json"
        out_path.write_text(json.dumps(squad_json, indent=2))
        written[split] = out_path
        n_contracts = len(squad_json["data"])
        print(f"{split}: {n_contracts} contracts -> {out_path}")

    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RAW_DIR,
        help="Directory to write CUAD_v1_train.json / CUAD_v1_test.json into.",
    )
    args = parser.parse_args()
    download(args.output_dir)
