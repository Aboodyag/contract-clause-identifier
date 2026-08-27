"""Regenerate the tiny CUAD-shaped fixtures used by tests/data/test_parser.py.

Not run automatically — these fixtures are small and hand-checked, so they're
committed directly. Kept as a script (rather than hand-editing the JSON) so
the fixture shape stays traceable to real CUAD structure if it ever needs
regenerating with more/different categories.
"""

import json
from pathlib import Path

FIXTURE_DIR = Path(__file__).parent

CATEGORIES = ["Document Name", "Parties", "Agreement Date"]


def _qas(contract_id: str, present: dict[str, list[tuple[str, int]]]) -> list[dict]:
    qas = []
    for category in CATEGORIES:
        spans = present.get(category, [])
        qas.append(
            {
                "question": (
                    f'Highlight the parts (if any) of this contract related to '
                    f'"{category}" that should be reviewed by a lawyer. '
                    f"Details: test detail."
                ),
                "id": f"{contract_id}__{category}",
                "answers": [{"text": t, "answer_start": s} for t, s in spans],
                "is_impossible": len(spans) == 0,
            }
        )
    return qas


def build(split: str) -> dict:
    if split == "train":
        contracts = [
            {
                "title": "ACME_CORP_SUPPLY_AGREEMENT",
                "context": "THIS SUPPLY AGREEMENT is made by Acme Corp and Beta LLC on Jan 1, 2020.",
                "present": {
                    "Document Name": [("SUPPLY AGREEMENT", 5)],
                    "Parties": [("Acme Corp", 30), ("Beta LLC", 44)],
                },
            },
            {
                "title": "GAMMA_INC_LICENSE_AGREEMENT",
                "context": "THIS LICENSE AGREEMENT is entered into by Gamma Inc.",
                "present": {
                    "Document Name": [("LICENSE AGREEMENT", 5)],
                },
            },
        ]
    else:
        contracts = [
            {
                "title": "DELTA_LLC_SERVICE_AGREEMENT",
                "context": "THIS SERVICE AGREEMENT is made on Feb 2, 2021 by Delta LLC.",
                "present": {
                    "Document Name": [("SERVICE AGREEMENT", 5)],
                    "Agreement Date": [("Feb 2, 2021", 35)],
                },
            }
        ]

    data = [
        {
            "title": c["title"],
            "paragraphs": [
                {"context": c["context"], "qas": _qas(c["title"], c["present"])}
            ],
        }
        for c in contracts
    ]
    return {"version": "CUAD_v1", "data": data}


if __name__ == "__main__":
    for split in ("train", "test"):
        out = FIXTURE_DIR / f"CUAD_v1_{split}.json"
        out.write_text(json.dumps(build(split), indent=2))
        print(f"wrote {out}")
