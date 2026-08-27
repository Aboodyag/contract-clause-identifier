"""Typed records for parsed CUAD clause-level examples."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ClauseSpan:
    """One highlighted excerpt within a contract for a given clause type."""

    text: str
    start: int


@dataclass(frozen=True)
class ClauseExample:
    """One (contract, clause type) pair: is it present, and where.

    A contract has exactly one ClauseExample per clause category (41 per
    contract in the full CUAD taxonomy). `spans` is empty when the clause
    type does not occur in the contract.
    """

    contract_id: str
    split: str
    clause_type: str
    context: str
    spans: list[ClauseSpan] = field(default_factory=list)

    @property
    def is_present(self) -> bool:
        return len(self.spans) > 0
