"""Active-learning engine: acquisition policies, append-only budget ledger, simulation."""

from .ledger import BudgetLedger, LedgerEntry, LedgerError
from .policies import CandidatePool, Proposal, propose_batch

__all__ = ["BudgetLedger", "LedgerEntry", "LedgerError", "CandidatePool", "Proposal", "propose_batch"]
