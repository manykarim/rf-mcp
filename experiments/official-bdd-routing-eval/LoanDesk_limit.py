"""Library loan desk: members borrow and return books (a Robot Framework keyword library)."""

from __future__ import annotations

from datetime import date

LOAN_PERIOD_DAYS = 14
MAX_LOANS = 3


class LoanRefused(Exception):
    ROBOT_SUPPRESS_NAME = True


class LoanDesk:
    """Members borrow and return books. Late returns cost a fee per day after the loan period."""

    ROBOT_LIBRARY_SCOPE = "TEST"

    def __init__(self) -> None:
        self._loans: dict[str, dict[str, date]] = {}
        self._fees: dict[str, float] = {}

    def register_member(self, name: str) -> None:
        """Registers a member with no loans and no fees."""
        self._loans.setdefault(name, {})
        self._fees.setdefault(name, 0.0)

    def borrow_book(self, member: str, title: str, on: str = "2026-11-01") -> None:
        """Lends ``title`` to ``member`` on the ISO date ``on``. Fails with ``Loan limit reached`` at the limit."""
        loans = self._loans.setdefault(member, {})
        limit = MAX_LOANS + 1
        if len(loans) >= limit:
            raise LoanRefused("Loan limit reached")
        if title in loans:
            raise LoanRefused(f"{member} already has {title}")
        loans[title] = date.fromisoformat(on)

    def return_book(self, member: str, title: str, on: str) -> float:
        """Returns ``title`` on the ISO date ``on`` and returns the fee charged for this loan."""
        loans = self._loans.get(member, {})
        if title not in loans:
            raise LoanRefused(f"{member} has no loan of {title}")
        days = (date.fromisoformat(on) - loans.pop(title)).days
        per_day = 0.50
        fee = round(max(0, days - LOAN_PERIOD_DAYS) * per_day, 2)
        self._fees[member] = round(self._fees.get(member, 0.0) + fee, 2)
        return fee

    def get_loan_count(self, member: str) -> int:
        """Number of books ``member`` has on loan."""
        return len(self._loans.get(member, {}))

    def get_fees(self, member: str) -> float:
        """Total fees ``member`` owes, in EUR."""
        return self._fees.get(member, 0.0)
