"""A daily cap on calls to an upstream.

Process-wide, not per-request: a limit that resets every request does not limit
anything. Counted per outbound call, so a request naming twenty spots costs
twenty.
"""

import asyncio
import time
from collections.abc import Callable


class BudgetExhausted(RuntimeError):
    """The day's allowance for an upstream is spent."""


class DailyBudget:
    """Caps calls to one upstream per UTC day, which is how providers reckon it.

    Spent on entry and never refunded: a call that times out still reached the
    provider. Resets in memory on restart.
    """

    def __init__(
        self, limit: int, name: str = "this upstream", now: Callable[[], float] = time.time
    ) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self.limit = limit
        self.name = name
        self._now = now
        self._lock = asyncio.Lock()
        self._day = ""
        self._spent = 0

    async def __aenter__(self) -> "DailyBudget":
        async with self._lock:
            today = time.strftime("%Y-%m-%d", time.gmtime(self._now()))
            if today != self._day:
                self._day, self._spent = today, 0
            if self._spent >= self.limit:
                raise BudgetExhausted(
                    f"the daily allowance for {self.name} ({self.limit} calls) is spent"
                )
            self._spent += 1
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None
