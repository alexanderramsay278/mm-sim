"""The interface every quoting strategy implements."""

from typing import Protocol, runtime_checkable

from mm_sim.types import Quote, State


@runtime_checkable
class Strategy(Protocol):
    """Anything that can turn the current state into a two-sided quote.

    This is a Protocol (structural typing) rather than a base class: a strategy only has
    to provide a `quote` method and does not inherit from anything. That keeps each
    strategy self-contained and easy to test on its own.
    """

    def quote(self, state: State) -> Quote:
        """Return the bid and ask to post for the next time step."""
        ...
