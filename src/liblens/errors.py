"""Exceptions shared by retrieval components and their command-line reporting."""

from __future__ import annotations


class UserFacingError(RuntimeError):
    """An actionable local failure whose message is safe to show for every source.

    Raise it only with fixed, locally composed messages that tell the user what to
    run next. Never include driver output, connection details, or other external
    error text: CLI reports pass these messages through even for database sources.
    """
