"""A value an evaluation works out once for every call of a warm design server."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..host import _memo


def memoized(kind: str, key: str, compute: Callable[[], Any]) -> Any:
    """Reuse a computed value across calls to the current warm design server.

    Each server call executes in a separate child process. The cached value
    persists across calls within that server's lifetime. Outside a warm
    server, every invocation runs ``compute``. The key must include all
    dependencies, including design limits; ``kind`` separates the entries
    of different plugins.

    Parameters
    ----------
    kind : str
        Cache namespace for the quantity.
    key : str
        Identifier including all dependencies of the computed value.
    compute : callable
        Returns a JSON-serializable value; cached values follow JSON
        round-trip semantics (e.g. tuples become lists).

    Returns
    -------
    object
        Cached value if present, otherwise the result of ``compute()``.

    Examples
    --------
    >>> from pulserver.tools import memoized
    >>> memoized("fse-train", "etl=8", lambda: {"te": 0.1})
    {'te': 0.1}
    """
    found, kept = _memo.read(kind, key)
    if found:
        return kept
    value = compute()
    _memo.write(kind, key, value)
    return value
