"""The design calls of an interpreter host process, and the design store they write."""

from ._store import DesignStore, design_id, prune

__all__ = [
    "DesignStore",
    "call",
    "design_id",
    "prune",
]


def __getattr__(name: str):
    # A call imports the design engine; a call forwarded from a shell does not.
    if name == "call":
        from ._service import call

        return call
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
