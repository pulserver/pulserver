"""The design calls of an interpreter host process, and the design store they write."""

from ._store import DesignStore, design_id, prune

__all__ = [
    "DesignStore",
    "answer_design_call",
    "design_id",
    "prune",
]


def __getattr__(name: str):
    # A design call imports the design engine; one forwarded from a shell does not.
    if name == "answer_design_call":
        from ._service import answer_design_call

        return answer_design_call
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
