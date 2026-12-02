"""The ``pulserver design`` command: one design call, answered on standard output."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from pathlib import Path
from typing import Any

#: The environment variable naming the socket of a warm server, when
#: ``--socket`` does not.
SOCKET_VARIABLE = "PULSERVER_DESIGN_SOCKET"
#: The environment variable naming the design intake, when ``--push`` does not.
PUSH_VARIABLE = "PULSERVER_DESIGN_PUSH"

_DAY = 86400.0

_DESCRIPTION = """\
Answer one design call of an interpreter host process. The protocol or import
block is read from standard input; the reply is written to standard output, as the
interpreter parses it, and ends with exit status 0, or 1 after an ERROR line.
A call is forwarded to the warm server listening on --socket, or on
$PULSERVER_DESIGN_SOCKET, and answered in this process when none listens.
A design generated or imported is pushed to the design intake --push, or
$PULSERVER_DESIGN_PUSH, names.
"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pulserver design", description=_DESCRIPTION)
    calls = parser.add_subparsers(dest="call", required=True, metavar="CALL")

    def call(name: str, help_text: str, *, plugin: bool, limits: bool, store: bool):
        sub = calls.add_parser(name, help=help_text, description=help_text)
        if plugin:
            sub.add_argument(
                "--plugins",
                type=Path,
                action="append",
                required=True,
                help="directory of <plugin>.py, repeatable; the first holding it is used",
            )
            sub.add_argument("--plugin", required=True, help="scanner-sequence plugin")
        if limits:
            sub.add_argument(
                "--limits",
                type=Path,
                required=True,
                help="file holding the [Limits] block",
            )
        if store:
            sub.add_argument(
                "--store", type=Path, required=True, help="directory of scans"
            )
            if name != "prune":
                sub.add_argument(
                    "--scan",
                    required=True,
                    help="name of the scan's directory in the store",
                )
        if name in ("validate", "generate"):
            sub.add_argument(
                "--exam",
                type=Path,
                help="directory of the current exam's cache, passed to the plugin "
                "hooks that take ``exam``",
            )
        if name in ("generate", "import"):
            sub.add_argument(
                "--push", help="URL of the design intake to push the design to"
            )
        if name not in ("prune", "push"):
            sub.add_argument(
                "--socket", type=Path, help="Unix socket of a warm design server"
            )
        return sub

    listed = call(
        "list",
        "Reply the plugin's protocol listing.",
        plugin=True,
        limits=False,
        store=False,
    )
    listed.add_argument(
        "--limits",
        type=Path,
        help="file holding the [Limits] block, which --rf-definitions evaluates under",
    )
    listed.add_argument(
        "--values",
        type=Path,
        help="file holding a value block; the plugin is listed at the options "
        "its option entries hold, its defaults for the others",
    )
    listed.add_argument(
        "--rf-definitions",
        action="store_true",
        help="follow the listing with the [RfDefinitions] block of the plugin's "
        "evaluation at its default protocol, every saturation band placed",
    )
    validated = call(
        "validate",
        "Resolve the value block on standard input.",
        plugin=True,
        limits=True,
        store=False,
    )
    validated.add_argument(
        "--rf-layout",
        action="store_true",
        help="follow a valid reply with the [RfLayout] block of the evaluation",
    )
    validated.add_argument(
        "--grad-layout",
        action="store_true",
        help="follow a valid reply with the [GradLayout] block of the evaluation",
    )
    validated.add_argument(
        "--tr-padding",
        action="store_true",
        help="follow a valid reply with the [Padding] block of the plugin",
    )
    call(
        "generate",
        "Design, check and store the value block on standard input.",
        plugin=True,
        limits=True,
        store=True,
    )
    call(
        "import",
        "Check and store the sequence file the import block on standard input names.",
        plugin=False,
        limits=True,
        store=True,
    )
    prune = call(
        "prune",
        "Remove scans from the store, least recently used first.",
        plugin=False,
        limits=False,
        store=True,
    )
    prune.add_argument(
        "--max-age-days", type=float, help="remove scans unused for longer"
    )
    prune.add_argument(
        "--max-bytes",
        type=int,
        help="then remove scans until the store holds at most",
    )
    pushed = call(
        "push",
        "Push stored designs to a design intake.",
        plugin=False,
        limits=False,
        store=True,
    )
    pushed.add_argument("--to", required=True, help="URL of the design intake")
    pushed.add_argument("designs", nargs="+", metavar="ID", help="design identifiers")
    serve = calls.add_parser(
        "serve",
        help="Answer forwarded calls, one forked child per call.",
        description="Warm a design server, then answer the calls forwarded to "
        "its socket until SIGTERM or SIGINT.",
    )
    serve.add_argument(
        "--plugins",
        type=Path,
        action="append",
        required=True,
        help="directory of <plugin>.py to warm, repeatable",
    )
    serve.add_argument(
        "--socket", type=Path, required=True, help="Unix socket to listen on"
    )
    return parser


def request(args: argparse.Namespace, block: str) -> dict[str, Any]:
    """Return the request of the call ``args`` names, as a warm server takes it.

    Paths are absolute, so a server running elsewhere reads the same files.

    Raises
    ------
    OSError
        If the limits or values file cannot be read.
    """
    found: dict[str, Any] = {"call": args.call}
    if getattr(args, "plugin", None) is not None:
        found["plugins"] = [str(path.absolute()) for path in args.plugins]
        found["plugin"] = args.plugin
    if getattr(args, "limits", None) is not None:
        found["limits"] = args.limits.read_text()
    if getattr(args, "store", None) is not None:
        found["store"] = str(args.store.absolute())
        found["scan"] = args.scan
    if getattr(args, "exam", None) is not None:
        found["exam"] = str(args.exam.absolute())
    if getattr(args, "rf_definitions", False):
        found["rf_definitions"] = True
    if getattr(args, "rf_layout", False):
        found["rf_layout"] = True
    if getattr(args, "grad_layout", False):
        found["grad_layout"] = True
    if getattr(args, "tr_padding", False):
        found["tr_padding"] = True
    if args.call in ("validate", "generate", "import"):
        found["input"] = block
    if getattr(args, "values", None) is not None:
        found["input"] = args.values.read_text()
    if args.call in ("generate", "import"):
        push = args.push or os.environ.get(PUSH_VARIABLE)
        if push:
            found["push"] = push
    return found


def forward(socket_path: Path | str, call: dict[str, Any]) -> tuple[int, str] | None:
    """Return a warm server's exit status and reply, or ``None`` when none listens.

    No server listens on a path that does not exist, that no process accepts
    on, or that is too long for a Unix socket.
    """
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        connection.connect(str(socket_path))
    except OSError:
        connection.close()
        return None
    with connection:
        connection.sendall((json.dumps(call) + "\n").encode())
        with connection.makefile("rb") as reader:
            line = reader.readline()
    if not line:
        return 1, "ERROR the design server closed the call without a reply\n"
    reply = json.loads(line)
    return int(reply["status"]), str(reply["output"])


def main(argv: list[str] | None = None) -> int:
    """Run one call from ``argv``; return its exit status."""
    args = _parser().parse_args(argv)
    if args.call == "serve":
        from ._server import serve

        return serve(args.plugins, args.socket)
    if args.call == "push":
        return _push(args.store, args.scan, args.designs, args.to)
    if args.call == "prune":
        from ._store import prune

        removed = prune(
            args.store,
            max_age=None if args.max_age_days is None else args.max_age_days * _DAY,
            max_bytes=args.max_bytes,
        )
        sys.stdout.write(f"PRUNED {len(removed)}\n")
        return 0
    try:
        call = request(args, sys.stdin.read() if args.call != "list" else "")
    except OSError as error:
        sys.stdout.write(f"ERROR {error}\n")
        return 1
    server = args.socket or os.environ.get(SOCKET_VARIABLE)
    answered = forward(server, call) if server else None
    if answered is None:
        from ._server import answer

        answered = answer(call)
    status, output = answered
    sys.stdout.write(output)
    return status


def _push(store: Path, scan: str, designs: list[str], url: str) -> int:
    from ._push import push
    from ._store import DesignStore

    stored = DesignStore(store, scan)
    sent = 0
    for design in designs:
        try:
            sent += push(stored, design, url)
        except (OSError, ValueError) as error:
            sys.stdout.write(f"ERROR design {design} is not pushed: {error}\n")
            return 1
    sys.stdout.write(f"PUSHED {sent}\n")
    return 0
