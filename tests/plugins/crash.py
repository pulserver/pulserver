"""A plugin whose design kills the worker process."""

import os

from pulserver.design import SequencePlugin, TypeInFloat
from pulserver.protocol import UIParam


def crash(system=None, *, te: float = 8e-3):
    os._exit(1)


class Crash(SequencePlugin):
    app = crash
    protocol = {
        UIParam.TE: TypeInFloat(
            "te",
            unit="ms",
            scale=1e-3,
            range_min=1.0,
            range_max=80.0,
        )
    }

    def evaluate(self, system, protocol):
        self.app(system, **protocol.arguments)
