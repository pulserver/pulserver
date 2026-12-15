"""A plugin whose design marks that it started, then does not return."""

import os
import time
from pathlib import Path

from pulserver.design import SequencePlugin, TypeInFloat
from pulserver.protocol import UIParam


def stall(system=None, *, te: float = 8e-3):
    Path(os.environ["PULSERVER_STALL_MARKER"]).touch()
    time.sleep(600)


class Stall(SequencePlugin):
    protocol = {
        UIParam.TE: TypeInFloat(
            "te",
            default=8.0,
            unit="ms",
            scale=1e-3,
            range_min=1.0,
            range_max=80.0,
        )
    }

    def evaluate(self, system, protocol):
        stall(system, **protocol.arguments)

    def generate(self, system, protocol):
        return stall(system, **protocol.arguments)
