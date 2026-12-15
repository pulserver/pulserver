"""An echo train that states its RF layout: one excitation and its refocusing pulses."""

import numpy as np
import pypulseqpp as pp

from pulserver.design import (
    Evaluation,
    RfLayout,
    SequencePlugin,
    TypeInFloat,
    TypeInInt,
)
from pulserver.protocol import UIParam, UserKey


def echo_train(system, flip=90.0, refocusing=150.0, echoes=8):
    seq = pp.Sequence(system)
    seq.add_block(
        pp.make_block_pulse(
            np.deg2rad(flip), duration=1e-3, system=system, use="excitation"
        )
    )
    refocus = pp.make_block_pulse(
        np.deg2rad(refocusing), duration=1e-3, system=system, use="refocusing"
    )
    gap = pp.make_delay(4e-3)
    seq.add_block(pp.make_delay(2e-3))
    for _ in range(echoes):
        seq.add_block(refocus)
        seq.add_block(gap)
    return seq


class RfTrain(SequencePlugin):
    protocol = {
        UIParam.FLIP: TypeInFloat(
            "flip", default=90.0, unit="deg", range_min=0.0, range_max=180.0
        ),
        UserKey.USER0: TypeInFloat(
            "refocusing",
            default=150.0,
            unit="deg",
            range_min=0.0,
            range_max=180.0,
            description="Refocusing angle",
        ),
        UIParam.ETL: TypeInInt("echoes", default=8, range_min=1, range_max=64),
    }

    def evaluate(self, system, protocol):
        seq = echo_train(system, **protocol.arguments)
        return Evaluation(
            protocol, seq.duration()[0], rf_layout=RfLayout.from_sequence(seq)
        )

    def generate(self, system, protocol):
        return echo_train(system, **protocol.arguments)
