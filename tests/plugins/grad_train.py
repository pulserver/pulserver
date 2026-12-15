"""Readouts after a calibration at its own period, stating their gradient layout."""

import pypulseqpp as pp

from pulserver.design import (
    DropdownFloat,
    Evaluation,
    GradLayout,
    GradRepetition,
    SequencePlugin,
    TypeInInt,
)
from pulserver.protocol import TRPreset, UIParam

#: The shortest period of a readout: a 1.4 ms trapezoid and a 0.1 ms wait.
SHORTEST = 1.5e-3


def _readouts(system, count, amplitude, period, name):
    """``count`` trapezoids of ``amplitude`` Hz/m, one every ``period`` s, ``SHORTEST`` at least."""
    gx = pp.make_trapezoid(
        "x", amplitude=amplitude, flat_time=1e-3, rise_time=2e-4, system=system
    )
    period = max(SHORTEST, period or 0.0)
    seq = pp.Sequence(system)
    for _ in range(count):
        seq.add_block(gx)
        seq.add_block(pp.make_delay(pp.ceil_to_raster(period - 1.4e-3, 1e-5)))
    seq.set_definition(key="Name", value=name)
    seq.set_definition(key="TR", value=float(seq.duration()[0]) / count)
    return seq


def chain(system, tr=None, lines=4):
    """A calibration of three strong readouts at their shortest, then ``lines`` weaker ones at ``tr``."""
    if tr is not None and tr < SHORTEST:
        raise ValueError(f"the TR {tr} s is shorter than a readout")
    calibration = _readouts(system, 3, 4e5, None, "grad_train_calibration")
    main = _readouts(system, lines, 2e5, tr, "grad_train")
    return [calibration, main]


class GradTrain(SequencePlugin):
    protocol = {
        UIParam.TR: DropdownFloat(
            "tr",
            default=TRPreset.MINIMUM,
            unit="ms",
            scale=1e-3,
            range_min=1.0,
            range_max=1000.0,
            presets={TRPreset.MINIMUM: None},
        ),
        UIParam.ETL: TypeInInt("lines", default=4, range_min=1, range_max=64),
    }

    def evaluate(self, system, protocol):
        calibration, main = chain(system, **protocol.arguments)
        tr = main.definitions["TR"][0]
        layout = GradLayout(
            (
                GradRepetition.from_sequence(main, "main", period=tr),
                GradRepetition.from_sequence(
                    calibration, "calibration", period=calibration.definitions["TR"][0]
                ),
            )
        )
        duration = calibration.duration()[0] + main.duration()[0]
        return Evaluation(
            protocol.replace({UIParam.TR: tr}), duration, grad_layout=layout
        )

    def generate(self, system, protocol):
        return chain(system, **protocol.arguments)
