"""A scanner sequence with one entry of every kind: a choice, a user entry and a configuration key."""

import pypulseqpp as pp

from pulserver.design import (
    Checkbox,
    Dropdown,
    DropdownFloat,
    Evaluation,
    SequencePlugin,
    TypeInFloat,
    TypeInInt,
)
from pulserver.protocol import (
    ConfigKey,
    ImagingMode,
    TEPreset,
    TRPreset,
    UIParam,
    UserKey,
)

SHORTEST_TE = 2.5e-3


def typed(
    system=None,
    *,
    te: float | None = 8e-3,
    tr: float | None = None,
    mode: str = "2d",
    n_repetitions: int = 4,
    fat_sat: bool = False,
    thickness: float = 5e-3,
):
    if te is not None and te < SHORTEST_TE:
        raise ValueError(
            f"the requested TE of {te * 1e3:.3f} ms is shorter than "
            f"{SHORTEST_TE * 1e3:.3f} ms"
        )
    te = SHORTEST_TE if te is None else te
    seq = pp.Sequence(system)
    seq.set_definition("TE", [te])
    for _ in range(n_repetitions):
        seq.add_block(pp.make_delay(te))
    return seq


class Typed(SequencePlugin):
    protocol = {
        UIParam.TE: DropdownFloat(
            "te",
            default=8.0,
            unit="ms",
            scale=1e-3,
            range_min=1.0,
            range_max=80.0,
            range_incr=0.1,
            presets={TEPreset.MINIMUM: None},
        ),
        UIParam.TR: DropdownFloat(
            "tr",
            default=TRPreset.MINIMUM,
            unit="ms",
            scale=1e-3,
            range_min=1.0,
            range_max=5000.0,
            presets={TRPreset.MINIMUM: None},
        ),
        UIParam.IMAGING_MODE: Dropdown("mode", ImagingMode, default=ImagingMode.TWO_D),
        UIParam.NX: TypeInInt("n_repetitions", default=4, range_min=1, range_max=64),
        UIParam.FAT_SAT: Checkbox("fat_sat", default=False),
        UserKey.USER0: TypeInFloat(
            "thickness",
            default=5.0,
            unit="mm",
            scale=1e-3,
            range_min=1.0,
            range_max=50.0,
            description="Thickness",
        ),
        ConfigKey.ENABLE_SAR_BURST_MODE: 1,
        UIParam.NEX: TypeInInt(range_min=1, range_max=16),
    }

    def evaluate(self, system, protocol):
        arguments = protocol.arguments
        te = typed(system, **arguments).definitions["TE"][0]
        return Evaluation(
            protocol.replace({UIParam.TE: te}), arguments["n_repetitions"] * te
        )

    def generate(self, system, protocol):
        return typed(system, **protocol.arguments)
