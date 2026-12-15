"""The 2D gradient echo whose protocol is its echo time and its matrix."""

from pypulseqpp.sequences.sequence.gre2D_sequence import gre2d

from pulserver.design import SequencePlugin, TypeInFloat, TypeInInt
from pulserver.protocol import UIParam


class Gre2DRaw(SequencePlugin):
    app = gre2d
    protocol = {
        UIParam.TE: TypeInFloat(
            "te",
            unit="ms",
            scale=1e-3,
            range_min=1.0,
            range_max=80.0,
            range_incr=0.01,
        ),
        UIParam.NX: TypeInInt("n_x", range_min=32, range_max=512, range_incr=2),
        UIParam.NY: TypeInInt("n_y", range_min=32, range_max=512, range_incr=2),
    }
