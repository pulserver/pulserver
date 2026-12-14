"""pypulseqpp's 3D fast spin echo bound to the scanner UI, its partitions counted by the number of slices."""

import functools

import pypulseqpp as pp
from pypulseqpp.sequences.sequence.fse3D_sequence import (
    fse3d,
)

from pulserver.design import (
    ChoiceParam,
    ConfigParam,
    Description,
    Evaluation,
    FloatParam,
    IntParam,
    SequencePlugin,
    StatedParam,
    TimeParam,
    option,
)
from pulserver.protocol import (
    ConfigKey,
    Excitation,
    ImagingMode,
    TEPreset,
    TRPreset,
    UIParam,
)
from pulserver.tools import (
    OPTIONS,
    OWN,
    achieved,
    arguments,
    bounding_train,
    check_centre_first,
    dummies,
    echo_train_layout,
    extremes,
    one_train,
    sar_burst,
    shortest_at_zero,
    slab,
    solved_train,
    user_entries,
    wave_entries,
    waved,
)

#: Order of the views in the trains: ``"radial"``, angular wedges read
#: centre-out at the TE echo; ``"shuffling"``, Poisson-disc views in random
#: order for a time-resolved reconstruction; or ``"busse_radial"``, Busse's
#: radial order, the centre of k-space at the first acquired echo of every
#: train, as a CUBE-like scan plays it. Indices are released: a new choice
#: goes last.
ORDERINGS = ("radial", "shuffling", "busse_radial")
ORDERING = option("ordering", "radial", choices=ORDERINGS, **OPTIONS["ordering"])

#: Wave-CAIPI: sinusoidal gradients on the phase- and partition-encoding axes
#: during each readout, the calibration region acquired first without them;
#: adds their amplitude and cycles as user entries.
WAVE = option("wave", False, **OPTIONS["wave"])


def on_host(app):
    """Return ``app`` designing its refocusing train with blochsim on the CPU.

    blochsim runs a problem above its work threshold on a CUDA device when
    one is present. The design runs on the scanner host, whose card may be
    one blochsim carries no kernels for ("no kernel image is available for
    execution on the device"), and a train the size of a clinical protocol
    crosses the threshold; on the CPU it is designed in seconds. A constant
    train, which an evaluation designs, imports no blochsim.
    """

    @functools.wraps(app)
    def designed(*args, **kwargs):
        if kwargs.get("flip_modulation") != "busse" or not kwargs.get(
            "busse_optimize", False
        ):
            return app(*args, **kwargs)
        from blochsim._execution import execution

        with execution("cpu"):
            return app(*args, **kwargs)

    return designed


class Fse3D(SequencePlugin):
    # The refocusing train is Busse's: prescribed pseudo-steady-state angles
    # from its minimum, centre and maximum angle, fitted with blochsim for a
    # narrow point-spread function. A shuffled scan resolves every echo, so
    # its train keeps the prescribed controls.
    app = functools.partial(
        on_host(sar_burst(shortest_at_zero(slab(fse3d), "esp"))),
        te=None,
        flip_modulation="busse",
        busse_optimize=ORDERING != "shuffling",
        ordering=ORDERING,
    )
    if ORDERING == "busse_radial":
        app = functools.partial(app, busse_centre_echo=0)
    protocol = {
        UIParam.IMAGING_MODE: StatedParam(ImagingMode.THREE_D),
        # Costed under the SAR burst limits, as a product 3D FSE asks to be.
        ConfigKey.ENABLE_SAR_BURST_MODE: ConfigParam(1),
        UIParam.EXCITATION: ChoiceParam(
            "excitation", Excitation, default=Excitation.SLAB
        ),
        UIParam.TE: TimeParam(
            "busse_effective_te",
            range_min=2000,
            range_max=500000,
            presets={TEPreset.MINIMUM: None},
        ),
        UIParam.TR: TimeParam(
            "tr",
            range_min=10000,
            range_max=10_000_000,
            presets={TRPreset.MINIMUM: None},
        ),
        UIParam.ETL: IntParam("etl", range_min=1, range_max=256),
        UIParam.BANDWIDTH: FloatParam(
            "readout_bandwidth_hz", unit="Hz", range_min=1e3, range_max=1e6
        ),
        UIParam.FOV: FloatParam(
            "fov_x", unit="mm", scale=1e-3, range_min=50.0, range_max=500.0
        ),
        UIParam.PHASE_FOV: FloatParam(
            "fov_y", unit="mm", scale=1e-3, range_min=50.0, range_max=500.0
        ),
        UIParam.NX: IntParam("n_x", range_min=32, range_max=512, range_incr=2),
        UIParam.NY: IntParam("n_y", range_min=32, range_max=512, range_incr=2),
        UIParam.NSLICES: IntParam("n_z", range_min=4, range_max=256),
        UIParam.SLICE_THICKNESS: FloatParam(
            "slice_thickness",
            unit="mm",
            scale=1e-3,
            range_min=0.1,
            range_max=20.0,
            range_incr=0.1,
        ),
        UIParam.RY: IntParam("ry", range_min=1, range_max=4),
        UIParam.RZ: IntParam("rz", range_min=1, range_max=4),
    }
    protocol |= {
        UIParam.FLIP: FloatParam(
            "busse_maximum_angle_deg",
            unit="deg",
            range_min=60.0,
            range_max=179.0,
            default=120.0,
        ),
        UIParam.user_name(OWN + 2): Description("Busse minimum flip"),
        UIParam.user_value(OWN + 2): FloatParam(
            "busse_minimum_angle_deg", unit="deg", range_min=1.0, range_max=90.0
        ),
        UIParam.user_name(OWN + 3): Description("Busse centre flip"),
        UIParam.user_value(OWN + 3): FloatParam(
            "busse_centre_angle_deg", unit="deg", range_min=2.0, range_max=178.0
        ),
        UIParam.user_name(OWN + 4): Description("Busse startup echoes"),
        UIParam.user_value(OWN + 4): IntParam(
            "busse_startup_echoes", range_min=0, range_max=32
        ),
        UIParam.user_name(OWN + 5): Description(
            "Busse centre acquired echo, -1 midpoint"
        ),
        UIParam.user_value(OWN + 5): IntParam(
            "busse_centre_echo", range_min=-1, range_max=255, automatic=-1
        ),
    }
    # User entry OWN + 6 is left free so that stored protocols keep their
    # indices.
    protocol |= {
        UIParam.user_name(OWN + 7): Description("Read-axis crusher cycles"),
        UIParam.user_value(OWN + 7): FloatParam(
            "crusher_cycles", range_min=0.0, range_max=8.0, default=0.5
        ),
    }

    if WAVE:
        protocol |= wave_entries()

    protocol |= user_entries(app, protocol)
    # Busse's maximum angle is bound to FLIP; the constant train's angle is
    # not a choice.
    protocol.pop(UIParam.user_name(8), None)
    protocol.pop(UIParam.user_value(8), None)

    def evaluate(self, system, protocol):
        # A TR is one echo train. The design of the centre and edge views
        # plays one train of the full length at a constant refocusing angle,
        # the Busse train's maximum, which bounds its RF; its echoes at the
        # edges of k-space play the largest phase encodes of the scan, so its
        # gradients bound the scan's. The RF of a train does not depend on
        # the view order. The Busse angles are solved for on the centre view
        # alone, once per train under a warm server, to state the effective
        # TE and the RMS angle the RF layout plays, and to refuse a
        # prescription no train realizes.
        a = arguments(self, protocol)
        check_centre_first(a)
        one = {"n_dummy": 0, "ordering": "radial"}
        centre = {"ry": a["n_y"], "rz": a["n_z"], "n_acs_y": 0, "n_acs_z": 0}
        # The angles depend on no TR: one solve serves every TR asked for.
        solved = (
            protocol.arguments | one | centre | {"busse_optimize": False, "tr": None}
        )
        one |= extremes(a, "y", "z") | bounding_train(a, a["busse_maximum_angle_deg"])
        train, representative = one_train(self.app, system, protocol.arguments | one, a)
        tr = train.duration()[0]
        calibrating, imaging = pp.count_cartesian_plane_sampling(
            (a["n_y"], a["n_z"]),
            (a["ry"], a["rz"]),
            (a["n_acs_y"], a["n_acs_z"]),
            caipi_shift=a["caipi_shift"],
            partial_fourier=(a["partial_fourier_y"], a["partial_fourier_z"]),
            elliptical=True,
            elliptical_acs=a["elliptical_acs"],
            sampling="poisson" if a["ordering"] == "shuffling" else "lattice",
            train_length=a["etl"],
        )
        # The views fill whole trains; dummies and, under the wave, the
        # wave-free trains of the calibration region play the same train.
        trains = -(-(calibrating + imaging) // a["etl"])
        references = -(-calibrating // a["etl"]) if waved(a) else 0
        found = solved_train(self.app, system, solved)
        values = achieved(self, train) | {UIParam.TE: found.te}
        return Evaluation(
            protocol.replace(values),
            (dummies(a, tr) + references + trains) * tr,
            sequence=representative,
            rf_layout=echo_train_layout(
                train, [a["etl"]], [tr], rms_deg=[found.rms_deg]
            ),
            echo_spacing=train.definitions["EchoSpacing"][0],
        )
