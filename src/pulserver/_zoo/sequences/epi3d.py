"""pypulseqpp's 3D gradient-echo EPI bound to the scanner UI, its partitions counted by the number of slices.

One shot, in play order: the slab excitation; the navigator lines, read
lobes without blips; the phase and partition prephasers; the echo train, each
line a read lobe with its blips; the rewinders; the wait to the next shot. One
shot of every shell makes one volume TR.
"""

import math

import numpy as np
import pypulseqpp as pp
from pypulseqpp import sequences
from pypulseqpp.sequences.sequence.epi3D_sequence import (
    CALIBRATION_FLIP_DEG,
    FAT_SHIFT_PPM,
    FIELD_PAIR_FAT_SATURATION,
    FIELD_PAIR_VOXEL,
    FLEET_DUMMY_SHOTS,
    HARD_PULSE_DURATION,
    MAX_GRAD,
    MAX_SLEW,
    NAVIGATOR_LINES,
    PULSE_DURATION,
    SPOILING_CYCLES,
    SPSP_SPATIAL_TIME_BW_PRODUCT,
    SPSP_TIMING_THICKNESS,
    TIME_BW_PRODUCT,
    Calibration,
    epi3d,
    fleet_lines,
    fleet_train,
    shell_bases,
    slab_margin,
    train_lines,
)

from pulserver.design import (
    DesignPeriod,
    Dropdown,
    DropdownFloat,
    Evaluation,
    GradLayout,
    GradRepetition,
    RfLayout,
    SequencePlugin,
    TypeInFloat,
    TypeInInt,
    design_period,
)
from pulserver.protocol import (
    Excitation,
    ImagingMode,
    TEPreset,
    TRPreset,
    UIParam,
    UserKey,
)
from pulserver.tools import (
    dummy_count,
    imaging_readout,
)

#: The calibration every scan opens with, by the value of the ``calibration``
#: option: ``"fleet"``, the default, segmented EPI with the imaging train's echo
#: spacing, a partition's shots in rapid succession, in each phase-encode
#: polarity, so the coil sensitivities are distorted as the images are; or
#: ``"gre"``, a gradient echo per view, undistorted.
CALIBRATIONS = tuple(choice.value for choice in Calibration)


class Epi3D(SequencePlugin):
    # Twofold readout oversampling keeps the ramp-sampled flat top within the
    # spacing of the readout field of view, so it can be resampled onto a grid.
    protocol = {
        UIParam.IMAGING_MODE: ImagingMode.THREE_D,
        # Water alone by default: fat, shifted many pixels along the phase
        # encode, stays out of the image without a fat saturation pulse.
        UIParam.EXCITATION: Dropdown("excitation", Excitation, default=Excitation.SPSP),
        UIParam.FLIP: TypeInFloat(
            "flip_angle_deg", default=20.0, unit="deg", range_min=1.0, range_max=90.0
        ),
        UIParam.TE: DropdownFloat(
            "te",
            unit="ms",
            scale=1e-3,
            range_min=1.0,
            range_max=200.0,
            presets={TEPreset.MINIMUM: None},
            default=TEPreset.MINIMUM,
        ),
        UIParam.TR: DropdownFloat(
            "tr",
            default=TRPreset.MINIMUM,
            unit="ms",
            scale=1e-3,
            range_min=10.0,
            range_max=60000.0,
            presets={TRPreset.MINIMUM: None},
        ),
        UIParam.BANDWIDTH: TypeInFloat(
            "readout_bandwidth_hz",
            default=500000.0,
            unit="Hz",
            range_min=1e3,
            range_max=2e6,
        ),
        UIParam.FOV: TypeInFloat(
            "fov_x",
            default=220.0,
            unit="mm",
            scale=1e-3,
            range_min=50.0,
            range_max=500.0,
        ),
        UIParam.PHASE_FOV: TypeInFloat(
            "fov_y",
            default=220.0,
            unit="mm",
            scale=1e-3,
            range_min=50.0,
            range_max=500.0,
        ),
        UIParam.NX: TypeInInt(
            "n_x", default=128, range_min=32, range_max=512, range_incr=2
        ),
        UIParam.NY: TypeInInt(
            "n_y", default=128, range_min=32, range_max=512, range_incr=2
        ),
        UIParam.NSLICES: TypeInInt("n_z", default=32, range_min=4, range_max=128),
        UIParam.SLICE_THICKNESS: TypeInFloat(
            "slice_thickness",
            default=3.0,
            unit="mm",
            scale=1e-3,
            range_min=0.1,
            range_max=20.0,
            range_incr=0.1,
        ),
        UIParam.NUM_FRAMES: TypeInInt(
            "n_frames", default=1, range_min=1, range_max=1000
        ),
        UIParam.NUM_SHOTS: TypeInInt("n_shots", default=1, range_min=1, range_max=16),
        UIParam.RY: TypeInInt("ry", default=1, range_min=1, range_max=4),
        UIParam.RZ: TypeInInt("rz", default=1, range_min=1, range_max=4),
        UserKey.USER13: TypeInFloat(
            "slab_oversampling",
            default=0.0,
            range_min=0.0,
            range_max=4.0,
            range_incr=0.01,
            description="Slab oversampling, 0 to the slab profile's stopband",
        ),
        UserKey.USER0: TypeInInt(
            "n_dummy",
            default=-1,
            range_min=-1,
            range_max=4096,
            automatic=-1,
            description="Dummy scans, -1 until steady state",
        ),
        UserKey.USER2: TypeInFloat(
            "partial_fourier_y",
            default=1.0,
            range_min=0.75,
            range_max=1.0,
            range_incr=0.01,
            description="Partial Fourier y",
        ),
        UserKey.USER3: TypeInFloat(
            "partial_fourier_z",
            default=1.0,
            range_min=0.75,
            range_max=1.0,
            range_incr=0.01,
            description="Partial Fourier z",
        ),
        UserKey.USER4: TypeInInt(
            "n_acs_y", default=32, range_min=0, range_max=128, description="ACS lines y"
        ),
        UserKey.USER5: TypeInInt(
            "n_acs_z", default=32, range_min=0, range_max=128, description="ACS lines z"
        ),
        UserKey.USER6: TypeInFloat(
            "readout_oversampling",
            default=2.0,
            range_min=1.0,
            range_max=4.0,
            range_incr=0.1,
            description="Readout oversampling",
        ),
        UserKey.USER35: TypeInInt(
            "volume_output",
            range_min=0,
            range_max=1,
            default=0,
            description="TTL output per volume: 0 off, 1 on",
        ),
        UserKey.USER12: TypeInInt(
            "calibration",
            range_min=0,
            range_max=len(CALIBRATIONS) - 1,
            default=CALIBRATIONS.index("fleet"),
            reload=True,
            description="Calibration: 0 fleet, 1 gre",
        ),
        # The odd/even phase correction: on, navigator lines at the start of
        # every shot, which also give each shot of a segmented slab its own
        # phase and lengthen the minimum TE; off, a blip-free reference train
        # in the last dummy shot, the imaging train's own with every phase and
        # partition encode at zero, which the reconstruction fits echo by echo.
        UserKey.USER36: TypeInInt(
            "navigator",
            range_min=0,
            range_max=1,
            default=1,
            reload=True,
            description="Navigator: 0 off, 1 on",
        ),
        UIParam.NEX: TypeInInt(range_min=1, range_max=16),
    }

    def generate(self, system, protocol):
        args = protocol.arguments
        args["calibration"] = CALIBRATIONS[self.options["calibration"]]
        if self.options["navigator"]:
            args["phase_reference"] = False
            args["navigator_lines"] = NAVIGATOR_LINES
        else:
            args["phase_reference"] = True
            args["navigator_lines"] = 0
        args = _stretched_pair(system, args)
        args["fov_z"] = args["n_z"] * args.pop("slice_thickness")
        if args["slab_oversampling"] == 0:
            args["slab_oversampling"] = None
        designed = epi3d(system, **args)
        # Noise prescan: readouts with the RF off at the dwell of the main
        # readout, which the reconstruction whitens the channels with.
        n_samples, dwell = imaging_readout(designed[-1])
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        return [noise, *designed]

    def evaluate(self, system, protocol):
        # A TR is a volume: one shot of every shell, each an excitation, the
        # navigator lines when asked and a train. The shot is built from the
        # modules the function builds it from, at its prescription, and the
        # shots the scan plays, prescans included, are counted from the
        # function's own rules; no sequence of the chain is designed.
        args = protocol.arguments
        args["calibration"] = CALIBRATIONS[self.options["calibration"]]
        if self.options["navigator"]:
            args["phase_reference"] = False
            args["navigator_lines"] = NAVIGATOR_LINES
        else:
            args["phase_reference"] = True
            args["navigator_lines"] = 0
        args = _stretched_pair(system, args)
        # The function excites the prescribed slab and encodes a margin of
        # partitions beyond it, by default up to the excitation's stopband.
        planes = args["n_z"]
        prescribed = args["n_z"] * args.pop("slice_thickness")
        args["slab_thickness"] = prescribed
        given = system
        system = pp.cap_system(system, max_grad=MAX_GRAD, max_slew=MAX_SLEW)
        raster = system.block_duration_raster
        exc = sequences.make_excitation(
            system,
            args["excitation"],
            args["flip_angle_deg"],
            args["slab_thickness"],
            duration_s=PULSE_DURATION,
            time_bw_product=TIME_BW_PRODUCT,
            spatial_time_bw_product=SPSP_SPATIAL_TIME_BW_PRODUCT,
            spsp_timing_thickness_m=SPSP_TIMING_THICKNESS,
            hard_duration_s=HARD_PULSE_DURATION,
            fat_shift_ppm=FAT_SHIFT_PPM,
        )
        if not args["slab_oversampling"]:
            args["slab_oversampling"] = float(getattr(exc, "stopband_edge", 1.0))
        if args["slab_oversampling"] < 1:
            raise ValueError(
                f"slab_oversampling must be at least 1, got {args['slab_oversampling']}"
            )
        margin = slab_margin(args["n_z"], args["slab_oversampling"])
        args["fov_z"] = prescribed * (args["n_z"] + 2 * margin) / args["n_z"]
        args["n_z"] += 2 * margin
        shells, epi = _train(
            system,
            args,
            exc,
            args["partial_fourier_y"],
            args["partial_fourier_z"],
            args["te"],
        )
        volume, shot = _timing(args, shells, epi, raster, "")
        tr = volume * shot
        # The shortest shot with every encode at the edge of k-space: its
        # gradients bound every shot's.
        edge = _edge_shot(system, epi, raster)
        # The time series, and the reference volume with the phase encode
        # reversed that follows a calibration without FLEET's two
        # polarities, each play their dummies first: whole volumes in a
        # series, shots otherwise.
        dummy = _dummy_shots(args, shot, args["n_frames"], volume)
        duration = (dummy + args["n_frames"] * volume) * shot
        excitation = pp.Sequence(system)
        excitation.add_block(exc.rf, *_selection(exc))
        excitation.set_definition(key="TR", value=tr)
        calibration, calibrating, period, repeats = _calibration(system, args, exc, epi)
        if not (args["calibration"] == "fleet" and repeats):
            duration += (dummy + volume) * shot
        if repeats:
            duration += repeats * period
        # A TR plays the shots of a volume, each closed by its own wait,
        # stated at the shortest shot.
        grad = [GradRepetition.from_sequence(edge, "main", tr, groups=volume)]
        # The field pair, forward and reversed, each images the whole slab
        # once after its dummies, fully sampled at its own matrix and shots,
        # at its shortest echo time and TR unless prescribed; its shots, as
        # the scan's, each close with their own wait.
        # The pair repeats at a period of its own, stated as prescribed, which
        # a scanner lengthens where it is over a limit; no layout of the TR
        # states it.
        periods = ()
        own_tr = protocol.arguments.get("field_pair_tr")
        # File 0 of the generated chain is the noise prescan.
        first_file = (
            3 if args["calibration"] == "gre" and calibration is not None else 2
        )
        files = (first_file, first_file + 1)
        if args.get("field_pair", True) and args.get("field_pair_spin_echo", True):
            each, pair_tr, pair_grad = _spin_echo_pair(
                given, args, planes, prescribed, own_tr
            )
            duration += 2 * each
            periods = (DesignPeriod("field_pair", files, pair_tr),)
            grad.append(pair_grad)
        elif args.get("field_pair", True):
            pair = _field_pair(args, planes, prescribed)
            pair_shells, pair_epi = _train(system, pair, exc, 1.0, 1.0, pair["te"])
            count, each = _timing(
                pair, pair_shells, pair_epi, raster, "the field pair: "
            )
            played = _dummy_shots(pair, each, 1, count) + count
            duration += 2 * played * each
            pair_period = own_tr
            if own_tr is None:
                pair_period = count * (pair_epi.duration + raster)
            periods = (DesignPeriod("field_pair", files, pair_period),)
            grad.append(
                GradRepetition.from_sequence(
                    _edge_shot(system, pair_epi, raster),
                    "field_pair",
                    count * each,
                    groups=count,
                )
            )
        if repeats and calibration is not None:
            # The calibration as it plays, each shot one repetition, stated
            # at its shortest.
            stated = GradRepetition.from_sequence(
                calibration, "calibration", period, duration=period
            )
            if stated is None:
                # Its shots are not each one repetition, as where a reversed
                # shot leaves line 0 unsampled: one shot built from its
                # modules at the edge of k-space bounds them.
                stated = GradRepetition.from_sequence(
                    calibrating(), "calibration", period
                )
            grad.append(stated)
        # The noise prescan plays first.
        n_samples, dwell = imaging_readout(edge)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        duration += noise.duration()[0]

        values = {
            UIParam.TE: epi.echo_time,
            UIParam.TR: tr,
            UIParam.BANDWIDTH: 1.0 / epi.adc.dwell,
        }
        return Evaluation(
            protocol.replace(values),
            duration,
            info=_bandwidth_note(
                system,
                args["readout_bandwidth_hz"],
                int(epi.adc.num_samples),
                float(epi.adc.dwell),
            ),
            rf_layout=RfLayout.from_sequence(excitation, copies=volume),
            grad_layout=GradLayout.from_repetitions(grad),
            echo_spacing=epi.esp,
            pixel_bandwidth=1.0 / (int(epi.adc.num_samples) * float(epi.adc.dwell)),
            frame_time=tr if args["n_frames"] > 1 else None,
            periods=periods,
        )


def _spin_echo_pair(
    system: pp.Opts,
    args: dict,
    planes: int,
    prescribed: float,
    own: float | None = None,
):
    """Return the duration (s) of one volume of the spin-echo field pair as the function plays it, its TR (s) at ``own`` (``None`` its shortest) and its gradient repetition.

    The pair is ``epi2D_sequence``'s spin-echo field pair over the slab,
    contiguous slices of ``prescribed / n_slices``; one slice designed alone
    holds a shot of it, and the volume is counted from it by that function's
    rules: a cycle plays one shot of every slice of a packet, its dummy
    cycles first, settled at 90 degrees.
    """
    n_x = _pair_matrix(args["n_x"], args["fov_x"], args.get("field_pair_n_x"))
    n_y = _pair_matrix(args["n_y"], args["fov_y"], args.get("field_pair_n_y"))
    n_slices = _pair_matrix(planes, prescribed, args.get("field_pair_n_z"))
    shots = args.get("field_pair_shots") or args["ry"] * args["n_shots"]
    tr = args.get("field_pair_tr")
    chain = sequences.epi2D_sequence(
        system,
        fov_x=args["fov_x"],
        fov_y=args["fov_y"],
        n_x=n_x,
        n_y=n_y,
        n_slices=1,
        slice_thickness=prescribed / n_slices,
        n_shots=shots,
        readout_bandwidth_hz=args["readout_bandwidth_hz"],
        readout_oversampling=args["readout_oversampling"],
        n_dummy=0,
        field_pair_n_x=n_x,
        field_pair_n_y=n_y,
        field_pair_spin_echo=True,
        fat_saturation=FIELD_PAIR_FAT_SATURATION,
        calibration="gre",
        sbref=False,
    )
    (one,) = [s for s in chain if str(s.definitions["Name"]).endswith("_forward")]
    raster = one.system.block_duration_raster
    shot = one.definitions["TR"][0] / shots
    cycle = None if tr is None else tr / shots
    per_packet = n_slices if cycle is None else max(1, int(cycle / shot + 1e-9))
    sizes = []
    for packet in pp.make_slice_packets(n_slices, per_packet):
        sizes.append(len(packet))
    packet_tr = max(sizes) * shot if cycle is None else cycle
    cycles = []
    for size in sizes:
        wait = pp.round_to_raster(packet_tr - size * shot, raster)
        cycles.append(pp.round_to_raster(size * shot + wait, raster))
    dummy = args.get("field_pair_dummies")
    settling = {"n_dummy": args["n_dummy"] if dummy is None else dummy}
    settling["flip_angle_deg"] = 90.0
    played = dummy_count(settling, cycle or max(cycles)) + shots
    duration = played * sum(cycles)
    grad = None
    if _repetitions(one) == _excitations(one):
        grad = GradRepetition.from_sequence(
            one, "field_pair", shots * max(cycles), copies=max(sizes), groups=shots
        )
    if own is None:
        # Without a TR one packet holds every slice, played back to back.
        shortest_cycle = max(cycles)
        if tr is not None:
            shortest_cycle = pp.round_to_raster(n_slices * shot, raster)
        own = shots * shortest_cycle
    return duration, own, grad


def _field_pair(args: dict, planes: int, prescribed: float) -> dict:
    """Return the arguments of the field pair of a scan of arguments ``args`` whose slab is ``planes`` partitions over ``prescribed`` (m), as the function designs it."""
    n_z = _pair_matrix(planes, prescribed, args.get("field_pair_n_z"))
    edge = slab_margin(n_z, args["slab_oversampling"])
    pair = {
        **args,
        "n_x": _pair_matrix(args["n_x"], args["fov_x"], args.get("field_pair_n_x")),
        "n_y": _pair_matrix(args["n_y"], args["fov_y"], args.get("field_pair_n_y")),
        "n_z": n_z + 2 * edge,
        "fov_z": prescribed * (n_z + 2 * edge) / n_z,
        "ry": args.get("field_pair_ry") or 1,
        "rz": args.get("field_pair_rz") or 1,
        "n_shots": args.get("field_pair_shots") or args["ry"] * args["n_shots"],
        "partial_fourier_y": 1.0,
        "partial_fourier_z": 1.0,
        "te": args.get("field_pair_te"),
        "tr": args.get("field_pair_tr"),
        "n_frames": 1,
    }
    if args.get("field_pair_dummies") is not None:
        pair["n_dummy"] = args["field_pair_dummies"]
    return pair


def _selection(excitation) -> list:
    """Return the selection gradient of ``excitation`` as a list, empty for a hard pulse."""
    gradient = getattr(excitation, "gz", None)
    if gradient is None:
        return []
    return [gradient]


def _train(system: pp.Opts, args: dict, exc, partial_y: float, partial_z: float, te):
    """Return the shells and the first train of a volume, at echo time ``te`` (s); every shot's train lasts as long."""
    n_y, n_z, ry, rz, n_shots = (
        args["n_y"],
        args["n_z"],
        args["ry"],
        args["rz"],
        args["n_shots"],
    )
    start, etl = train_lines(n_y, ry, n_shots, partial_y)
    shells = shell_bases(n_z, rz, partial_z)
    lines = start + np.arange(etl) * n_shots * ry
    lattice = n_z // 2 + pp.calc_caipi_shift(ry, rz) * ((lines - n_y // 2) // ry)
    steps = np.arange(etl) * n_shots * ry
    offsets = (lattice - shells[0]) % rz
    return shells, sequences.EpiReadout3D(
        system,
        exc.rf,
        *_selection(exc),
        order=np.column_stack((steps, offsets)),
        te=te,
        te_line=(n_y // 2 - start) // ry / n_shots,
        navigator_lines=args["navigator_lines"],
        echo_shifts=n_shots,
        fov=(args["fov_x"], args["fov_y"], args["fov_z"]),
        matrix=(args["n_x"], n_y, n_z),
        oversampling=args["readout_oversampling"],
        readout_bandwidth_hz=args["readout_bandwidth_hz"],
        spoiling_cycles=SPOILING_CYCLES,
        labels=("LIN", "PAR"),
    )


def _timing(args: dict, shells, module, raster: float, what: str) -> tuple[int, float]:
    """Return the shots of a volume of ``module`` and the duration (s) of each at the TR.

    Raises
    ------
    ValueError
        If the TR cannot hold the shots, the message opening with ``what``.
    """
    count = args["n_shots"] * len(shells)
    shortest = module.duration + raster
    pad = raster
    if args["tr"] is not None:
        per_shot = args["tr"] / count
        if per_shot < shortest - 1e-9:
            raise ValueError(
                f"{what}the requested TR of {args['tr'] * 1e3:.3f} ms is "
                f"shorter than the {count * shortest * 1e3:.3f} ms the "
                f"{count} shots of a volume take"
            )
        pad += pp.round_to_raster(per_shot - shortest, raster)
    return count, shortest - raster + pad


def _dummy_shots(args: dict, shot: float, frames: int, volume: int) -> int:
    """Return the dummy shots the function plays before ``frames`` volumes of ``volume`` shots, each ``shot`` (s) long: whole volumes in a series, shots otherwise."""
    n_dummy = args["n_dummy"]
    if n_dummy is None:
        # Every shot excites the slab.
        excitations = dummy_count(args, shot)
        n_dummy = math.ceil(excitations / volume) if frames > 1 else excitations
    played = n_dummy * (volume if frames > 1 else 1)
    if args["phase_reference"]:
        # The reference plays in the last dummy shot, so there is one.
        played = max(played, 1)
    return played


def _calibration(system: pp.Opts, args: dict, exc, epi):
    """Return the calibration of a scan, as far as its evaluation reads it.

    Every scan is preceded by its calibration over the central rectangle of
    the phase and partition encodes: a gradient echo per view, or FLEET's
    interleaved EPI shots per partition, each partition once in each
    phase-encode polarity, made from the modules the function makes it from,
    the excitation's waveform at ``CALIBRATION_FLIP_DEG``.

    Returns
    -------
    calibration : pypulseqpp.Sequence or None
        The calibration over its first and last partitions, which play the
        largest partition encodes and so its heaviest shot; ``None`` where
        it plays none.
    calibrating : callable
        Builds one shot of the calibration made with the excitation's own
        pulse, its encodes unscaled: at the edge of k-space, so its gradients
        bound every shot's.
    period : float
        The duration of one shot, or one view, in seconds.
    repeats : int
        The shots, or views, the calibration plays.
    """
    raster = system.block_duration_raster
    n_y, n_z = args["n_y"], args["n_z"]
    fov = (args["fov_x"], args["fov_y"], args["fov_z"])
    matrix = (args["n_x"], n_y, n_z)
    common = {
        "fov": fov,
        "matrix": matrix,
        "oversampling": args["readout_oversampling"],
        "readout_bandwidth_hz": args["readout_bandwidth_hz"],
        "spoiling_cycles": SPOILING_CYCLES,
        "labels": ("LIN", "PAR"),
    }
    acs_shots = args["n_shots"] * args["ry"]
    low = n_z // 2 - args["n_acs_z"] // 2
    partitions = list(range(max(low, 0), min(low + args["n_acs_z"], n_z)))
    if args["calibration"] == "fleet":
        lines = fleet_lines(n_y, args["n_acs_y"], acs_shots)
    else:
        low = n_y // 2 - args["n_acs_y"] // 2
        lines = range(max(low, 0), min(low + args["n_acs_y"], n_y))
    selection = _selection(exc)

    def calibrating() -> pp.Sequence:
        if args["calibration"] == "fleet":
            acs = fleet_train(
                system,
                exc.rf,
                getattr(exc, "gz", None),
                epi,
                lines,
                acs_shots,
                navigator_lines=args["navigator_lines"],
                **common,
            )
            return _edge_shot(system, acs, raster)
        readout = sequences.LineReadout3D(system, exc.rf, *selection, **common)
        return _edge_shot(system, readout, 0.0)

    if not (lines and partitions):
        return None, calibrating, 0.0, 0
    held = getattr(exc, "pulse_duration", None)
    weak = sequences.make_excitation(
        system,
        args["excitation"],
        CALIBRATION_FLIP_DEG,
        args["slab_thickness"],
        duration_s=held or PULSE_DURATION,
        time_bw_product=TIME_BW_PRODUCT,
        spatial_time_bw_product=SPSP_SPATIAL_TIME_BW_PRODUCT,
        spsp_timing_thickness_m=SPSP_TIMING_THICKNESS,
        hard_duration_s=held or HARD_PULSE_DURATION,
        fat_shift_ppm=FAT_SHIFT_PPM,
    )
    weak_gz = getattr(weak, "gz", None)
    seq = pp.Sequence(system)
    extremes = sorted({partitions[0], partitions[-1]})
    if args["calibration"] == "fleet":
        acs = fleet_train(
            system,
            weak.rf,
            weak_gz,
            epi,
            lines,
            acs_shots,
            navigator_lines=args["navigator_lines"],
            **common,
        )
        starts = list(lines[:acs_shots])
        for dummy in range(FLEET_DUMMY_SHOTS):
            reference = args["phase_reference"] and dummy == FLEET_DUMMY_SHOTS - 1
            _shot(seq, acs, args, starts[0], n_z // 2, 0, raster, reference=reference)
        for partition in extremes:
            for shot, line in enumerate(starts):
                _shot(seq, acs, args, line, partition, shot, raster, acquire=True)
        repeats = FLEET_DUMMY_SHOTS + acs_shots * len(partitions)
        return seq, calibrating, acs.duration + raster, repeats
    weak_selection = _selection(weak)
    gre = sequences.LineReadout3D(system, weak.rf, *weak_selection, **common)
    wait_te = getattr(gre, "wait_te", None)
    wait_tr = getattr(gre, "wait_tr", None)
    for line in lines:
        for partition in extremes:
            ky = (line - n_y // 2) / (n_y / 2)
            kz = (partition - n_z // 2) / (n_z / 2)
            seq.add_block(gre.rf, *weak_selection)
            if wait_te is not None:
                seq.add_block(wait_te)
            seq.add_block(
                gre.gx_pre, pp.scale_grad(gre.gy_pre, ky), pp.scale_grad(gre.gz_pre, kz)
            )
            seq.add_block(gre.gx, gre.adc)
            seq.add_block(
                gre.gx_spoil,
                pp.scale_grad(gre.gy_rew, ky),
                pp.scale_grad(gre.gz_rew, kz),
            )
            if wait_tr is not None:
                seq.add_block(wait_tr)
    return seq, calibrating, gre.duration, len(lines) * len(partitions)


def _shot(
    seq: pp.Sequence,
    train,
    args: dict,
    line: int,
    partition: int,
    shot: int,
    pad: float,
    acquire: bool = False,
    reversed_encode: bool = False,
    reference: bool = False,
) -> None:
    """Add the blocks of one shot of ``train`` from ``(line, partition)`` as the function plays it, its labels left out.

    ``shot`` sets the echo shift. ``reversed_encode`` negates every line
    encode, and the mirror of line 0 is played unsampled; ``reference``
    scales every phase- and partition-encode event to zero and samples the
    train lines alone.
    """
    n_y, n_z = args["n_y"], args["n_z"]
    ky = (-1.0 if reversed_encode else 1.0) * (line - n_y // 2) / (n_y / 2)
    kz = (partition - n_z // 2) / (n_z / 2)
    swap = {
        id(train.gy_pre): pp.scale_grad(train.gy_pre, ky),
        id(train.gy_rew): pp.scale_grad(train.gy_rew, ky),
        id(train.gz_pre): pp.scale_grad(train.gz_pre, kz),
        id(train.gz_rew): pp.scale_grad(train.gz_rew, kz),
    }
    if reversed_encode:
        for blip in train.gy_blips:
            if blip is not None:
                swap[id(blip)] = pp.scale_grad(blip, -1.0)
    if reference:
        encodes = [train.gy_pre, train.gy_rew, train.gz_pre, train.gz_rew]
        encodes += [*train.gy_blips, *train.gz_blips]
        for event in encodes:
            if event is not None:
                swap[id(event)] = pp.scale_grad(event, 0.0)
    lines = line + train.order[:, 0]
    step = shot * train.echo_shift_step
    wait_shift = getattr(train, "wait_shift", None)
    if wait_shift is not None:
        swap[id(wait_shift)] = pp.make_delay(wait_shift.delay + step)
    wait_tr = getattr(train, "wait_tr", None)
    closing = pad + (0.0 if wait_tr is None else wait_tr.delay) - step
    navigator = {id(event) for event in getattr(train, "gx_navigator", ())}
    readouts = {id(event) for event in train.gx}
    read = 0
    for block in train.blocks:
        head = block[0]
        if head is wait_tr:
            continue
        reading = id(head) in readouts and id(head) not in navigator
        sampled = (acquire or (reference and reading)) and not (
            reversed_encode and reading and lines[read] == 0
        )
        read += reading
        events = []
        for event in block:
            if sampled or event.type != "adc":
                events.append(swap.get(id(event), event))
        seq.add_block(*events)
    seq.add_block(pp.make_delay(closing))


def _edge_shot(system: pp.Opts, module, pad: float) -> pp.Sequence:
    """Return one shot of ``module`` closed ``pad`` (s) after it, its encodes unscaled: at the edge of k-space, so its gradients bound every shot's."""
    seq = pp.Sequence(system)
    wait_tr = getattr(module, "wait_tr", None)
    for block in module.blocks:
        if block[0] is not wait_tr:
            seq.add_block(*block)
    closing = pad + (0.0 if wait_tr is None else wait_tr.delay)
    if closing > 0:
        seq.add_block(pp.make_delay(closing))
    return seq


def _bandwidth_note(system, requested_hz, samples, dwell):
    """Return why an EPI line samples at ``1 / dwell`` rather than the ``requested_hz`` asked; empty where it samples at it.

    The dwell is a multiple of ``system.adc_raster_time``: the one nearest
    the request, unless the read gradient cannot sweep a ramp-sampled line in
    the time ``samples`` take at that dwell under the design's gradient
    limits, which then set it.
    """
    achieved = 1.0 / dwell
    if abs(achieved - requested_hz) <= 1e-6 * requested_hz:
        return ""
    raster = system.adc_raster_time
    nearest = max(1, round(1.0 / (requested_hz * raster))) * raster
    if dwell > nearest * (1 + 1e-9):
        why = (
            "under the design's gradient limits a ramp-sampled line needs longer "
            f"than the {1e3 * samples * nearest:.3f} ms its {samples} "
            f"samples take at {1e-3 / nearest:.0f} kHz, and the sampling interval "
            f"steps by the {1e6 * raster:g} us ADC raster"
        )
    else:
        why = (
            f"the sampling interval is a multiple of the {1e6 * raster:g} us ADC raster"
        )
    return (
        f"bandwidth {1e-3 * achieved:.0f} kHz, not {1e-3 * requested_hz:.0f} kHz: {why}"
    )


def _repetitions(sequence) -> int:
    """Return how many repetitions ``sequence`` plays."""
    return math.ceil(sequence.num_blocks / sequence.repetition()[0])


def _excitations(sequence):
    """Return the excitation pulses ``sequence`` plays."""
    instances = sequence.rf_instances()
    count = 0
    for number in instances.definition:
        if instances.definitions[number].use == "excitation":
            count += 1
    return count


def _stretched_pair(system, given):
    """Return the arguments with the field pair at no shorter a TR than a scanner asked back for ``field_pair``."""
    asked = design_period(system, "field_pair")
    if asked is None:
        return dict(given)
    arguments_ = dict(given)
    arguments_["field_pair_tr"] = max(asked, given.get("field_pair_tr") or 0.0)
    return arguments_


def _pair_matrix(n: int, fov: float, prescribed: int | None) -> int:
    """Return the field pair's matrix along one axis, as the function designs it: ``prescribed``, or the even size nearest ``FIELD_PAIR_VOXEL`` over ``fov``, at most the scan's ``n``."""
    if prescribed is not None:
        return int(prescribed)
    return min(n, max(2 * round(fov / FIELD_PAIR_VOXEL / 2), 2))
