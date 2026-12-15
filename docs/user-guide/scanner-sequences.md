# Writing a scanner sequence

A scanner sequence is a plugin file, `<name>.py` in a `--plugins` directory,
defining one {class}`~pulserver.design.SequencePlugin` subclass that binds a
sequence function to the scanner protocol:

```python
# sequences/gre.py
from pypulseqpp.sequences.sequence.gre2D_sequence import gre2d
from pulserver.design import SequencePlugin


class Gre(SequencePlugin):
    app = gre2d
```

The interpreter names it `--plugin gre`. Without `protocol`, the protocol is
the sequence function's defaults. A PyPulseq script becomes a sequence function
by taking the scanner limits and its parameters as arguments and returning its
sequence
([from a PyPulseq script](https://pulserver.github.io/pypulseqpp/latest/user-guide/from-pypulseq.html)).

## Protocol entries

`protocol` maps the parameters of the interpreter's table, the members of
`ProtocolKey`, to entries;
{class}`~pulserver.protocol.UIParam` collects those of the UI controls. A plain
string naming a parameter is stored as its member, and a name outside the
table is refused when the class is defined. Each entry names the keyword
argument of the sequence function it sets.

```pycon
>>> from pypulseqpp.sequences.sequence.gre2D_sequence import gre2d
>>> from pulserver.design import (AveragesParam, FloatParam, IntParam, SequencePlugin,
...                               TEPreset, TimeParam, TRPreset, UIParam)
>>> class Gre2D(SequencePlugin):
...     app = gre2d
...     protocol = {
...         UIParam.TE: TimeParam("te", range_min=1000, range_max=80000, range_incr=10,
...                         presets={TEPreset.MINIMUM: None}),
...         UIParam.TR: TimeParam("tr", range_min=1000, range_max=5_000_000,
...                         presets={TRPreset.MINIMUM: None}),
...         UIParam.FOV: FloatParam("fov_x", unit="mm", scale=1e-3,
...                           range_min=50.0, range_max=500.0),
...         UIParam.NX: IntParam("n_x", range_min=32, range_max=512, range_incr=2),
...         UIParam.NEX: AveragesParam(),
...     }

```

| Entry | UI | Argument |
| --- | --- | --- |
| {class}`~pulserver.design.TimeParam` | integer µs, with presets | s |
| {class}`~pulserver.design.FloatParam` | the argument divided by `scale`, in `unit` | as the sequence function takes it |
| {class}`~pulserver.design.IntParam` | integer | integer |
| {class}`~pulserver.design.BoolParam` | checkbox | boolean |
| {class}`~pulserver.design.ChoiceParam` | dropdown | the chosen member of a `StrEnum` |
| {class}`~pulserver.design.ConfigParam` | not shown | none; a value declared to the interpreter |
| {class}`~pulserver.design.Description` | read-only text | none |
| `OptionParam` | integer, the index of the option's choice ({ref}`plugin-options`) | none; {func}`~pulserver.design.option` declares it |

The options of the four string-list parameters are
{class}`~pulserver.protocol.SequenceType`,
{class}`~pulserver.protocol.ImagingMode`,
{class}`~pulserver.protocol.PreparationType` and
{class}`~pulserver.protocol.TriggerType`, which
{class}`~pulserver.design.ChoiceParam` takes as its `choices`:
`ChoiceParam("mode", ImagingMode)`. The argument receives the member, a `str`
equal to the option.

A preset is a negative value the interpreter sends in place of a time.
`{TEPreset.MINIMUM: None}` passes `None`, for which the sequence function
designs its shortest echo time. An entry's `default` replaces the sequence
function's default as the initial value, in UI units: `default=TEPreset.MINIMUM`
offers an initial protocol that a scanner with weaker gradients than the
function's default assumes can play.

The class names no reconstruction: the reconstruction client, or the scan on a
console, names it ({doc}`reconstruction-plugins`).

(sequence-functions)=
## Sequence functions

A sequence function takes the scanner limits, a {class}`pypulseqpp.Opts`, and
one keyword argument for each entry of `protocol`, and returns the designed
{class}`pypulseqpp.Sequence`. A list of sequences is a chain, the prescans
first and the main sequence last; each file names the next as its
`NextSequence` definition. The initial value of an entry is the default of its
argument in the signature, so a {func}`functools.partial` is a sequence function
too. The default evaluation does not call the function;
{meth}`~pulserver.design.SequencePlugin.generate` calls it when the design is
generated ({ref}`evaluating-a-protocol`).

```pycon
>>> import numpy as np
>>> import pypulseqpp as pp
>>> def pulse_acquire(system, flip=90.0, tr=100e-3, averages=8):
...     seq = pp.Sequence(system)
...     rf = pp.make_block_pulse(np.deg2rad(flip), duration=1e-3, system=system)
...     adc = pp.make_adc(256, duration=10e-3, system=system)
...     for _ in range(averages):
...         seq.add_block(rf)
...         seq.add_block(adc)
...         seq.add_block(pp.make_delay(tr - 11e-3))
...     return seq
>>> class PulseAcquire(SequencePlugin):
...     app = pulse_acquire
...     protocol = {
...         UIParam.FLIP: FloatParam("flip", unit="deg", range_min=1.0, range_max=180.0),
...         UIParam.TR: TimeParam("tr", range_min=20000, range_max=5_000_000),
...         UIParam.NEX: IntParam("averages", range_min=1, range_max=64),
...     }
>>> listing = PulseAcquire().listing()
>>> {key.value: listing[key].value for key in PulseAcquire.protocol}
{'flip': 90.0, 'TR': 100000, 'nex': 8, 'swap_phase_freq': True}

```

## Protocol resolution

{meth}`~pulserver.design.SequencePlugin.listing` is the protocol with its
schema, as the `list` design call replies it:

```pycon
>>> from pulserver.protocol import format_listing
>>> print(format_listing(Gre2D().listing()), end="")
[Protocol]
TE: int|dropdown|8000|1000|80000|10|us|-2
TR: int|dropdown|250000|1000|5000000|1|us|-1
fov: float|typein|220.0|50.0|500.0|1.0|mm
nx: int|typein|128|32|512|2|
nex: float|typein|1.0|1.0|16.0|1.0|
swap_phase_freq: bool|true
fov_offset_x: float|off|0.0|-1000.0|1000.0|0.1|mm
fov_offset_y: float|off|0.0|-1000.0|1000.0|0.1|mm
fov_offset_z: float|off|0.0|-1000.0|1000.0|0.1|mm
fov_rotation_11: float|off|1.0|-1.0|1.0|1e-06|
fov_rotation_12: float|off|0.0|-1.0|1.0|1e-06|
fov_rotation_13: float|off|0.0|-1.0|1.0|1e-06|
fov_rotation_21: float|off|0.0|-1.0|1.0|1e-06|
fov_rotation_22: float|off|1.0|-1.0|1.0|1e-06|
fov_rotation_23: float|off|0.0|-1.0|1.0|1e-06|
fov_rotation_31: float|off|0.0|-1.0|1.0|1e-06|
fov_rotation_32: float|off|0.0|-1.0|1.0|1e-06|
fov_rotation_33: float|off|1.0|-1.0|1.0|1e-06|
[Protocol End]

```

The last twelve entries are the prescription, which the interpreter fills from
the scanner's: the field-of-view offset, applied when the IR is built, and the
rotation from the logical to the physical axes, in whose frame the design is
checked ({doc}`../explanations/protocol`). A plugin cannot bind them.

`nex` is the number of signal averages. A plugin that declares
`UIParam.NEX: AveragesParam()` ({class}`~pulserver.design.AveragesParam`)
lists it and the design plays
its main sequence that many times, written into the block table once the
sequence is designed, each repetition past the first numbered by `AVG`, and the
scan time counts each. A plugin that binds `nex` to an argument of its sequence
function, as `PulseAcquire` above does, plays its averages itself.

`swap_phase_freq` is the console's phase/frequency swap, also listed by every
plugin (`FrequencyDirectionParam`). It exchanges the
physical axes the readout and the phase encoding run along, and the
interpreter states the result in the prescription rotation: the design stays in
its logical frame, and the gradient
checks, the readouts' directions in the MRD stream and the displayed images
follow the rotation. A plugin binds no argument to it.

{meth}`~pulserver.design.SequencePlugin.validate` evaluates a request under the
scanner limits and returns the protocol the design plays. Entries the request
omits keep their initial values. The default evaluation accepts the protocol
unchanged, so the reply repeats the request, a preset included, and states no
scan time:

```pycon
>>> system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")
>>> reply = Gre2D().validate(system, {"TE": TEPreset.MINIMUM, "nx": 96})
>>> reply.valid, reply.duration, reply.info
(True, None, '')
>>> reply.values["TE"] is TEPreset.MINIMUM, reply.values["nx"]
(True, 96)

```

An evaluation that designs the sequence states the values the design achieved.
The `TE` and `TR` definitions of a pypulseqpp sequence record its echo time and
repetition time, and {func}`pypulseqpp.sequences.duration` sums the durations
of the sequences of a chain:

```pycon
>>> from pypulseqpp import sequences
>>> from pulserver.design import Evaluation
>>> class Resolved(Gre2D):
...     def evaluate(self, system, protocol):
...         seq = self.app(system, **protocol.arguments)
...         achieved = {UIParam.TE: seq.definitions["TE"][0],
...                     UIParam.TR: seq.definitions["TR"][0]}
...         return Evaluation(protocol.replace(achieved), sequences.duration(seq))
>>> reply = Resolved().validate(system, {"TE": TEPreset.MINIMUM, "nx": 96})
>>> reply.valid, round(reply.duration, 3), reply.info
(True, 41.0, '')
>>> {name: reply.values[name] for name in ("TE", "TR", "fov", "nx")}
{'TE': 3080, 'TR': 250000, 'fov': 220.0, 'nx': 96}

```

The resolved `TE` is the shortest echo time of the design in place of the
preset. Values are rounded to the precision a scanner parameter stores, so a
resolved protocol sent back resolves to itself. A protocol the evaluation
rejects is invalid, and the message of the error it raised is the reply's
`info`:

```pycon
>>> reply = Resolved().validate(system, {"TE": 1000})
>>> reply.valid, reply.info
(False, 'the requested TE of 1.000 ms is shorter than the 3.400 ms this readout can achieve')

```

`duration` is the scan time in seconds. An evaluation that states a duration of
`0.0` states no estimate: the protocol is valid, `duration` is `None`, and the
reply reports the scan time as unknown.

{meth}`~pulserver.design.SequencePlugin.design` generates the design and writes
it as signed binary Pulseq, prescans first, and returns the written paths. The
first file is `sequence.seq`, and each file names the next as its
`NextSequence` definition. The `generate` design call then converts the design
to the IR cache and stores it ({doc}`../explanations/architecture`).

(evaluating-a-protocol)=
## Protocol evaluation

A plugin overrides {meth}`~pulserver.design.SequencePlugin.evaluate` to check a
protocol and to state what the console shows with it. The hook takes the
scanner limits and the requested {class}`~pulserver.design.Protocol`, in the
units of the sequence function's arguments, and returns an
{class}`~pulserver.design.Evaluation`: the protocol holding the values the
design achieves, the scan time in seconds, a note shown with the valid protocol
and, optionally, the RF layout ({ref}`stating-the-rf-layout`) and the figures a
console displays: the echo spacing of a train, the bandwidth of a pixel of an
oversampled readout and the time one frame of a scan of several takes
({ref}`display-block`). Returning `None`
accepts the protocol unchanged. Raising an exception makes the protocol
invalid:

```pycon
>>> class Timed(PulseAcquire):
...     def evaluate(self, system, protocol):
...         if protocol[UIParam.TR] < 12e-3:
...             raise ValueError("the TR is shorter than the pulse and the readout")
...         scan_time = protocol[UIParam.NEX] * protocol[UIParam.TR]
...         return Evaluation(protocol, scan_time, "256 samples per average")
>>> reply = Timed().validate(system, {"TR": 50000, "nex": 4})
>>> reply.valid, reply.duration, reply.info
(True, 0.2, '256 samples per average')
>>> reply = Timed().validate(system, {"TR": 10000})
>>> reply.valid, reply.info
(False, 'the TR is shorter than the pulse and the readout')

```

The default evaluation does not call the sequence function, so a protocol the
function cannot realize is found only when the sequence is generated, as an
error of that call, and not while the operator edits the protocol. An
`evaluate` that builds or checks the design rejects such a protocol when it is
evaluated.

The console waits for every evaluation, so `evaluate` is a simplified design and
not the design: it states the scan time, an upper bound of the RF and one
repetition whose gradients stand for the scan's, and leaves to `generate`
whatever takes a fit, an optimization or the whole scan.


`ValueError` and `AssertionError`, which pypulseqpp and PyPulseq raise for an
event or a timing they cannot realize, reject the protocol with the message of
the error as `info`, and are logged as a warning. Any other exception also
makes the protocol invalid, but the reply names only its type, as in
`TypeError in Timed.evaluate`, and the exception is logged as an error with its
traceback. A request that names an entry the protocol does not declare, or an
option a choice does not offer, is invalid in the same way.

An evaluation that designs the sequence, or a few repetitions of it, states that
design as its representative `sequence`: the repetitions whose gradients are the
largest of the scan, such as the views at the edges of k-space, so that what is
read on them bounds what the scan plays. The design service checks peripheral
nerve stimulation and slew rate on it, rotated to the prescription, and
evaluates the protocol again at a lower slew rate while it exceeds them, as
`generate` does with the whole design ({ref}`scanner-limits`). Without a
representative sequence, the console shows the protocol at the design limits and
only `generate` lowers the slew rate. A plugin that sets
{attr}`~pulserver.design.SequencePlugin.strict_limits` is never designed again:
its files set `StrictLimits`, and a design past a limit is refused.

{meth}`~pulserver.design.SequencePlugin.generate` builds the sequence of a
requested protocol. The default calls the sequence function with the arguments
of the protocol; a plugin overrides it to return a sequence, or a list of them,
built another way. `validate` and `design` are not overridden: they are the
boundary between a request and the code of a plugin, and `design` writes
nothing for an invalid request.

(exam-cache)=
## Exam cache

An `evaluate` or `generate` that declares an `exam` argument receives the
directory of the current exam's cache, which the design calls take as
`--exam`, and reads what the exam's reconstructions stored there, such as
`b0_map`, `b1_map` or `coil_sensitivities`, with
{func}`~pulserver.design.load_exam`. Without an exam the argument is not
passed:

```python
from pulserver.design import Evaluation, SequencePlugin, load_exam


class Shimmed(SequencePlugin):
    app = pulse_acquire

    def evaluate(self, system, protocol, exam=None):
        if exam is None:
            return Evaluation(protocol, 0.0, "no B0 map")
        b0_map = load_exam(exam)["b0_map"]
        return Evaluation(protocol, 0.0, f"B0 map {tuple(b0_map.shape)}")
```

A key no reconstruction stored raises `KeyError`. The values are those of the
series that measured them, on their own grid. For such a plugin the files of
the exam's cache are part of the design's identity, so a new map yields a new
design.

(stating-the-rf-layout)=
## RF layout

An evaluation may state the RF its protocol plays, from which a scanner
estimates the RF of a prescription before the design is generated. The layout
is one TR: the RF instances that TR plays, with the TR as its `period`.
{meth}`RfLayout.of <pulserver.design.RfLayout.of>` takes the RF instances of a
sequence that is one TR, as {meth}`pypulseqpp.Sequence.rf_instances` returns
them, each at the amplitude the evaluated protocol plays. The `period` is the
TR in seconds, and the duration of the sequence where omitted:

```pycon
>>> from pulserver.design import RfLayout
>>> class Costed(PulseAcquire):
...     def evaluate(self, system, protocol):
...         one_tr = pulse_acquire(system, **(protocol.arguments | {"averages": 1}))
...         layout = RfLayout.of(one_tr)
...         scan_time = protocol[UIParam.NEX] * protocol[UIParam.TR]
...         return Evaluation(protocol, scan_time, rf_layout=layout)
>>> reply = Costed().validate(system, {"nex": 4})
>>> reply.rf_layout.period
0.1
>>> reply.rf_layout.instances.definition.tolist()
[0]

```

A sequence shorter than the TR, such as one TR without its closing delay, is
stated with the TR: `RfLayout.of(seq, period=tr)`.

The layout is optional. An evaluation that states none is valid and states no
estimate. What the scanner checks before the
scan is the stored design, not the layout. The blocks that carry the layout are
described in {doc}`../explanations/protocol`.

(stating-the-gradient-layout)=
## Gradient layout

An evaluation may also state the gradients its protocol plays, from which a
scanner estimates their heating before the design is generated and lengthens
what does not fit. A {class}`~pulserver.design.GradLayout` holds, per
subsequence the scanner costs, one {class}`~pulserver.design.GradRepetition`:
the repetition of most gradient energy, as the scanner's check of the stored
design chooses it, how many times a period plays it, and the period. A period
of `groups` alike groups, each `copies` repetitions closed by a wait, such as
the shots of a 3D EPI volume, is costed one group at a time.
{meth}`GradRepetition.of <pulserver.design.GradRepetition.of>` finds that
repetition in a designed sequence (`heaviest_repetitions`).
The repetition named `main` is the main sequence's, and its period is the
protocol's TR, which must then be the evaluated TR; any other repetition's
period is the design's own, such as a prescan's:

```pycon
>>> from pulserver.design import GradLayout, GradRepetition
>>> class Heated(Gre2D):
...     def evaluate(self, system, protocol):
...         seq = self.app(system, **protocol.arguments)
...         tr = seq.definitions["TR"][0]
...         main = GradRepetition.of(seq, "main", period=tr)
...         return Evaluation(protocol.replace({UIParam.TR: tr}),
...                           sequences.duration(seq), grad_layout=GradLayout((main,)))
>>> reply = Heated().validate(system, {"nx": 96})
>>> (main,) = reply.grad_layout.repetitions
>>> main.name, round(main.period, 6), main.copies, main.groups
('main', 0.25, 1, 1)

```

If the layout exceeds the heating limit of the main sequence, the scanner raises
the minimum TR the console shows. If it exceeds that of another repetition, the
scanner lowers the gradient amplitude the plugin is designed under,
`design_max_grad`, which reaches the hooks with the scanner limits, so a plugin
needs nothing of its own for it ({ref}`scanner-limits`).

The layout is optional. An evaluation that states none, or none for a
subsequence, leaves the heating of what it leaves out to the scanner's check
of the stored design, which refuses a scan that does not fit.

## RF phase and frequency units

Phases and frequencies keep Pulseq's units: an RF phase shape holds cycles, RF
and ADC phase offsets and RF shim phases are in radians, and frequency offsets
are in hertz. The ppm offsets are resolved to hertz and radians at the scanner's
Larmor frequency when the IR is built. The sign convention of transmit phase is
specified in {ref}`transmit-phase-convention`.

(plugin-options)=
## Options

Choices that set what a sequence is, rather than a value an operator tunes from
scan to scan, are options: module constants a plugin declares with
{func}`~pulserver.design.option` at module level, before its class, so that
they shape its sequence function and the protocol it declares. Each option is a
user entry: the plugin lists it in `user<n>_value` as the index of its value
among its choices, 0 or 1 for a flag, and names it and the code of each choice
in `user<n>_name`. A design call loads the plugin at the options its request
holds in those entries, and `list` at those of the value block it is given, so
a protocol carries its options as it carries every other entry. A console lists
the plugin again when an option entry changes. An option shows or hides user
entries; it never gives one another meaning.

```python
from pulserver.design import Description, FloatParam, SequencePlugin, UIParam, option

VARIABLE_DENSITY = option("variable_density", False, user=42, label="Variable density")


class Spiral(SequencePlugin):
    app = spiral
    protocol = {...}
    if VARIABLE_DENSITY:
        protocol |= {
            UIParam.user_name(12): Description("Periphery undersampling"),
            UIParam.user_value(12): FloatParam("undersampling", range_min=1.0),
        }
```

An option that is not a flag names its choices, at most five. A request whose
option entry holds no index of a choice is refused, and so is one stating an
entry its options hide. The options join the design's identity and its
manifest. The options of the shipped plugins are listed in
{doc}`../api/zoo`.


## Diffusion tables

A diffusion sequence plays a table of b-values and directions read from a file,
as a scanner's own diffusion sequences do: the console names the table by
number in the `UIParam.DIFFUSION_TABLE` entry, with the largest b-value in
`UIParam.DIFFUSION_BVALUES` and the number of directions in
`UIParam.DIFFUSION_DIRECTIONS`; the sequence function turns the number into the
file's path with module constants a site sets, reads the file and records its
path with {func}`pypulseqpp.io.set_diffusion_table`. The proxy reads the same file
again, so the table reaches the reconstruction without being copied into the
sequence ({doc}`reconstruction-plugins`).

```python
import os

import pypulseqpp as pp
from pulserver.design import FloatParam, IntParam, SequencePlugin, UIParam

TENSOR_DIRECTORY = "/data/diffusion"
TENSOR_PREFIX = "tensor"
TENSOR_SUFFIX = ".dat"


def dwi(system, table=1, b_value=1000.0, directions=30):
    seq = pp.Sequence(system)
    name = f"{TENSOR_PREFIX}{table}{TENSOR_SUFFIX}"
    path = os.path.join(TENSOR_DIRECTORY, name)
    b, g = pp.io.set_diffusion_table(seq, path, b_value, directions)
    for volume, (b_volume, direction) in enumerate(zip(b, g)):
        ...  # one volume, its REP label set to `volume`
    return seq


class Dwi(SequencePlugin):
    app = dwi
    protocol = {
        UIParam.DIFFUSION_TABLE: IntParam("table", range_min=1),
        UIParam.DIFFUSION_BVALUES: FloatParam("b_value", unit="s/mm²"),
        UIParam.DIFFUSION_DIRECTIONS: IntParam("directions", range_min=1),
    }
```

The table is in the frame of the gradient channels, so its directions turn with
the prescription.

## Logging

A plugin logs with the standard `logging` module, under a logger of its own
(`logging.getLogger(__name__)`). Under a warm design server, what a call logs,
prints or warns, and why it refuses a protocol, is appended to the file the
request names under `log`, or else to the server's standard error
({doc}`running`).

## See also

* {doc}`../explanations/protocol`: resolution, presets, units and precision.
* {doc}`../api/design`: the scanner-sequence interface and its entries.
* {doc}`../api/zoo`: the shipped sequences, their user entries and options.
* {doc}`../developer-guide/internals/design-calls`: how the design calls and the shipped evaluations use the limits.
* {doc}`../developer-guide/internals/sequence-definitions`: the definitions a
  design writes and the services read.
