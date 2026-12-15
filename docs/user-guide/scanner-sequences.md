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
by taking the limits and parameters as arguments and returning its sequence
([from a PyPulseq script](https://pulserver.github.io/pypulseqpp/latest/user-guide/from-pypulseq.html)).

## Protocol entries

`protocol` maps scanner parameters (`ProtocolKey` members;
{class}`~pulserver.protocol.UIParam` for the UI controls) to entries, each
naming the keyword argument it sets. A plain string is accepted; an unknown
name is refused when the class is defined.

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

The four string-list parameters take
{class}`~pulserver.protocol.SequenceType`,
{class}`~pulserver.protocol.ImagingMode`,
{class}`~pulserver.protocol.PreparationType` and
{class}`~pulserver.protocol.TriggerType` as `choices`:
`ChoiceParam("mode", ImagingMode)`. The argument receives the member, a `str`.

A preset is a negative value sent in place of a time.
`{TEPreset.MINIMUM: None}` passes `None`: the shortest echo time. An entry's
`default`, in UI units, replaces the function's default as the initial value;
`default=TEPreset.MINIMUM` gives an initial protocol that weaker gradients can
play.

The plugin names no reconstruction; the reconstruction client does
({doc}`reconstruction-plugins`).

(sequence-functions)=
## Sequence functions

A sequence function takes the scanner limits, a {class}`pypulseqpp.Opts`,
and one keyword argument per `protocol` entry, and returns a
{class}`pypulseqpp.Sequence`, or a list of them: prescans first, main sequence
last, chained by `NextSequence`. Initial values are the signature's defaults,
so a {func}`functools.partial` works too. The function is called by
{meth}`~pulserver.design.SequencePlugin.generate`, not by the default
evaluation ({ref}`evaluating-a-protocol`).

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

RF phases and frequencies keep Pulseq's units and sign convention
({ref}`transmit-phase-convention`).

## Protocol resolution

{meth}`~pulserver.design.SequencePlugin.listing` is the protocol with its
schema, as `list` replies it:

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

The last twelve entries are the prescription, filled by the interpreter: the
field-of-view offset in mm and the logical-to-physical rotation
({doc}`../explanations/protocol`). A plugin cannot bind them.

`nex` is the number of averages. With `UIParam.NEX: AveragesParam()`
({class}`~pulserver.design.AveragesParam`), the main sequence plays that many
times, numbered by `AVG`, and the scan time counts each. A plugin that binds
`nex` to an argument, as `PulseAcquire` does, plays its averages itself.

`swap_phase_freq` is the console's phase/frequency swap, listed by every
plugin. It enters the prescription rotation; the design stays in its logical
frame. A plugin binds no argument to it.

{meth}`~pulserver.design.SequencePlugin.validate` evaluates a request and
returns the protocol the design plays; omitted entries keep their initial
values. The default evaluation accepts the request unchanged, preset included,
with no scan time:

```pycon
>>> system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")
>>> reply = Gre2D().validate(system, {"TE": TEPreset.MINIMUM, "nx": 96})
>>> reply.valid, reply.duration, reply.info
(True, None, '')
>>> reply.values["TE"] is TEPreset.MINIMUM, reply.values["nx"]
(True, 96)

```

An evaluation that designs the sequence states the achieved values. The `TE`
and `TR` definitions record them; {func}`pypulseqpp.sequences.duration` sums a
chain's durations:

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

The preset resolves to the shortest echo time. Values are rounded to the
scanner's precision, so a resolved protocol resolves to itself. A rejected
protocol is invalid, with the error message as `info`:

```pycon
>>> reply = Resolved().validate(system, {"TE": 1000})
>>> reply.valid, reply.info
(False, 'the requested TE of 1.000 ms is shorter than the 3.400 ms this readout can achieve')

```

`duration` is the scan time in seconds; `0.0` means unknown (`None` in the
reply).

{meth}`~pulserver.design.SequencePlugin.design` writes the design as signed
binary Pulseq, prescans first, starting at `sequence.seq`, and returns the
paths. `generate` then converts and stores it
({doc}`../explanations/architecture`).

(evaluating-a-protocol)=
## Protocol evaluation

{meth}`~pulserver.design.SequencePlugin.evaluate` takes the scanner limits
and the requested {class}`~pulserver.design.Protocol`, in SI arguments, and
returns an {class}`~pulserver.design.Evaluation`: the achieved protocol, the
scan time in seconds, a note, and optionally the RF layout
({ref}`stating-the-rf-layout`) and display figures such as echo spacing, pixel
bandwidth and frame time ({ref}`display-block`). `None` accepts the protocol;
an exception rejects it:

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

The default evaluation does not call the sequence function, so an
unrealizable protocol fails only at `generate`. An `evaluate` that builds the
design rejects it while the operator edits.

The console waits for every evaluation. `evaluate` therefore designs one
repetition, states the scan time and an RF upper bound, and leaves fits,
optimizations and the whole scan to `generate`.

`ValueError` and `AssertionError` (raised by pypulseqpp and PyPulseq for
unrealizable events or timing) reject the protocol with their message as
`info`. Any other exception rejects it naming only its type, such as
`TypeError in Timed.evaluate`, and is logged with its traceback. An undeclared
entry or an option a choice does not offer is rejected too.

An evaluation may return a representative `sequence`: the repetitions with the
largest gradients, such as the k-space edges. Nerve stimulation and slew rate
are checked on it, and the slew rate lowered as `generate` does
({ref}`slew-rate-search`). With
{attr}`~pulserver.design.SequencePlugin.strict_limits` set, a design past a
limit is refused instead.

{meth}`~pulserver.design.SequencePlugin.generate` calls the sequence function
by default; override it to build the sequence another way. Do not override
`validate` or `design`.

(exam-cache)=
## Exam cache

An `evaluate` or `generate` with an `exam` argument receives the exam cache
directory (`--exam`) and reads what the exam's reconstructions stored, such as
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

A missing key raises `KeyError`. Values are on the grid of the series that
measured them. A new map yields a new design.

(stating-the-rf-layout)=
## RF layout

An evaluation may state the RF instances of one TR, from which the scanner
costs the RF before the design. {meth}`RfLayout.of <pulserver.design.RfLayout.of>`
takes them from a one-TR sequence ({meth}`pypulseqpp.Sequence.rf_instances`).
`period` is the TR in seconds, the sequence duration by default:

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

For a sequence shorter than the TR, pass it: `RfLayout.of(seq, period=tr)`.
The layout is optional; the scanner checks the stored design in any case.

(stating-the-gradient-layout)=
## Gradient layout

An evaluation may state its gradients, from which the scanner costs heating
before the design. A {class}`~pulserver.design.GradLayout` holds one
{class}`~pulserver.design.GradRepetition` per subsequence: the repetition of
most gradient energy, how often a period plays it, and the period. A period of
`groups` groups of `copies` repetitions closed by a wait, such as 3D EPI
shots, is costed per group.
{meth}`GradRepetition.of <pulserver.design.GradRepetition.of>` finds the
repetition in a designed sequence. The `main` repetition's period is the
evaluated TR; others use the design's own period:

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

Over the heating limit, the scanner raises the minimum TR for `main`, or
lowers `design_max_grad` for another repetition; the plugin needs no code for
it ({ref}`scanner-limits`). The layout is optional; the scanner checks the
stored design in any case.

(plugin-options)=
## Options

An option sets what a sequence is, not a value tuned per scan. It is a
module constant declared with {func}`~pulserver.design.option` before the
class, so it can shape the protocol. It travels as a user entry:
`user<n>_value` holds the index of the choice (0 or 1 for a flag),
`user<n>_name` its name and choice codes. The plugin is loaded at the options
of each request, and the console lists it again when an option changes. An
option shows or hides user entries; it never changes their meaning.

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

A non-flag option has at most five choices. A request with an invalid index,
or stating an entry its options hide, is refused. Options are part of the
design's identity. The shipped plugins' options are in {doc}`../api/zoo`.


## Diffusion tables

A diffusion sequence plays a table of b-values and directions from a file.
The console sends the table number (`UIParam.DIFFUSION_TABLE`), the largest
b-value (`UIParam.DIFFUSION_BVALUES`) and the number of directions
(`UIParam.DIFFUSION_DIRECTIONS`). The sequence function maps the number to a
path with site constants and records it with
{func}`pypulseqpp.io.set_diffusion_table`; the proxy reads the same file for
the reconstruction ({doc}`reconstruction-plugins`).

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

Directions are in the logical gradient frame and turn with the prescription.

## Logging

Log with `logging.getLogger(__name__)`. Under a warm server, a call's output
goes to the request's `log` file, or the server's standard error
({doc}`running`).

## See also

* {doc}`../explanations/protocol`: resolution, presets, units and precision.
* {doc}`../api/design`: the interface and its entries.
* {doc}`../api/zoo`: the shipped sequences and their options.
* {doc}`../developer-guide/internals/sequence-definitions`: the definitions a design writes.
