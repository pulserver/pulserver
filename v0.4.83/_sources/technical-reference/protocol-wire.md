# Protocol text blocks

The design service and scanner interpreter exchange protocol entries and
representations of RF and gradient waveforms in text blocks
({doc}`../explanations/protocol`). The host-side wire format is implemented
in {doc}`Wire blocks <../api/host>`; the interpreter-side grammar is in
`pulseg_protocol.h`.

(rf-layout)=
## RF layout

Since the RF waveforms depend on the prescribed parameters, an evaluation
may return an {class}`~pulserver.design.RfLayout` to support the scanner's
RF exposure estimate without generating the complete sequence. The layout
specifies the RF definitions and the RF instances in one TR, in execution
order.

An RF definition describes a complex waveform normalized to unit peak
magnitude, its timing and its use. Instances of the same definition may differ
in amplitude, frequency offset and phase offset. In the evaluated sequence,
instance amplitudes are relative to the first nonzero-amplitude instance of
their definition. A variable-flip-angle refocusing train therefore uses one
definition with multiple instances. RF spoiling varies the phase offset
without introducing new definitions
({meth}`pypulseqpp.Sequence.rf_instances`).

In a validation response, the amplitude of an instance is normalized to the
`peak_hz` of its definition in the protocol listing, rather than to the
first instance in the evaluation of the current request. For example, a
change in prescribed flip angle changes the peak amplitude of the definition
in the evaluated sequence. The reported amplitude accounts for that change:
multiplying it by the listed `peak_hz` gives the peak RF amplitude of the
instance.

The layout contains the instances in one TR and its `period` is the TR
over which the scanner averages RF exposure. Its size is independent of
the acquisition matrix. The TR selected by each shipped plugin is described in
{doc}`design-calls`. Definitions are numbered in the order of their first
occurrence in the evaluated sequence. The listing contains the definitions
obtained by evaluating the default protocol. Definition numbers in layouts
remain consistent with the listing if changing protocol values does not
change the order of first occurrence: changes in echo train length,
flip-angle schedule or matrix size preserve that order, but introducing a
preparation pulse can change it.

Explicit saturation bands and fat saturation are special cases: the
console may enable them without requesting a new listing. The evaluation
for the listing includes every available band and the fat saturation pulse,
and the shipped plugins assign these pulses definition numbers after all
other pulses. Adding or removing them therefore preserves the other
definition numbers.

The layout always represents one TR of the main sequence, which is the
last file of the chain and the sequence whose parameters are prescribed at
the console. Prescans with independent TRs are assessed over their respective
repetitions when the scanner checks the generated design. An independently
adjustable prescan period is reported in the `[Padding]` block
({ref}`padding-block`).

The layout is optional and intended for estimation. Before acquisition, the
scanner checks the stored design.

(grad-layout)=
## Gradient layout

The scanner's gradient-heating model uses the gradient waveforms of the
sequence. For an estimate before full sequence generation, the evaluation
can return a {class}`~pulserver.design.GradLayout`. For each relevant
subsequence, a {class}`~pulserver.design.GradRepetition` specifies the
repetition with the largest gradient energy, the number of copies in each
group, the number of identical groups per period, and the period itself.

The selection is identical to that used to initialize the scanner's second
stretch for checking the complete design ({ref}`heaviest-repetition`).
`heaviest_repetitions` segments the evaluated sequences without writing an
IR cache and returns the gradient corner points for the selected repetition
in logical coordinates, using the duration of each block.

One period contains `groups` identical groups, each consisting of `copies`
consecutive repetitions followed by zero gradient until the group ends.
Most subsequences contain one group; 3D EPI uses a group for each shot of a
volume, including its closing delay, and multishot 2D EPI uses the cycles of
one TR. The scanner estimates heating for one group over a group period
of `period / groups`, as if the group repeated indefinitely. It searches
for the shortest feasible group period and scales it by `groups`. A
search is required because the heating estimate is a nonlinear function of
the dead time.

The repetition name identifies the period that the scanner may adjust.
For `main`, the period is the evaluated TR and the shortest feasible period
gives the minimum TR shown on the console, as for RF estimates. For other
names, the period is independent of the console TR, for example the period
of EPI calibration shots or a field pair. In server mode, if the period
is infeasible, the scanner may reduce the gradient amplitude limit
`design_max_grad` in the subsequent `validate` and `generate` requests
({ref}`scanner-limits`). The design service records the resulting amplitude
limit in the Pulseq file as `DesignMaxGrad`. Since each repetition is
reported using the limits of its evaluation, a layout evaluated at a lower
`design_max_grad` includes the corresponding lower gradient amplitudes.

Reporting the layout or any of its subsequences is optional. If a valid
evaluation omits a layout or a subsequence, the scanner estimates gradient
heating for that part only when checking the stored design. A design
exceeding the scanner's limits is rejected. Imported files are checked at
that stage in every mode. The size of the block is independent of scan
duration: it represents one repetition per subsequence, and repeats of
identical serialized shapes share a definition.

## Keys and values

Protocol keys are members of the enums documented in
{doc}`pulserver.protocol <../api/protocol>`, whose union is `ProtocolKey`.
Each key is a `str` and compares and hashes identically to its wire name,
so a plain string can index a key mapping. A scanner sequence converts
string keys in `protocol` to the corresponding enum members.
A {class}`~pulserver.design.Protocol` maps each key to its value in the
units expected by its sequence-function argument: seconds for a timing
parameter, the argument's unit for a float, and an enum member for a
{class}`~pulserver.design.Choice`. Prescription entries are not bound
to function arguments and retain their wire units.

The wire format represents timing parameters in integer microseconds,
numeric entries in their UI units and choices by the index of the selected
option. {meth}`~pulserver.design.Protocol.from_wire` and
{meth}`~pulserver.design.Protocol.to_wire` perform these conversions.
The functions documented in {doc}`Wire blocks <../api/host>` perform
serialization and parsing of the wire format. A value block containing an
invalid choice index is rejected during parsing; the same invalid choice
in a mapping passed to {meth}`~pulserver.design.SequencePlugin.validate`
produces an invalid response.

## Listing and value blocks

Protocols are exchanged as text blocks delimited by `[Protocol]` and
`[Protocol End]`. A listing block carries each entry with its schema, one line
per entry:

```text
TE: int|dropdown|8000|1000|80000|10|us|-2
```

that is, kind, input mode, current value, minimum, maximum, increment, unit and
the dropdown options. The line of a string list is its kind, the index of the
chosen option and the options:

```text
imaging_mode: stringlist|1|2d|3d
```

A value block contains only `name: value` lines; a string list uses the index of
its chosen option.

An option ({ref}`plugin-options`) is an integer user entry, the index
of a choice, with a description that the interpreter displays like any
other user-entry description:

```text
user36_value: int|typein|0|0|1|1|
user36_name: description|Navigator: 0 off, 1 on
```

`list` reads only the option entries of the supplied value block and
returns the protocol listing for that selection. `validate` and `generate`
first load the plugin using the requested options, then parse the remaining
request entries against the resulting listing. The interpreter requests a new
listing when the value of an option entry changes.

RF blocks are returned when requested and the applicable evaluation is valid
and supplies the layout. Numeric tokens are ASCII decimals with nine
significant digits, separated by single spaces, with one list per line.
`[RfDefinitions]` follows the protocol listing of a `list` call with
`rf_definitions` enabled. The definitions come from evaluating the
plugin at its default protocol, with every available explicit saturation band
included, under the scanner limits. Each definition comprises a
`definition` line followed by the sample times and the real and imaginary
waveform components of each channel:

```text
[RfDefinitions]
definition <index> <use> <flip_deg> <peak_hz> <bandwidth_hz> <delay_s> <center_s> <duration_s> <channels> <samples>
<time_s> ...
<real> ...
<imaginary> ...
[RfDefinitions End]
```

`index` identifies the definition referenced by a layout run, starting at
0 in the order of first execution. `use` is the pypulseqpp RF use value.
`flip_deg` and `peak_hz` are the flip angle (degrees) and peak RF amplitude
(Hz) of the first nonzero instance, and `bandwidth_hz` is the bandwidth in Hz
calculated by {func}`pypulseqpp.calc_rf_bandwidth` from the sum of the
channel waveforms. `delay_s` is the delay of the event within the block;
`center_s`, `duration_s` and sample times are expressed in seconds
relative to the event start, excluding its delay. The channels share the
same sample times. The waveform includes the RF shim and is normalized to
unit peak magnitude across all channels and samples. Event-specific
frequency and phase offsets are execution parameters and are not applied to
the stored waveform.

`[RfLayout]` follows the value block of a valid `validate` response
when `rf_layout` is requested. Instances are run-length encoded in
execution order. Each `run` line represents consecutive instances
with the same definition and serialized amplitude, without samples:

```text
[RfLayout]
period <s>
run <index> <amplitude> <count>
[RfLayout End]
```

`period` is the TR in seconds over which the instances repeat.
`amplitude` is dimensionless: the ratio of the instances' peak RF
amplitude to the definition's `peak_hz` in the listing. Thus
`amplitude × peak_hz × waveform` gives the RF waveform of an instance.
The host also evaluates the default protocol to determine the reference
peaks. In the absence of a listed definition or if its peak is zero,
the run amplitude is relative to the first nonzero instance of the same
definition in the evaluated request. This convention applies to all runs
if the default protocol evaluation is invalid. The reader skips
unrecognized blocks.

`[GradLayout]` follows the value block, and the `[RfLayout]` block where both
are asked, of a valid `validate` reply asked with `grad_layout`, before the
`[Display]` block. It lists the distinct shapes first, then one `repetition`
line per subsequence:

```text
[GradLayout]
shape <index> <points> <duration_us>
<time_us> ...
<x> ...
<y> ...
<z> ...
repetition <name> <period_us> <shape> <amplitude_hz_per_m> <copies> <groups>
[GradLayout End]
```

A `shape` line specifies the zero-based shape index, the number of
corner points and the repetition duration in µs. Each of the next four
lines contains `points` numbers: corner times in µs from the repetition
start, increasing from zero, followed by normalized gradient amplitudes
along the logical x, y and z axes. The normalization factor is the
largest gradient magnitude along any axis; a shape without gradients is
identically zero. Gradients are linearly interpolated between successive
corners and are zero after the last corner until `duration_us`.
Repetitions whose serialized shapes are identical reuse the same shape,
including repetitions with different amplitude scaling.

A `repetition` line specifies a name (letters, digits and underscores),
the period in µs, a previously defined shape index, the amplitude in
Hz/m (the scaling factor of the shape), the number of copies per group
and the number of groups per period (both at least one). Times and
amplitudes have nine significant digits; normalized shape values have seven,
corresponding to float32 precision. The counts permit allocation and parsing
one token at a time. The scanner evaluates the corner stream for a group,
with the corners of the shape repeated `copies` times and successive copies
offset by `duration_us`, followed by zero gradient until
`period_us / groups` (`GradLayoutRecord.corner_points`). The minimum TR
is `groups` times the minimum feasible group period.

The layout is an estimate based on the slew rate used for evaluation.
The scanner checks the stored design before acquisition. The layout
represents the waveforms generated at this slew rate provided `generate`
uses the same rate. If the evaluation returns a representative sequence,
validation includes the PNS-based slew-rate reduction in the same way as
`generate` ({ref}`evaluating-a-protocol`). If no representative
sequence is available (as for `epi3d`), validation uses the reduced rate
from the most recent `generate` call for that plugin, or the design limit
if there is no cached rate. Consequently, if `generate` reduces the rate
further, the layout from an earlier validation represents a higher slew
rate until validation is repeated. The repetition itself is reported
at its minimum feasible duration, regardless of the period prescribed.

(padding-block)=
## TR padding

If the scanner increases the *Minimum* TR to satisfy a limit, it requests a
new design at the longer TR. Other event timings remain unchanged only if
the plugin increases the pure delay at the end of each repetition. For
example, increasing TR in a balanced SSFP sequence that maintains the echo
at the centre of TR also changes other timings, as does a plugin that
extends its readout with TR. The `[Padding]` block indicates whether
padding is supported. It follows the value and layout blocks of a valid
`validate` response when `tr_padding` is requested, before the
`[Display]` block:

```text
[Padding]
tr_padding: allowed
[Padding End]
```

The reported value is `allowed` or `none`. It is determined once per
plugin variant (file and option selection). The host generates the default
protocol at its resolved TR and a slightly longer TR. The increase starts
at 1 % of TR and at least 100 µs, rounded to the block raster, and increases
further until the two sequences have different TRs
(`pulserver.host._padding`).

The result is `allowed` if the resolved values differ only in TR and
the two designs have identical block timings except for the closing
delays. These delays are pure delays that precede an RF block or terminate
the sequence; they may be absent from either design. Extra initial
blocks, for example when the number of dummy repetitions depends on
duration, are permitted provided they contain no readouts. Amplitudes,
phases and frequencies are not compared. A plugin without an editable TR,
with an invalid default protocol or whose default sequence cannot be
generated returns `none`. The result is cached in-process and, in the
warm server, for subsequent calls.

A design may also specify periods that the scanner can extend independently
of TR, such as the repetition period of the spin-echo field pair in an
EPI prescan. The vendor evaluates RF exposure over that period, not the
main sequence TR (`DesignPeriod`). These periods are represented by one
line each after `tr_padding`:

```text
[Padding]
tr_padding: allowed
period field_pair 1,2 412000
[Padding End]
```

`period <name> <subsequences> <period_us>` specifies a name, the
comma-separated zero-based indices of the corresponding `NextSequence`
chain files, and the period in µs. The period is the prescribed value or,
if unspecified, the minimum defined by the plugin. To increase an
independent period, the scanner scales the reported value and supplies
`design_period_<name>_us` in the next request.
The plugin reads it with `design_period`; the resulting Pulseq design
records the period as `DesignPeriod<Name>` in seconds. Evaluation reports
this extended period and the unchanged TR, with an increased scan duration.

(display-block)=
## Display figures

An evaluation may include numerical values for display at the console
rather than for user prescription (`Display`): the echo spacing of an
EPI or FSE echo train, the receive bandwidth per readout pixel, and the
frame duration of a time series or cine. A valid `validate` response
reporting any of these values ends with a `[Display]` block, containing
one line for each available value:

```text
[Display]
EchoSpacing: <s>
PixelBandwidth: <Hz>
FrameTime: <s>
[Display End]
```

If the block or an individual value is absent, the console uses its
own calculation: receiver bandwidth divided by the readout matrix for
pixel bandwidth, or scan time for frame time. Reporting the pixel
bandwidth is important for oversampled readouts, for which the fallback
would overestimate the bandwidth by the oversampling factor.
