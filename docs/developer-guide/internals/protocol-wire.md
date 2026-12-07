# Protocol text blocks

The text blocks in which the design calls and the interpreter exchange
protocols and the RF and gradient descriptions of a protocol
({doc}`../../explanations/protocol`). The
grammar is implemented in {mod}`pulserver.protocol` for the host and in
`pulseg_protocol.h` for the interpreter.

(rf-layout)=
## RF layout

The RF a protocol plays depends on the protocol. An evaluation may state it as
an {class}`~pulserver.design.RfLayout`, from which a scanner estimates the RF of
a prescription without designing it: the RF definitions of a sequence, the RF
instances of one TR in play order, and for each instance the protocol entry its
amplitude follows.

A definition is one RF pulse: a complex waveform at unit peak magnitude, its
timing and its use. Instances of a definition differ in amplitude and in
frequency and phase offset. In the sequence an evaluation builds, the amplitude
of an instance is relative to the first instance of its definition with a
nonzero amplitude, so a refocusing train with a flip angle schedule is one
definition with one instance per pulse, and RF spoiling, which steps the phase
offset, adds no definition ({meth}`pypulseqpp.Sequence.rf_instances`).

A control of an instance is the flip angle, or a float user entry, of the
plugin's protocol. It states that the amplitude of the instance is proportional
to the entry: a scanner that plays a protocol with another value of the entry
multiplies the amplitude by the ratio of that value to the value in the
evaluated protocol, which is positive. An instance without a control is played
at the amplitude it was evaluated at.

A validation states the amplitude of an instance over the `peak_hz` the listing
states for its definition, not over the first instance of the definition in the
evaluation of the validation. A protocol that changes a flip angle changes the
peak of the definition in its own evaluation, and the amplitude stated includes
that change, so that the product of the amplitude and the listed `peak_hz` is the
peak RF amplitude the instance plays.

A layout is one TR: the instances one TR plays, and the TR as its `period`,
over which a scanner averages their RF. Its size does not depend on the matrix.
The shipped plugins state the first TR of the repetition they design, its shot
repeated once per slice of the largest packet, and a balanced steady state the
TR after its half-angle pulse. A definition is named by its number in the
sequence the evaluation builds, in the order of first play. The listing carries
the definitions of the evaluation at the default protocol, and a layout names
the pulses of the listing only where the protocol does not change which pulses
are played first: the length of a train, a flip angle schedule and the matrix do
not, and a protocol that adds a preparation pulse does. Explicit saturation
bands and a fat saturation are the exception a console needs, since it places
them without listing again: the listing's evaluation places every band the
plugin offers and its fat saturation, and the shipped plugins number the
saturation pulses after the others, so one placed or removed changes no other
number. The layout is always one TR of the main sequence, the last of the
chain, which the console's entries set. A prescan of the chain that repeats at
its own TR, such as the calibration or the field pair of the EPI plugins, is
costed by a scanner over its own repetition when the design is checked, never
on the TR; a period of its own that the scanner may lengthen is stated in the
`[Padding]` block ({ref}`padding-block`).

The layout is an estimate for the prescription. An evaluation that states none
states no estimate and is valid, and what the scanner checks before the scan is
the stored design ({doc}`../../explanations/architecture`).

(grad-layout)=
## Gradient layout

A scanner's gradient-heating model costs the gradients a sequence plays. An
evaluation may state them as a {class}`~pulserver.design.GradLayout`, from
which a scanner estimates the heating of a prescription before it is designed:
per subsequence it costs, a {class}`~pulserver.design.GradRepetition` holding
the subsequence's repetition of most gradient energy, how many copies of it one
period plays, in how many alike groups, and the period.

The repetition is chosen by the rule the scanner's check of the stored design
starts its second stretch at ({ref}`heaviest-repetition`):
{func}`~pulserver.ir.heaviest_repetitions` segments the sequences an
evaluation designed, writing no cache, and returns the corner points of that
repetition along the logical axes, each block at its own duration. A period
plays `groups` alike groups, each `copies` copies of it back to back and then
no gradient until its share of the period ends: one group for most
subsequences, the shots of a volume each closed by its own wait for a 3D EPI,
the cycles of a TR for a multi-shot 2D EPI. A scanner costs one group over
`period / groups`, as if it played without end, and the period fits where the
cost does not exceed it: a stream one group long, whatever the volume. The cost is not linear in the dead time, so a scanner
finds the least period that fits by a search on the cost, not by scaling it.

A period follows one of two controls. The protocol's TR: the period is the
evaluated TR, and the least period that fits is a minimum TR the console
shows, as the RF layout's is. None: the period is the design's own, such as
that of an EPI calibration's shots or of its field pair, which nothing the
console sets lengthens. Where a period does not fit, a scanner in server mode
can lower the gradient amplitude the plugin is designed under,
`design_max_grad`, which the next `validate` and `generate` carry
({ref}`scanner-limits`); every file records the amplitude it was designed
under as `DesignMaxGrad`. A repetition is stated as the evaluation designs
it, under the limits of the call, so a layout validated under a lower
`design_max_grad` states the weaker gradients.

The layout is optional, as is each subsequence in it. A protocol whose
evaluation states none is validated as without it, and what it leaves out is
costed by the scanner's check of the stored design alone, which refuses a scan
that does not fit; a file imported is costed there in every mode. The block
size does not depend on the scan's length: one repetition per subsequence,
repetitions that print alike sent once.

## Keys and values

The keys of a protocol are members of the key enums of
{mod}`pulserver.protocol`, of which {data}`~pulserver.protocol.ProtocolKey` is
the union. A key is a `str` that equals and hashes as its wire name, so a plain
string indexes a mapping of keys, and a scanner sequence stores a plain string
in `protocol` as the member it names. A {class}`~pulserver.design.Protocol`
maps each key to its value in the units of the sequence function's argument: seconds for a
time, the argument's unit for a float, a member of the enum for a
{class}`~pulserver.design.ChoiceParam`. The prescription entries bind no
argument and keep the units of the wire.

The wire carries the same protocol as integer microseconds, values in the
entry's UI unit and, for a choice, the index of the chosen option.
{meth}`~pulserver.design.Protocol.from_wire` and
{meth}`~pulserver.design.Protocol.to_wire` are the only conversions between
the two, and the formatting and parsing functions of
{mod}`pulserver.protocol` are the only conversions between keys and values and
the text of a block. A value block that names no option of a choice is refused
when it is parsed, and a request that names none is invalid when it is given
to {meth}`~pulserver.design.SequencePlugin.validate` as a mapping.
{func}`~pulserver.design.StringListParam`, which builds the enum from option
strings, is deprecated: declare the enum and use `ChoiceParam`.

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

A value block carries `name: value` lines only, a string list as the index of
its chosen option.

An option ({ref}`plugin-options`) is an integer user entry, the index of its
choice. Its mode, `dropdown` with the indices as options (`0|1` for a flag),
marks it as an option; an interpreter shows it as a number, like any user entry:

```text
user36_value: int|dropdown|0|0|1|1||0|1
user36_name: description|Navigator: 0 off, 1 on
```

A `list` call reads only the option entries of the value block it is given, and
lists the plugin at those options; `validate` and `generate` load the plugin at
the options of their request before reading the rest of it against that
listing. An interpreter lists the plugin again when an option entry changes.

The RF blocks follow a reply when the call asks for them, and no block follows
where the evaluation is invalid or states no layout. They are lists of numbers:
each number is ASCII decimal with nine significant digits, the numbers of a list
are separated by single spaces, and each list is one line, so that a reader
takes tokens. `[RfDefinitions]` follows the listing of a `list` call asked with
`rf_definitions`, which evaluates the plugin at its default protocol, with
every explicit saturation band it offers placed, under the scanner limits. Each definition is a `definition` line, then the sample times,
then the real and the imaginary parts of each channel:

```text
[RfDefinitions]
definition <index> <use> <flip_deg> <peak_hz> <bandwidth_hz> <delay_s> <center_s> <duration_s> <channels> <samples>
<time_s> ...
<real> ...
<imaginary> ...
[RfDefinitions End]
```

`index` is the number the runs of a layout name the definition by, from 0 in the
order of first play, and `use` is the RF use of pypulseqpp. `flip_deg` and
`peak_hz`, in degrees and Hz, are those of the first instance with a nonzero
amplitude, and `bandwidth_hz` is the bandwidth that
{func}`pypulseqpp.calc_rf_bandwidth` measures on the sum of the channels, in Hz.
`delay_s` is the delay of the RF event in its block; `center_s`, `duration_s` and
the sample times are in seconds from the start of the event, its delay excluded.
The channels share the sample times. The waveform is scaled to unit peak
magnitude over all channels and samples, with the RF shim applied; the frequency
and phase offsets of the event are playout parameters and are not applied.

`[RfLayout]` follows the value block of a valid `validate` reply asked with
`rf_layout`. The instances are run-length encoded in play order, one `run`
line for consecutive instances of one definition, control and printed
amplitude, and carry no samples:

```text
[RfLayout]
period <s>
run <index> <amplitude> <control|-> <count>
[RfLayout End]
```

`period` is the TR in seconds, over which the instances repeat. The `amplitude`
of a run is unitless: the peak RF amplitude of its instances over the `peak_hz`
the listing states for the definition, so that `amplitude × peak_hz × waveform`
is what an instance plays. The host reads those peaks by evaluating the plugin
at its default protocol as well. A run whose definition the listing does not
state, or states with a peak of zero, carries its amplitude relative to the first
instance of its definition with a nonzero amplitude in the evaluation of the
request, as does every run where the evaluation at the default protocol is
invalid. `control` is the wire name of the entry the amplitude is proportional
to, or `-`. A reader skips the blocks it does not know.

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
repetition <name> <control|-> <period_us> <shape> <amplitude_hz_per_m> <copies> <groups>
[GradLayout End]
```

A `shape` line numbers its shape from 0 in the order of the block, and gives
the number of its corner points and the repetition's duration in µs. The four
lines after it each hold `points` numbers: the corner times in µs from the
repetition's start, increasing from 0, then the gradient along the logical x,
y and z at each corner over the shape's peak, its largest magnitude on any
axis, linear between corners and zero after the last up to `duration_us`. A
shape that plays no gradient is zero. Repetitions whose shapes print alike
share one, so a copy at another amplitude adds no shape. A `repetition` line
gives the name, letters, digits and underscores; the wire name of the protocol
entry its period is, `TR`, or `-` for a period the design sets; the period in µs; the
number of a shape stated before it; the amplitude in Hz/m, which
`amplitude × shape` plays; the copies of a group and the groups of a period,
each at least one. Times and amplitudes
carry nine significant digits and the shapes' values seven, a float32's. A
reader that allocates from the counts can read the block one token at a time:
the corner stream it costs for a repetition is the shape's corners repeated
`copies` times, each copy `duration_us` after the last, then zero until
`period_us / groups` ({meth}`~pulserver.protocol.GradLayoutRecord.corner_points`);
the least TR is `groups` times the least group period that fits.

The layout is a proxy made at the slew rate of the evaluation, and the
stored design's check has the final word. It states what the stored design
plays where `generate` designs at that slew rate: where the evaluation states
a representative sequence, validation lowers the slew rate for nerve
stimulation as `generate` does ({ref}`evaluating-a-protocol`); where it
states none, as `epi3d`, a request is evaluated at the slew rate the last
`generate` of the plugin lowered it to, and until then at the design limits,
so a scan whose design `generate` lowers states the shots of a faster design
until it is validated again. A repetition is stated at its shortest,
whatever the period designed.

(padding-block)=
## TR padding

A scanner that meets a limit by lengthening the TR of a protocol under
*Minimum* TR asks the host for the design at the longer TR. That keeps every
other timing only where the plugin fills a longer TR into the pure delay that
closes each repetition: a balanced SSFP that keeps its echo at the middle of
the TR, or a plugin that lengthens a readout with its TR, moves other timings.
`[Padding]` follows the value block and the layout blocks of a valid
`validate` reply asked with `tr_padding`, before the `[Display]` block, and
says which:

```text
[Padding]
tr_padding: allowed
[Padding End]
```

`allowed` or `none`. The host finds it once per plugin variant, the plugin
file and its options, by designing the plugin's default protocol at the TR it
resolves to and at a slightly longer one: a step of a hundredth of the TR and
at least 100 µs, on the block raster, widened while the plugin plays the same
TR at both (`pulserver.host._padding`). The TR is `allowed`
where both protocols resolve to the same values but the TR and both designs
time every block alike but the closing delays, the pure delays followed by
a block that plays RF or ending their sequence, which either may lack; where
one starts with more blocks, such as dummy repetitions counted in time, those
read nothing out. Amplitudes, phases and frequencies are not compared. A
plugin without an editable TR, or whose default protocol is invalid or cannot
be designed, is `none`. The answer is kept with the loaded plugin, in the
process and, under a warm server, for every call after the first that asks.

A design may also state periods a scanner may lengthen without changing the
TR: the repetition period of a prescan subsequence, such as the spin-echo
field pair of an EPI chain, whose RF power is costed on its own span and not
on the scan TR ({class}`~pulserver.protocol.DesignPeriod`). Each is one line
after `tr_padding`:

```text
[Padding]
tr_padding: allowed
period field_pair 1,2 412000
[Padding End]
```

`period <name> <subsequences> <period_us>`: the name, the zero-based indices of
the files of the `NextSequence` chain that play it, separated by commas, and
the period in µs as the protocol prescribes it, its shortest where it
prescribes none, as a Minimum TR is the plugin's own. A scanner that lengthens
one sends the longer period back as the design limit `design_period_<name>_us`,
scaling from the stated period; the plugin reads it with
{func}`~pulserver.design.design_period`, the design records it as
`DesignPeriod<Name>` in s, and the evaluation states the same period and TR and
a longer scan.

(display-block)=
## Display figures

An evaluation may state figures of its design that a console shows and the
operator does not set ({class}`~pulserver.protocol.Display`): the echo spacing
of an EPI or FSE train, the receive bandwidth across one pixel of the readout
field of view, and the time one frame of a time series or cine takes. A valid
`validate` reply that states any ends with a `[Display]` block, one line per
figure stated:

```text
[Display]
EchoSpacing: <s>
PixelBandwidth: <Hz>
FrameTime: <s>
[Display End]
```

A console reading no block, from an older server or for a figure not stated,
falls back on what it computes itself: the bandwidth over the readout matrix
for the pixel bandwidth, the scan time for the frame time. The pixel
bandwidth is stated where the readout is oversampled, where that fallback
would be too large by the oversampling factor.

