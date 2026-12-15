# IR cache

Implementation of the scanner representation
({doc}`../../explanations/scanner-representation`). The C headers an
interpreter includes are in
[`src/c/include/pulseg/`](https://github.com/pulserver/pulserver/tree/main/src/c/include/pulseg).

## Prescription

A pypulseqpp sequence is written in the logical frame, about the
isocentre. The prescribed field-of-view offset $\mathbf{d}$ reaches the host in
the `fov_offset_x`, `fov_offset_y` and `fov_offset_z` entries of the protocol,
in mm along the logical readout, phase-encoding and slice axes, and
`prescribe` applies it to every file of the chain before
the passes run. No gradient is changed:

- an RF pulse played under a gradient $G$ along an axis of the offset receives
  the frequency offset $G d$, with $G$ in Hz/m, and a phase offset; where the
  gradient varies during the pulse, the remaining phase is added as a phase
  shape;
- a readout receives the frequency and phase offsets, and where the gradient
  varies during it a phase modulation, so that the phase of each sample
  relative to its excitation is $2\pi\,\mathbf{d}\cdot\mathbf{k}(t)$, with
  $\mathbf{k}$ the k-space location of the sample in 1/m;
- blocks labelled `NOPOS` keep the phases they were designed with.

For a block that carries a rotation extension, the offsets follow the
gradients it plays, its rotation included.

The cache carries each readout's frequency and phase offsets, taken at the
middle of its sampling window, and no phase modulation: the scanner
demodulates by the offsets alone. The reconstruction proxy applies the rest
about the window centre, from the readout's k-space and the offset the design
was converted at ({doc}`../../explanations/raw-data`). Where the MRD header states the
object at another position (`fov_offset_mm`), such as one a motion correction
updates, the proxy also applies $2\pi\,\Delta\mathbf{d}\cdot\mathbf{k}(t)$
for the difference, which needs no new cache. The reconstruction then
receives the object at the stated position at the centre of its field of view.
A chain whose stored modulation does not hold one phase per ADC sample is
refused. The rotation of the prescription is not applied to the cache: the
scanner plays it through its rotation matrix, composed after each block's own
rotation. A cache is converted at one offset, so two offsets give two caches
and two designs ({doc}`../../explanations/architecture`).

## Conversion passes

| Pass | Result |
| --- | --- |
| Event deduplication | A library of distinct RF, gradient and ADC definitions, and a per-block instance table recording the definition each block plays and its amplitude |
| Repetition | The repetition of each subsequence and its repetition time (TR): the period pypulseqpp's `Sequence.repetition` finds, from the first block; a subsequence that does not repeat is one repetition, however long |
| Segmentation | The repetition divided into virtual segments at block boundaries the {class}`~pulserver.ir.Grouping` admits |
| Execution stream | The segment instances of the whole scan, in play order |
| Label table | The Pulseq labels in force at every readout, three of which fill the ADC label columns |
| RF statistics | For each RF definition: its transmit channels, flip angle and energy, as pypulseqpp counts them; its duration from the envelope; and the bandwidth and bands of a multiband pulse from its spectrum |
| Gradient statistics | For each gradient definition: the range of amplitudes its instances play; and for each shape it plays, the steepest slew rate, the integrals of the squared waveform and of its squared slew rate, and its first and last values, pypulseqpp's `Sequence.gradient_statistics` over the amplitude of the first event that plays the shape at a non-zero amplitude. A deduplicated file shares one shape between a zero encode and the encodes after it, and an event at zero amplitude has nothing to measure; a shape every event plays at zero keeps none |

### Segmentation rules

The scan is segmented under the limits and rasters of the scanner
(`pypulseqpp.Opts`). A segment boundary may fall where every gradient is
within the grouping's tolerance of zero, judged by the first and last values
each arbitrary gradient's library row stores for the event's edges; a
trapezoid starts and ends at zero. Within the repetition, a boundary falls at
the last such join between a readout and the next RF pulse, and nowhere else
but where the `NOROT` or `PMC` label changes (`find_segments_on_exec_stream`,
`src/cpp/ir/structure.cpp`); a readout is any block whose definition
acquires. The sections pypulseqpp's `Sequence.pack_sections` reads from the
`PACK_START` and `PACK_END` labels reach the pass as each block's section
(`pulseq_file::block_pack_section`): a section is cut at its start and at its
end, each refused unless every gradient is at rest there
(`PULSEG_ERR_SEG_PACK_GRADIENT`), and nowhere inside, where a `NOROT` or `PMC`
change is refused (`PULSEG_ERR_SEG_PACK_ROTATION`); the blocks after a
section are cut as from the repetition's start. The segments of the first repetitions are tiled over the
stream only with a period the sections repeat with, without one straddling a
multiple of it (`packed_sections_tile`); otherwise the whole stream is
segmented at once. The pure delays are then separated: under a sequencer
timing, every pure-delay block at least `pulseg_wait_segment_us` long, and
every one that waits for an input trigger, becomes a one-block segment
wherever it falls (`split_waits_scan`); without one, the pure delays at the
edges of each segment do (`strip_pure_delays_scan`). A packed section's pure
delays stay in it (`grouped_segments`). A segmentation that starts an
instance inside a section or runs one across a section's start or end, as a
navigator split can, is refused (`check_packed_cuts`,
`PULSEG_ERR_SEG_PACK_CUT`). Every pure delay of a file deduplicates onto one
base block, of the length of the first; each pure-delay position of a virtual
segment of several blocks is then pointed at a pure-delay base block of the
length its first instance waits there, one of that length reused or else
appended (`define_pure_delay_lengths`), since a playout times a segment's
blocks, and counts its quiet tail, from their base blocks. A position whose
adjustable instances wait other lengths is a dynamic delay
(`is_variable_delay`), whose length a playout sets per instance. Under the
timing the collection is then walked as
the scan plays it (`pulseg_check_segment_joins`): every active instance's gap
must fall in its quiet tail or in the wait after it, the quiet tail of an
instance that ends on shorter dynamic delays than its definition's being the
shorter one; a section's end is such a join. Every active instance, a
prescan-only subsequence's too, must also end its blocks no earlier than its
digital outputs end plus `trigger_tail_us`, the instance's own shorter delays
counted (`PULSEG_ERR_SEG_OUTPUT_PAST_END`). `pulseg_wait_segment_us` is the
shortest wait segment of the sequencer's timing ({ref}`segment-timing`). A virtual segment is prepared from the RF
and gradient definitions of the blocks of one repetition; a block instance
sets only their amplitudes, frequency and phase offsets and gradient shape,
or, where the blocks carry a rotation, the rotated wave it plays. Every
repetition that plays a virtual segment therefore plays the same RF and
gradient definitions at each position, and the same ADC definition wherever it acquires. A repetition that plays other
definitions, such as a pulse of its own per shot in a repetition pypulseqpp
finds by block duration and the channels played, or that digitises with other
ADC events, plays a virtual segment of its own; a virtual segment with more
than 64 such variants of either kind is refused.

The grouping admits these boundaries beyond the rules above:

- A boundary may fall only where every gradient is within
  `boundary_gradient_hz_per_m` of zero, 100 Hz/m by default.
- The pulses from the repetition's start, or from the first RF pulse after a
  readout, up to the next readout (preparation, excitation, refocusing) play
  in one segment with it. A spoiler after a readout plays in the readout's
  segment. A readout and an RF pulse with no join at rest between them play
  in one segment.
- `split_navigators` adds a boundary around navigator readouts,
  `split_edge_delays` around pure delays that are waits of their own, and
  `split_by_pulses` and `split_by_readouts` between runs that play other RF
  or ADC events.
- `PACK_END` on one block and `PACK_START` on the next make two sections back
  to back; a block carrying both is a section of its own. A pure delay right
  after a section that is no wait of its own ends its segment as its quiet
  tail, and the blocks after it are cut as from the repetition's start.

A pure delay shorter than the shortest wait segment stays a block of the
segment around it: the quiet tail of the segment it ends, the start of the
segment it leads, or a pause between active blocks. The segment holds it at
the length its instances wait there; where they wait different lengths, the
scanner sets that wait per instance.

(segment-timing)=
### Segment timing

A scanner's sequencer takes a gap after every segment instance, waits
included, and plays an active one a short tail past its blocks
({class}`~pulserver.ir.SequencerTiming`). Converted under that timing, a scan
plays the time its file states, or the conversion is refused.

The sequencer ends an active instance early inside its **quiet tail**, the
silence from its last event to its end. An RF pulse counts until the time the
playout keeps busy after it, a readout likewise after its last sample, a
digital output likewise after it ends, a gradient until it returns to zero. A
digital output's busy time must end within its segment, or the conversion is
refused naming the output's block.

A segment that ends on at least the gap, the tail and the sequencer's margin
of quiet tail gives the gap back itself. Otherwise the pure delay after it
gives back the rest together with its own gap, and still waits the
sequencer's least wait. A pure delay is a wait of its own only where it is
long enough to do so whatever ends before it, the least wait plus two gaps and
a tail ({attr}`~pulserver.ir.SequencerTiming.shortest_wait_segment_us`); without
a sequencer timing, every pure delay at a segment's edge is a wait of its
own. A delay that waits for a trigger keeps its time, which is the trigger's.

A segment followed at once by the next with too little silence at its end is
refused, naming the segment, the file block it ends on, what its silence
counts from and how much is missing. Such a train plays as one segment where
its joins are under a gradient or it is a packed section, or each segment ends
on enough silence, as every design made under the sequencer's limits does at
the end of each repetition, its shortest TR included. The end of a packed
section is a boundary like any other: the section, with a shorter pure delay
after it as its quiet tail, ends on enough silence, or the wait after it gives
the gap back. `played_time` walks the scan the same way.

### Vendor configuration

The grouping and the number formats the cache is written in belong to the
interpreter. It states them in a vendor file and names it with `ir_vendor_file`
in the limits it sends:

```text
[Grouping]
boundary_gradient_hz_per_m: 100
split_by_pulses: true
split_by_readouts: true
split_navigators: true
split_edge_delays: true
[Grouping End]
[VendorProfile]
grad_sample: float32 0
...
[VendorProfile End]
```

A sequencer that can start a segment under a gradient states a large
`boundary_gradient_hz_per_m`; one that inserts switching time at every
boundary sets `split_edge_delays: false` to keep segments few. The
`[VendorProfile]` block gives each waveform and amplitude as a float or as an
integer with its step, so a sequencer that plays integers converts nothing
while it plays. The `ir_wave_` limits state the waveform memory the waves are
laid out for ({class}`~pulserver.ir.WaveBudget`) and the `segment_` limits the
sequencer's timing. Every field must be stated, and
{func}`~pulserver.ir.read_vendor` refuses a file that leaves one out.

### Rasters

The cache is laid out on the scanner's rasters, whatever the file's. Before
the libraries reach the conversion (`conversion_payload`,
`src/pulserver/ir/_source.py`), each file raster is checked to be a whole
multiple or a whole fraction of the scanner's, and every time that places an
event or ends a block, which no resampling can move, to lie on the scanner's
raster: an event's delay, a trapezoid's rise, flat and fall times, the corners
of an extended trapezoid and of an RF pulse given at time points, the span of
an arbitrary gradient or a sampled RF pulse (for one whose time shape states
its dwell, up to its last point rounded up onto the file's raster, as
pypulseqpp counts it), a block's duration and a trigger's delay and duration;
the first of each kind is refused naming its block. An RF time shape that
places one point at the centre of each dwell interval from the pulse's start
states a sampled pulse; any other gives corners joined by straight lines.

Every sampled RF pulse off the scanner's RF raster, by the file's raster or by
its time shape's dwell, is then evaluated at the centres of the scanner's
raster intervals on its complex samples joined by straight lines, each pTx
channel over the shared time base; every arbitrary gradient off the scanner's
gradient raster on its raster-centre samples joined by straight lines from its
first value at its start to its last at its end, the line pypulseqpp's
gradient models integrate. An RF pulse given at time points and an extended
trapezoid keep their corners, counted in the scanner's rasters: a reader gets
the pulse's corners from `pulseg_get_rf_time_us`, with the block's
`rf_uniform_raster` 0, and a pTx pulse's time shape repeats them per channel.
Each row keeps the design's amplitude, which bounds the resampled samples, and
the payload states the scanner's rasters, which the cache stores. A wave
starts at its first event's start rounded up onto the playout's raster, as a
gradient that is not a wave is placed (`pulseg__wave_cover`); after the checks
above both are on it.

### RF statistics

The spectral statistics are measured by pypulseqpp's
`calc_rf_bandwidth` when the chain is read, with the Pulseq recipe of the width
at half the spectral peak; a band is a run of the spectrum above 30 % of its
peak, and its offset is measured from the carrier. A dynamic pTx pulse holds
its channels one after another over one time base. Its channel count is
pypulseqpp's `Sequence.rf_channels`: the number of samples at its first sample
time, when the times are that many identical copies. Its flip angle is
pypulseqpp's `Sequence.rf_flip_angles`, the channels' integrals summed
coherently, the flip where every channel has unit, in-phase sensitivity; the
envelope for the power statistics is the root sum of squares of the channels.
The energy is held as the integral of the squared envelope scaled to unit
peak, in seconds: pypulseqpp's `calc_rf_power` energy, the integral of
$|b_1|^2$, over its peak power, both summed over the channels.

### Offsets, labels and rotations

A pulse a file leaves unlabelled takes the use pypulseqpp detects for it when
the chain is read. RF and ADC frequency and phase offsets are stored absolute:
the ppm offsets are resolved on the host, at the gamma and B0 of the call's
limits, by pypulseqpp's `SequenceLibraries.absolute_offsets`. The labels
and flags in force at each block, with `PMC` in force from the first, are
pypulseqpp's `Sequence.evaluate_labels`, and the blocks that set `TRID` are
those `Sequence.label_blocks` lists; the rotation and RF shim a block
plays are `Sequence.block_rotations` and `Sequence.block_shims`. A segment
position records whether the scanner may move its excitation at run time by a
carrier offset alone: every instance plays its RF pulse under one gradient,
steady from the pulse's first sample to its last as
`Sequence.rf_gradients` finds it, in a block without a rotation.
`label_column_map` selects the three labels the
interpreter records per readout, as indices in the order SLC, PHS, REP, AVG,
SEG, SET, ECO, PAR, LIN, ACQ.

## Checks

The checks of {func}`~pulserver.ir.check_limits` are introduced in
{doc}`../../explanations/safety-checks`; this section states their thresholds.

### Mechanical resonance

A gradient train is read on the physical axis it plays on, over a window of
`RESONANCE_WINDOW` (20 ms): a train shorter than the window drives a band
less. A band whose table states no amplitude is held to `RESONANCE_FLOOR`
(8 mT/m). A stated amplitude is read as an echo-spacing lockout reads it: the
band is refused when it holds a line above 6 mT/m while the axis's gradient
exceeds the amplitude. A window that exceeds a band is read again over 80 ms;
a steady line that then lies outside the band, at 80 % of its amplitude or
more, is leakage through the short window and is not refused.

### Nerve response

A ramp of amplitude step $\Delta G$ at slew rate $S$ gives a response
$A\,S/(S+x)$ with $x = \Delta G/c$ and $A = x/b$, for rheobase $b$ and
chronaxie $c$. One reading therefore fixes the response of one ramp under the
nerve model, and two readings fix it for any waveform whose response follows
that law. The slew-rate search of the design calls uses this to choose the
lower slew rate from the response it measured.

## Waves

A playout prepares the gradient events of each segment position once, before
the scan, and each segment instance sets only their amplitudes. Two kinds of
position cannot be played that way. A rotation extension turns a block's
gradients within the logical frame, so the waveform each axis plays combines
the block's three gradient events. And where the instances of a position play
a gradient definition or shape other than the one its events are prepared
with, as the interleaves of a spiral drawn as distinct shapes do, no amplitude
makes the prepared event play them. At both, a block plays one waveform per
axis from waveform memory: a wave. Logical axis $o$ plays

$$
g_o(t) = \sum_d c_{od}\, w_d(t), \qquad c_{od} = R_{od}\, a_d,
$$

with $R$ the block's rotation, the identity for a block without one, $a_d$ the
amplitude of the event on axis $d$, and $w_d$ its waveform normalised to a
largest magnitude of one. Each axis plays on its own gradient board at its own
amplitude, so two blocks play the same waveform on axis $o$ whenever their
weights $c_{o\cdot}$ are proportional, the factor carrying the polarity. The
conversion keeps one wave per subsequence for each distinct set of event
definitions and shapes and, on each axis, the direction of $c_{o\cdot}$
scaled to one on its largest entry, with directions whose entries round to the
same multiple of $10^{-4}$ taken as equal. The wave is normalised on each axis
to a largest magnitude of one.

A spoke turned in the plane therefore plays one wave at every angle: on each
axis only one logical axis reaches it, and the turn moves into the
amplitudes. A partition lobe scaled per partition plays one wave on its axis.
An interleaf that drives two logical axes with different shapes, turned in
the plane, mixes them in a ratio that changes with the angle, and plays a wave
per angle.

At every segment position where an instance carries a rotation other than
the identity, or plays a gradient the position's events are not prepared
with, each block with a gradient event plays its wave on each axis at its own
amplitude there, $c_{ok}/c'_{ok}$ times the wave's largest magnitude, with
$c'$ the weights the wave was laid down with and $k$ their largest entry on
that axis, and the scanner applies the
prescription's rotation alone, or no rotation under `NOROT`. Each such
position records the number of points of the longest wave it plays, and the
span of time the waves cover. Every wave a position plays, and every position
a wave plays at, is given the union of those spans, so that the waves one
position plays all cover one interval and a playout can prepare one waveform
of that length for it.

A wave that combines trapezoids and arbitrary gradients with time shapes is
piecewise linear through the union of their corner times, which reproduces
each event exactly. A wave that combines an arbitrary gradient on the gradient
raster is evaluated at the centres of that raster, across the span of all its
events, and holds its first and last values over the half intervals at its two
ends, which keeps the area of every event whose corners lie on the raster.

A playout holds the waves in waveform memory it sets aside for them on each
gradient axis. How much memory, on what raster, how fast it loads a sample and
how far its loading may run ahead of the playout are its budget
({class}`~pulserver.ir.WaveBudget`). The conversion lays the waves out for the
budget it is given ({func}`~pulserver.ir.plan_waves`), and the cache carries
the layout, with the budget it was made for, where both stages of a playout
read it (`pulseg_get_wave_plan`); a playout with another budget refuses it. A
wave, or a slot, occupies the intervals of the playout's gradient raster that
cover its span, sampled at their centres (`sample_wave`),
on the axes it drives. Where every wave fits at once, each is loaded before the
scan and an instance only selects it. Otherwise each segment position that
plays waves holds a ring of $K$ slots; the $n$-th instance of a segment in the
scan plays slot $n \bmod K$, loaded while the instances before it play. Given
the time the playout takes to load one sample, that loading is checked on the
playout's timeline, scaled by the share of it the loading may take. The scan
starts with its first instance's waves loaded. The waves of each later
instance are loaded one instance after another, from once the instance $K - 1$
before it has started, and have to be loaded before it starts: with two slots,
while the instance before it plays; with more, from further ahead. A chain
whose waves fit neither layout, or an instance of which cannot be loaded in
time, is refused at conversion.

## Playout stages

The C library runs both stages of a playout over a backend the playout
provides (`pulseg_playout_prepare` and `pulseg_playout_scan`, in
`pulseg_playout.h`). The order of the calls and the values they carry are the
library's, so every playout built on it plays a chain alike; what each call
does to the hardware is the backend's.

The first stage needs the definitions and the layout of the waves alone. It
reserves the memory the layout gives the waves, hands the backend each segment
and each of its positions, with the span that position's waves cover and,
where they are streamed, its ring of slots, and loads the waves a resident
layout holds.

The second stage walks the execution stream one segment instance at a time.
It sets the instance's rotation, the prescription's or none under `NOROT`, and
whether it waits for a physiological trigger, and on which input
(`pulseg_get_instance_trigger_channel`, which a playout that walks the stream
itself calls at each instance's first block). Both follow the instance's own
blocks: a virtual segment is shared by instances that differ in either, a
trigger delay and a plain delay for one, so the definition cannot say. For
each block it loads the
block's wave into the slot the instance plays where the waves are streamed,
and sets the block's registers: the RF amplitude, phase and frequency offsets
and shim, the gradient amplitudes or the wave and its amplitudes, the ADC
frequency and phase offsets, and the digital output. Then it starts the
instance.

The receive-gain calibration prescan plays one subsequence from its start to
the segment instance that completes the readouts its sequence declares
(`NumGainCalibrationReadouts`). A readout whose block carries the `NOPRESCAN`
label plays without being acquired and is not counted, so a multi-echo
sequence calibrates on its first echo. The count ends with a repetition, so the gain
is set on whole repetitions of the scan; the conversion refuses one that ends
inside a repetition, and takes the readouts through the first repetition that
acquires when the sequence declares none. It waits for no trigger and
drives no digital output, and every gradient whose amplitude varies across
repetitions, a phase encoding for instance, plays at zero, as does a wave any
of whose logical axes varies. An RF pulse whose frequency offset varies across
repetitions, the slices of a stack, plays at the mean offset over them, as a
scanner calibrates on one slice. Both are kept per position within the
repetition, as the gradient flags are, and reported on the block instance
(`rf_freq_variable` and `rf_freq_mean_hz`). The offsets are those of the
cache, the field-of-view offset included, so the mean is the centre of the
positioned stack.

A scanner sets one receive gain for the whole scan from what its prescan
acquires, and on a parallel-transmit system a channel must be driven as hard
as the scan drives it before the scan. Both come from one subsequence the host
generates (`ir.receive_calibration_sequence`) and appends to the chain after
the user's files, which keep their indices. The cache marks it `prescan_only`
(`pulseg_subseq_info.prescan_only`): a playout plays it in the prescan and
never in the scan.

In a parallel-transmit chain it opens with a tour: for every transmit channel,
the RF block that drives it hardest anywhere in the chain (the RF amplitude
times the channel's waveform peak and shim magnitude; a single waveform with no
shim drives every channel), with its blocks up to the next RF pulse, then, where
its RF energy over its duration exceeds the highest mean RF power of any file
of the chain, a rest that brings it down to that power, of at least 1 ms
(`SHORTEST_REST`): a pure delay played as a segment of its own must last that
long for a sequencer to take it.
A pulse is its RF definition and amplitude, with its shim; the phase and
frequency that RF spoiling changes from play to play are not part of it. Where
exactly one file reads out and it repeats with the same RF amplitudes, the
prescan then calibrates on that file from its start, the scan's own steady
state, the tour's readouts play under `NOPRESCAN`, labelled on its first block,
and the subsequence is the tour alone, or is not generated without parallel
transmit. A single file that reads out without repeating calibrates on itself
too where it lasts at most `RECEIVE_CALIBRATION_WHOLE_FILE_S` (60 s): it is
one repetition played once, a single slice or a single shot, and stands for
itself as the repetition of a repeating file does. A longer one stands for
itself too where the excitation the calibration would play does not start and
end with every gradient under `REST_GRADIENT`, the conversion's segment-boundary
threshold: a train whose blocks join on a gradient, a bridged 2D balanced SSFP
slice, has no part a prescan can play apart. In a chain of several reading
files the same excitation is widened instead to the nearest joins at rest
either side, a whole frame of a balanced train that rests between frames.
Otherwise no repetition stands for the scan, and the tour is followed
by the calibration, and the tour's readouts set the gain with the
calibration's: a parallel-transmit pulse a prescan plays without acquiring
still distorts in the scan. The calibration is the excitation scoring highest on the sine of its flip angle, capped at 90
degrees, times the thickness it excites (the RF bandwidth over the slice-select
gradient, a head coil's 0.3 m without one), with its blocks up to the next
excitation, every gradient that varies across the file's repetitions at zero,
played twice, each after a 3 s rest. From relaxed magnetization a readout
carries at least the signal of any readout of the scan its excitation
outscores, since a steady state, spoiled or balanced, never exceeds the
equilibrium magnetization times the sine of its flip.

Every block of the subsequence is one the scan plays, at the scan's amplitude,
so it drives no channel harder than the scan, and it is checked and costed like
any subsequence. `pulseg_get_receive_calibration` names the subsequence a
prescan calibrates on and the prescan-only one it plays first, if any;
`pulseg_get_channel_drives` reports the largest drive each transmit channel
receives in the scan or in a prescan, so a playout can check that its prescan
drives every channel as hard as the scan and none harder.

Waveform memory holds samples of the type and scale a scanner build defines
before it includes the library: `PULSEG_WAVE_SAMPLE`, the type;
`PULSEG_WAVE_FULL_SCALE`, the sample at the peak of a waveform normalised to
unit peak; `PULSEG_WAVE_PHASE_FULL_SCALE`, the phase in radians that sample
plays on a phase waveform; and `PULSEG_WAVE_QUANTIZE`, which turns a scaled
value into a sample. A wave, an arbitrary gradient shape or an RF magnitude is
normalised to unit peak, scaled, and clamped to the full scale
(`pulseg_wave_samples`); its physical scale is the amplitude each block plays
it at. A phase is wrapped into $[-\pi, \pi)$ before it is scaled
(`pulseg_phase_samples`). The defaults are single-precision samples at a full
scale of one, and a phase full scale of $\pi$.

{func}`~pulserver.ir.playout` runs both stages over a backend that plays
nothing and records what each stage hands it, with a model of the waveform
memory. The test suite holds every block the record plays, the events its
position prepared at the amplitudes the scan loop set or the samples its wave
read from memory, to the block {func}`~pulserver.ir.played_blocks` resolves; checks
that no load writes over memory the instance in play reads; and compiles both
stages into the 32-bit scanner reader, which plays the same instances and
waves as the host and, built with 16-bit samples, loads the same waves scaled
to that type.

(heaviest-repetition)=
## Heaviest repetition

A scanner evaluates its gradient-heating model on the gradients of two
stretches of each subsequence, each as if played without end against its own
duration (`gradient_stretch`,
`pulseg_get_gradient_stretch`). A stretch is the run of whole segment instances
from one instance's start until they last the subsequence's hyper-repetition,
or `PULSEG_STRETCH_US`, 10 s, where that is shorter, or to the subsequence's end
where it comes first, each block at its played duration, a pure delay at its
instance's. The hyper-repetition is the shortest run of repetitions whose
durations repeat over the whole subsequence, a last run cut short allowed
(`hyper_copies` and `hyper_us` of `pulseg_get_tr_timing`, from the prefix
function of the repetitions' durations in us): one repetition where all last
the same, five for a five-slice packet whose last slice carries the pad, all of
them where they do not repeat. Where it is one repetition, the second stretch
is the heaviest repetition itself.

| Stretch | Start |
|---|---|
| `PULSEG_STRETCH_HEAVIEST` | Of the instance starts whose stretch lasts that long, the one of largest $E$, the earliest on a tie; the subsequence's start where none does |
| `PULSEG_STRETCH_HEAVIEST_REPETITION` | The instance holding the start of the repetition of largest $E$, of those the execution stream holds from its first block, the earliest on a tie |

$$
E = \int \lVert \mathbf{g}(t) \rVert^2 \, dt
$$

sums, over the blocks and their gradient events, the square of each event's
amplitude times the integral of its normalised waveform's square, which a
rotation leaves unchanged, so neither choice depends on the blocks' rotations.
The first stretch is found by sliding its end ahead of its start over the
instances, each walk passing over the stream once. The second holds a short
burst the first averages out; the host's sound pressure check
(`pypulseqpp.safety.check_spl`) chooses the same repetition. Each block plays
at its own amplitudes and with its own shapes and rotation, or through its
wave: a waveform that plays, not an envelope of several. The gradients are
joined over the blocks as corner points on one timeline, along the logical
axes and linear in between; the prescription's rotation takes them to the
physical axes, and a model that needs them on a raster samples them at the
centres of its intervals (`pulseg_sample_corner_points`).

The same rule picks the repetition a gradient layout states
({ref}`grad-layout`): `heaviest_repetitions` segments the
sequences an evaluation designed, as the conversion does but writing no cache
and measuring no RF pulse, and returns, per subsequence, the corner points of
the repetition the second stretch starts at, over its own blocks only
(`pulseg_get_heaviest_repetition`).

## RF averaging span

A scanner holds SAR and its RF amplifier to averages over windows, such as
10 s and 6 min. `pulseg_get_rf_window` gives the span of a subsequence a
window is costed over, and the plays of each pulse of the repetition in it,
each play at its block's start and weighed by the energy the caller gives its
pulse. The span is costed over its own duration.

| Subsequence | Span |
|---|---|
| Its hyper-repetition repeats and is shorter than the window | One hyper-repetition from the start, which plays at the subsequence's mean power; a window-long span would add up to one repetition's energy at its edges. Weighed by `pulseg_get_rf_array`, which takes each pulse at the worst repetition instance, the repetition of largest $\sum A^2 P$, every repetition in it plays as that instance |
| No longer than the window | The whole subsequence |
| Otherwise | Of the window-long spans starting at a play or ending at the subsequence's end, the one of most energy, the earliest on a tie; plays are costed by count, so unlike a gradient stretch it is not widened to whole segment instances |

## Differences from PulSeg 2.1-alpha

| Aspect | PulSeg 2.1-alpha | pulserver |
| --- | --- | --- |
| Segment boundaries | `TRID` labels (§4.2) | The {class}`~pulserver.ir.Grouping` within the repetition, and `PACK_START`/`PACK_END` |
| `TRID` | Identifies an instance's virtual segment | Carried per block; places no boundary |
| Periodicity | Not in the model | From pypulseqpp; encodes the stream |
| Multishot gradient variants | Shot variants chosen by `gradient_shot_index` | Each block instance names the shape its arbitrary gradient plays |

## Cache file

The cache has the name of the first sequence file with its extension replaced,
`.pseg` by default. It is divided into sections that a consumer loads
independently. The pulse-generation stage of a playout reads the
definitions, their waveforms, the waves and their layout, and the gradients of
each subsequence's stretches; the scan loop also reads
the per-block instances, the rotations and the execution stream, whose size
scales with the scan length. Integer and float fields are 4 bytes. The byte
order is recorded in the file, and a reader on a machine of the other byte order swaps on load. A
cache whose format version differs from the reader's is rejected rather than
read in part. The version's revision is raised whenever the conversion changes
what a cache holds, whether or not the layout changes, so a cache an earlier
build converted is refused rather than played with the values that build
computed. A design store identifies every design, an imported chain included,
by the versions and Python files of pypulseqpp and pulserver
({doc}`../../explanations/architecture`), so the host converts a design again
under a new release instead of serving the cache it stored under the last.

A cache may be tagged with a vendor code (`PULSEG_VENDOR_*`), which selects the
reader built for that vendor. {func}`~pulserver.ir.segmentation` reports the
subsequences, segments and readouts of a sequence, computed from the chain or
loaded from a vendor-neutral cache.

## Host playback (`ir.played_blocks`)

{func}`~pulserver.ir.played_blocks` loads a cache with the C library and walks its
execution stream with the cursor, resolving each block by its own instance:
its duration, the RF and ADC frequency and phase offsets, the RF use, the ADC
window, the gradient amplitudes and the wave, and, on request, the RF and
gradient waveforms each instance plays. With it the cache is compared with the
file it was converted from, without a scanner: the test suite holds every
played block of each fixture to the block its file designs, every wave to the
block's gradients turned by its rotation, and the trajectory the waveforms
trace to the one the file designs ({doc}`virtual-scanner`). It also holds the
waveforms {func}`~pulserver.ir.playout` records through both stages of a
playout to the cursor's, bit for bit.

(c89-reader)=
## C89 reader and C++ passes

The IR is built by C++ passes in `src/cpp/ir/`, which run only on the host:
the segmentation, the waves, their layout in a playout's waveform memory and
each subsequence's stretches. The cache reader and writer, the
accessors a playout uses to walk the loaded collection, and the two stages of a
playout are compiled into the interpreter, whose vendor toolchains accept ANSI
C. They are therefore C89, in `src/c/`, and call nothing in `src/cpp/`. The
test suite compiles `src/c/` as a scanner build does, 32-bit and vendor-tagged, and reads
back a cache written on the host.

