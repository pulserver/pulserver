# IR cache

This page specifies the conversion, segmentation, playout and binary
format of the scanner representation
({doc}`../explanations/scanner-representation`). The interpreter's C
headers are in
[`src/c/include/pulseg/`](https://github.com/pulserver/pulserver/tree/main/src/c/include/pulseg).

## Prescription

A pypulseqpp sequence is designed in logical coordinates about the
isocentre. The protocol entries `fov_offset_x`, `fov_offset_y` and
`fov_offset_z` specify the field-of-view offset $\mathbf{d}$ in mm
along the logical readout, phase-encoding and slice axes, respectively.
The host applies this offset to each Pulseq file with `prescribe`
before IR conversion, without modifying gradient waveforms.

- For an RF pulse in the presence of a constant gradient $G$ along an
  offset axis, prescription applies the frequency offset $Gd$ and a
  phase offset, with $G$ in Hz/m and $d$ in m. For a varying gradient,
  the remaining phase is included in the RF phase shape.
- For an ADC event, frequency and phase offsets and (for a varying
  gradient) phase modulation are specified such that the phase of
  each sample relative to its excitation is
  $2\pi\,\mathbf{d}\cdot\mathbf{k}(t)$, with $\mathbf{k}$ in 1/m.
- Blocks labelled `NOPOS` retain their original phases.

For blocks with a rotation extension, prescription computes the offsets
from the actual rotated gradients. The IR cache stores the frequency and
phase offsets of each readout, evaluated at the centre of its sampling
window, but no phase-modulation waveform. The scanner demodulates using
the offsets alone; the reconstruction proxy applies the residual phase
relative to the window centre from the readout's k-space trajectory and
the design offset ({doc}`../explanations/raw-data`). If the MRD header
specifies a different object position (`fov_offset_mm`), for example after
prospective motion correction, the proxy also applies the phase
$2\pi\,\Delta\mathbf{d}\cdot\mathbf{k}(t)$ corresponding to the change
in offset. No new cache is required, and the reconstructed object at
that position is centred in the field of view.

Conversion rejects a chain whose stored phase-modulation waveform
does not define one phase value per ADC sample. The cache does not include
the prescribed orientation: scanner execution composes the prescription
rotation matrix after the block's own rotation. Conversion does depend
on the prescribed field-of-view offset; different offsets give distinct
caches and design identifiers ({doc}`../explanations/architecture`).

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

Segmentation uses the scanner's limits and time rasters
(`pypulseqpp.Opts`). A boundary is allowed where all gradient
amplitudes are within the grouping tolerance of zero. For arbitrary
gradients the boundary gradient values are taken from the event's
first and last values in the library; trapezoids start and end at zero.
Within a repetition, the segmentation pass selects the last admissible
block junction between a readout and the next RF pulse, and boundaries
where the `NOROT` or `PMC` label changes
(`find_segments_on_exec_stream`, `src/cpp/ir/structure.cpp`).
Here a readout is a block containing an ADC event.

The packed sections determined by pypulseqpp's `Sequence.pack_sections`
from the `PACK_START` and `PACK_END` labels are supplied as a per-block
section identifier (`pulseq_file::block_pack_section`). A packed
section must start and end at zero-gradient boundaries
(`PULSEG_ERR_SEG_PACK_GRADIENT`) and cannot be subdivided. A change
in `NOROT` or `PMC` inside a packed section is rejected
(`PULSEG_ERR_SEG_PACK_ROTATION`). Segmentation after a section uses the
same rule as at the beginning of a repetition. The virtual segments
calculated for the first repetitions can be tiled over the stream only
if the packed sections repeat with the same period and do not straddle
a period boundary (`packed_sections_tile`). Otherwise, the entire
stream is segmented directly.

Pure delays are then separated from active segments. When sequencer
timing is specified, each pure-delay block at least
`pulseg_wait_segment_us` long and each block waiting for an input trigger
become one-block segments (`split_waits_scan`). Without that timing,
pure delays at segment edges become one-block segments
(`strip_pure_delays_scan`). Delays within a packed section remain in
that section (`grouped_segments`). Any segmentation that starts a
segment instance within a packed section or crosses one of its boundaries,
as may occur when splitting navigators, is rejected (`check_packed_cuts`,
`PULSEG_ERR_SEG_PACK_CUT`).

In event deduplication, all pure-delay blocks of a file initially share
the base block of the first delay. `define_pure_delay_lengths` then
assigns each delay position of a multiblock virtual segment a pure-delay
base block whose duration matches the corresponding position of the
first instance. It reuses any base block with that duration or appends
one as needed. This is required because the playout calculates each
segment's block timing and quiet tail from its base blocks. A position
whose adjustable instances have distinct durations is a dynamic delay
(`is_variable_delay`); the playout specifies its duration for every
instance.

With sequencer timing, `pulseg_check_segment_joins` traverses the
execution stream and checks that every active instance's gap is
accommodated by its quiet tail or the subsequent wait. When shorter
dynamic delays occur at the end of an instance, the quiet tail is
calculated using the actual (shorter) timing. A packed-section end is
also a join subject to this check. Every active instance, including
those of prescan-only subsequences, must end no earlier than the end of
any digital output plus `trigger_tail_us`, accounting for its own
shorter delays (`PULSEG_ERR_SEG_OUTPUT_PAST_END`).
`pulseg_wait_segment_us` gives the shortest permissible wait segment
under the sequencer timing ({ref}`segment-timing`).

A virtual segment is prepared from the RF and gradient definitions of
the blocks of one repetition. Its block instances supply amplitudes,
frequency and phase offsets, gradient shape and (for rotated gradient
blocks) the corresponding wave. Repetitions sharing a virtual segment
therefore use the same RF and gradient definitions at each position,
and the same ADC definition wherever acquisition occurs. Repetitions
with different definitions (e.g. shot-dependent RF pulses in a
period detected by pypulseqpp from block duration and active channels)
or different ADC events use distinct segment variants. More than 64
variants of either kind for a virtual segment are rejected.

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

The scanner sequencer requires a gap after each segment instance,
including waits, and continues an active segment for a specified tail
after its blocks ({class}`~pulserver.ir.SequencerTiming`). The
conversion accommodates these intervals within the specified block
timings; otherwise, it rejects the sequence.

An active instance is terminated early during its **quiet tail**, the
event-free interval between its last event and the end of its segment.
The required quiet tail is measured from the end of the last RF pulse,
ADC event or digital output plus its respective busy time, or from the
return of the gradient to zero. A digital output whose busy interval
extends beyond the segment causes a conversion failure with its
Pulseq block index identified.

A segment can accommodate the gap internally if its quiet tail is at
least the sum of the gap, the tail and the required quiet-time margin.
Otherwise, the following pure delay must accommodate the remaining gap
and its own gap, while retaining at least the sequencer's minimum
wait. To support this in every case, a pure delay is converted to an
independent wait only if it lasts at least the minimum wait plus two gaps
and a tail
({attr}`~pulserver.ir.SequencerTiming.shortest_wait_segment_us`).
In the absence of sequencer timing, all pure delays at segment edges
are independent waits. A wait for an input trigger retains its time,
which is determined by the trigger.

If adjacent segments provide insufficient event-free time at the join,
conversion fails and reports the segment, its final Pulseq block,
the event from which quiet time was calculated and the missing interval.
A train without sufficient time at the internal joins may form a single
segment if the internal junctions occur with nonzero gradients or
if the train is marked as a packed section. Otherwise, each repetition
must reserve the required interval (included in the designed minimum TR
when using the sequencer limits). The end of a packed section is an
ordinary join: it must include enough quiet time, possibly from a short
pure delay, or be followed by a sufficiently long wait.
`played_time` computes execution time using the same rules.

### Vendor configuration

The interpreter specifies the grouping rules and cache numeric
representation in a vendor file referenced by `ir_vendor_file` in
its limits:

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

A sequencer capable of starting a segment with nonzero gradients can
increase `boundary_gradient_hz_per_m`. A sequencer with switching
overhead at each boundary may disable `split_edge_delays` to reduce
the number of segments. The `[VendorProfile]` block defines the
numeric representation of each waveform and amplitude: float or
integer with a quantization step. An integer representation avoids
numeric conversion during playout. The `ir_wave_` limits specify the
waveform memory layout budget ({class}`~pulserver.ir.WaveBudget`),
and the `segment_` limits specify sequencer timing. Every field in
the vendor file is required; {func}`~pulserver.ir.read_vendor`
rejects omissions.

### Rasters

IR conversion uses the scanner's time rasters, independently of the
rasters in the source Pulseq file. Before constructing the conversion
payload (`conversion_payload`, `src/pulserver/ir/_source.py`), the
host verifies that each file raster is an integer multiple or fraction
of the scanner raster. Event and block timing, which cannot change
during waveform resampling, must also be on the corresponding scanner
rasters: event delays; trapezoid rise, flat and fall times; corner times
of extended trapezoids and time-shaped RF pulses; spans of arbitrary
gradients and sampled RF pulses (for a sampled RF time shape, the last
point rounded up to the file raster as in pypulseqpp); block durations;
and trigger delays and durations. For each kind of violation, the first
offending block is reported. An RF time shape containing one point at
each dwell-interval centre from the pulse start represents a sampled
pulse. Other RF time shapes specify corners joined by straight lines.

Sampled RF pulses with sample times off the scanner RF raster are
resampled by linear interpolation of their complex amplitudes at
scanner raster interval centres, using a common time base for all
pTx channels. Arbitrary sampled gradient waveforms are interpolated
linearly between raster-centre samples, extending from their first
value at the start to their last value at the end, following the
pypulseqpp gradient model. Time-shaped RF events and extended
trapezoids retain their original corner times expressed on the scanner
rasters. RF corner times are available through
`pulseg_get_rf_time_us` with `rf_uniform_raster` set to 0; a pTx
pulse repeats the time shape for each channel.

Each library row retains the amplitude of the original event, which
bounds the resampled samples. The payload supplies the scanner rasters
stored in the cache. A wave starts at the start of its first event rounded
up onto the scanner raster, consistently with the placement of non-wave
gradient events (`pulseg__wave_cover`). After timing checks, both event
starts already lie on that raster.

### RF statistics

The pypulseqpp function `calc_rf_bandwidth` calculates spectral statistics
when the chain is read. It uses the Pulseq convention of the spectral
full width at half maximum; a band is a continuous region exceeding
30 % of the spectral peak, with offset measured relative to the carrier.
Dynamic pTx pulses use consecutive channel waveforms on a common time
base. pypulseqpp's `Sequence.rf_channels` determines the number of
channels from the number of samples at the first time point, when the
time vector consists of identical repeated channel vectors.
`Sequence.rf_flip_angles` computes the flip angle by coherently summing
the channel integrals (unit, in-phase transmit sensitivity).
The root sum of squares of the channel waveforms defines the envelope
for the power statistics. The cache stores the energy of the envelope
normalized to unit peak amplitude, in seconds: the integral of
$|b_1|^2$ divided by its peak power, with both quantities summed over
channels (`calc_rf_power`).

### Offsets, labels and rotations

For an RF event without an explicit use, conversion uses the value
inferred by pypulseqpp when the chain is read. RF and ADC frequency and
phase offsets are stored in absolute units, with the ppm terms resolved
at the gamma and B0 specified by the interpreter's limits
(`SequenceLibraries.absolute_offsets`). `Sequence.evaluate_labels`
provides the labels and flags active at each block, with `PMC` active
from the start. `Sequence.label_blocks` identifies blocks setting
`TRID`, and `Sequence.block_rotations` and `Sequence.block_shims`
provide block rotations and RF shims.

A segment position records whether its RF excitation can be translated
during scanner execution using only a carrier-frequency offset. This
is possible if every instance uses an RF pulse under a constant
gradient throughout the pulse samples, identified by
`Sequence.rf_gradients`, in an unrotated block.
`label_column_map` selects three labels for the interpreter to record
per acquisition, using indices in the order SLC, PHS, REP, AVG, SEG,
SET, ECO, PAR, LIN, ACQ.

## Checks

The checks of {func}`~pulserver.ir.check_limits` are introduced in
{doc}`../explanations/safety-checks`; this section states their thresholds.

### Mechanical resonance

The mechanical-resonance check evaluates the gradient on each physical
axis using a time window of `RESONANCE_WINDOW` (20 ms). For shorter
trains, the excitation of the band is reduced. If a band specification
omits an amplitude threshold, the check uses `RESONANCE_FLOOR` (8 mT/m).
Otherwise a violation requires both a spectral line in the band above
6 mT/m and an axis gradient amplitude exceeding the specified threshold,
consistent with an echo-spacing lockout. When the 20 ms window exceeds
the band threshold, the spectrum is reevaluated over 80 ms. A steady
spectral line outside the band with at least 80 % of the amplitude
is classified as short-window spectral leakage rather than as a band
violation.

### Nerve response

A ramp of amplitude step $\Delta G$ at slew rate $S$ gives a response
$A\,S/(S+x)$ with $x = \Delta G/c$ and $A = x/b$, for rheobase $b$ and
chronaxie $c$. One reading therefore fixes the response of one ramp under the
nerve model, and two readings fix it for any waveform whose response follows
that law. The slew-rate search of the design calls uses this to choose the
lower slew rate from the response it measured.

## Waves

During preparation, the playout initializes the gradient events at each
segment position. At execution, segment instances normally need only
specify event amplitudes. Exceptions occur when a block rotation mixes
gradients across logical axes, or when instances at the same position use
distinct gradient definitions or shapes (e.g. spiral interleaves with
different shapes). In these cases each affected block uses one waveform
per gradient axis from waveform memory, termed a *wave*.

Logical axis $o$ plays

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

The C library implements two playout stages using a scanner-supplied
backend (`pulseg_playout_prepare` and `pulseg_playout_scan` in
`pulseg_playout.h`). The library specifies the call sequence and
arguments, and the backend implements the corresponding hardware
operations.

The preparation stage uses the event definitions and waveform layout.
It reserves waveform memory, passes the backend each segment definition
and position with its waveform span (and ring of slots for streaming),
and loads the waves in a resident layout.

The execution stage traverses the execution stream in segment-instance
order. For each instance it sets the prescription rotation (or no
prescription rotation under `NOROT`) and the physiological input trigger,
if any (`pulseg_get_instance_trigger_channel` identifies it from the
first block). Both properties depend on the block instances, not only
the virtual segment definition: a segment definition can represent a
trigger delay as well as a non-triggered delay. For each block, the
playout loads streamed waveforms into the selected slot and sets the
RF amplitude, frequency and phase offsets and shim; gradient amplitudes
or selected wave and amplitudes; ADC frequency and phase offsets; and
digital output. It then starts the segment instance.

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

The IR cache uses the name of the first Pulseq file with the extension
replaced (by default `.pseg`). The file contains independently loaded
sections. The preparation stage reads event definitions and waveforms,
waves and their layout, and gradient stretches of each subsequence.
The scan loop additionally accesses per-block instances, rotations
and the execution stream; these sections grow with scan length.
Integer and floating-point fields are 4 bytes, and the file stores
its byte order so readers can swap the bytes as required.

A reader rejects an incompatible format version rather than loading it
partially. The revision is increased whenever conversion changes the
cache contents, even if the binary layout is unchanged. This prevents
scanner execution of caches containing values calculated by an
incompatible conversion implementation. The design identity incorporates
the pulserver and pypulseqpp package versions and Python file contents,
including for imported chains ({doc}`../explanations/architecture`),
so changed implementations trigger conversion rather than reuse of the
stored cache.

A cache can also have a vendor tag (`PULSEG_VENDOR_*`) selecting the
corresponding vendor-specific reader. {func}`~pulserver.ir.segmentation`
reports subsequences, segments and readouts computed from a Pulseq
chain or loaded from a vendor-neutral cache.

## Host playback (`ir.played_blocks`)

The function {func}`~pulserver.ir.played_blocks` loads the IR cache
through the C library and traverses its execution stream with a cursor.
For each block instance it resolves the duration; RF and ADC frequency
and phase offsets; RF use; ADC window; gradient amplitudes and wave;
and, optionally, the RF and gradient waveforms. This permits comparison
with the Pulseq file without access to the scanner. Tests compare
every resolved block of each fixture with its source block, compare
waves with the corresponding rotated gradients and compare the
resulting trajectories ({doc}`virtual-scanner`). The waveform
records produced by {func}`~pulserver.ir.playout` through preparation
and execution also match those obtained using the cursor, bit for bit.

(c89-reader)=
## C89 reader and C++ passes

The host-only C++ passes in `src/cpp/ir/` perform segmentation, wave
construction, waveform memory planning and gradient stretch selection.
The scanner interpreter links the cache reader and writer, accessors for the
loaded collection and the two playout stages. These are implemented in
C89 in `src/c/` for vendor toolchain compatibility, with no dependencies
on `src/cpp/`. The test suite reproduces the scanner build conditions
(32-bit and vendor-tagged) and reads caches written by the host.
