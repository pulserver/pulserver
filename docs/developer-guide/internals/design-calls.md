# Design call internals

What a design call does with the scanner limits, the warm design server's
caches, the sequence description a series carries and the design intake. The
commands and options are in {doc}`../../user-guide/running`; the interface is
in {doc}`../../api/host`.

## Peak B1

`max_b1` is the peak B1 the transmit chain allows and `design_max_b1` the peak
the pulses are designed to, both in µT; a `design_max_b1` above `max_b1`
leaves `max_b1`. pypulseqpp's selective and non-selective excitation and
refocusing modules keep their duration while the pulse peaks within
`pypulseqpp.MAX_B1_DERATE` of the lower of the two. Otherwise they are
lengthened, flip angle and time-bandwidth product held, until it does: the
energy of the pulse falls with its peak and its share of the TR grows.
The adiabatic inversions, the fat inversion and the T2 preparation are
lengthened at their adiabaticity up to `ADIABATIC_MAX_STRETCH` times their
duration, then lowered in adiabaticity to no less than `ADIABATICITY_FLOOR` of
it, both of `pypulseqpp.sequences.excitation._base`; below that the protocol
is invalid. The shortest TE and TR a plugin reports follow, and an echo
spacing or TE given explicitly that a longer pulse no longer fits makes the
protocol invalid. Spectral, spectral-spatial, two-dimensional, multiband,
saturation and diffusion-preparation pulses are designed as given.

### Peak B1 by module role

`design_b1_by_role` is the floor of the scanner's peak-B1 search as a fraction
of `max_b1`. With it, a `design_max_b1` below `max_b1` is split across the
module roles of the request:

- A role is in slack when its pulses, fitted to the floor of their own peak,
  change no value the plugin reports but the scan time (TE, TE2, TR, TI, echo
  train; a prescan's own period may grow).
- The other roles, and pulses of no module, are critical.
- A role whose pulses a peak-B1 ceiling does not lengthen is in neither group.

As `design_max_b1` falls from `max_b1` to the floor, the slack roles are lowered
first, each from its own peak to the floor of it, over their share of the
evaluation's RF energy, and the critical roles over the rest, to the floor of
`max_b1`. The cap of the critical roles, which pulses of no module take too, is
never below `design_max_b1`, so a prescan pulse the evaluation does not play
is derated at most as without the split. Each cap falls with `design_max_b1`,
so a search over it stays a search over one value, and at the floor every role
is at least as low as a scan-wide `design_max_b1` would leave it.

The roles are found by evaluating the request once per role: once per request
a design call designs, while a validation of a request not planned before
takes the last plan of its plugin variant. `plan_b1_roles` set to 1 plans
afresh.

## Gradient and slew limits

A design limit above the scanner's leaves the scanner's, and one left out is
the scanner's; a design dead time below the scanner's leaves the scanner's.
The design dead times are the room a playout needs around an RF pulse or a
readout in some layouts and not in others, such as a readout that starts right
after its excitation. Designs make it everywhere; the checks hold a file to the
scanner's own dead times and do not ask it of an imported chain.

The plugin designs under the limits derated once by
`pypulseqpp.apply_system_derates`: the gradient amplitude, slew rate and peak B1
scaled by `pypulseqpp.MAX_GRAD_DERATE`, `MAX_SLEW_DERATE` and `MAX_B1_DERATE`.
The checks, the design's identity and its manifest keep the limits as sent.
`validate` resolves a request under the same limits as `generate`.

A sequence that sets `EnablePmc` is turned during the scan by the poses its
reconstruction publishes when `pmc_enable` is 1, through rotations neither its
design nor the check saw. It is designed under the `_any_rotation` limits, and
the check also holds its gradient amplitude and slew rate summed over the three
axes to `max_grad` and `max_slew`, since a rotation can put the whole vector on
one physical axis. The manifest's `design_rotation` records `any` or
`prescribed`.

### Slew-rate search

A design past `pns_limit`, or, for a scan following poses, past `max_slew`
summed over the axes, is designed again at a lower slew rate, at most
three times, and every problem is
checked again on each new design. `validate` runs the same search on the
representative sequence a plugin's evaluation states
({ref}`evaluating-a-protocol`), so the console shows what `generate` designs.

- Each step is modelled on the readings gathered so far. The first step uses
  the nerve response the plugin's last search found, or that of one ramp under
  the nerve model, so a request past a limit is mostly evaluated twice.
- Readings are held to 97 % of each limit. The representative sequence bounds
  the nerve response of the scan but not the slew rate on a physical axis of
  an oblique prescription, which the check of the generated design finds;
  `generate` then lowers the slew rate again.
- Where the plugin cannot lay the design out at the modelled rate, the rate is
  lowered further.
- A request still past its limits after the last pass is refused, and so is a
  design past a gradient amplitude limit, which no slew rate brings down.
- The slew rate a request ends at is remembered: `generate` starts there, the
  same request validated again is evaluated there once, and the plugin's next
  request under the same limits is tried first where the readings of this one
  reach their target. It is kept where the new readings are within their limits
  and near them, and otherwise raised or lowered once, as modelled.
- The search runs under the `design_max_grad` the call carries. A lower
  amplitude makes smaller steps, which stimulate less, so the search can keep a
  faster slew rate; each set of limits is remembered apart.

Each file records what it was designed under, per logical axis, with the design
margin taken: `DesignMaxSlew` in T/m/s, `DesignMaxGrad` in mT/m and, where the
pulses are limited, `DesignMaxB1` in µT. The manifest records them as
`design_max_slew_t_per_m_per_s`, `design_max_grad_mt_per_m` and
`design_max_b1_ut` (`null` without a B1 limit), the passes as `slew_passes`, and
the limits as sent under `limits`. A strict plugin
({attr}`~pulserver.design.SequencePlugin.strict_limits`), or a design whose
sequence sets `StrictLimits`, is refused as designed; the manifest's
`strict_limits` records which. An imported chain is never designed again and is
checked against `max_grad` and `max_slew` alone.

## Waves and the minimum TR

A design whose waves are streamed and cannot be loaded in time is refused,
naming the TR from which they would be. At a *Minimum* TR, `generate` designs it
again at that TR, up to six times, so the design's `TR` definition, its resolved
protocol and the manifest's `scan_time` state the TR it plays. Whether waves are
streamed depends on every wave of the scan, which only the design holds, so the
shortest TR `validate` states can be shorter than the one the design plays.

## Sequencer timing

Under `segment_*` limits ({class}`~pulserver.ir.SequencerTiming`) a design plays
exactly the time its file states or is refused. The manifest records the time
the scan plays, `played_time_s`, beside the time its blocks take,
`blocks_time_s`; they differ only by the gaps of delays that wait for a trigger
and the gap after the last segment.

- The gap after a segment falls in the silence the segment ends on, where it
  leaves at least the gap, the tail and the margin after the last gradient, RF
  pulse, readout or digital output and the time the playout stays busy after
  them; or in the pure delay after it. A pure delay at least the least wait
  plus two gaps and a tail long is a wait of its own and gives the gap back; a
  shorter one stays in its segment.
- A segment followed at once by the next with too little silence at its end
  refuses the validation and the design, naming the segment, the file block it
  ends on and the silence missing. So does a digital output whose busy time runs
  past the end of its segment, naming the output's file block.
- Under a sequencer that ends segments early, a design ends each repetition its
  readout builds on that silence, and its shortest TR includes it
  (`pypulseqpp.Opts.segment_dead_time` and `segment_ringdown_time`, set from
  the limits).
- A train marked with the `PACK_START` and `PACK_END` labels plays as one
  segment, so only its end needs the silence or the delay.

Segmentation is specified in {doc}`ir-cache`.

## Warm design server

A call answered in its own process spends most of its time importing the design
engine. The server imports it once; designs, checks and converts one sequence
of its own; imports blochsim and PyTorch without designing a refocusing train
with them, since a forked child cannot differentiate after its parent has; and
imports every plugin of its `--plugins` directories. Each call forwarded to its
socket runs in a child forked from it, so a plugin that ends its process fails
only its own call, with `ERROR the design call ended with exit status N`.

A child ends with its call, and what it worked out in memory with it. The server
therefore keeps, in a directory it makes under the system's temporary
directory when it starts and removes when it stops:

- the reply of each `list` and `validate` call, replied again to the same call
  while the plugin file, what it holds and the files the limits name are
  unchanged. A `validate` reply is also dropped when a `generate` lowers the
  slew rate of its request further, and, for a plugin whose hooks take `exam`,
  when the files of the exam's cache change;
- the RF definitions a plugin lists under given limits, over which `validate`
  states its `[RfLayout]` amplitudes;
- the slew rate each request was lowered to, and the one the plugin's last
  request ended at;
- whether each plugin's TR may be padded, found by the first `validate` that
  asks, by designing the default protocol twice, once per plugin file and
  options;
- the effective TE of the Busse echo train of `fse3d`, or why no train realizes
  it, once per train and limits;
- the SLR pulses pypulseqpp designs, which it caches only in the process that
  designed them: a selective spin echo, a saturation band or a fat saturation is
  designed by the first call that plays it and read by the calls after it.

The replies, listed RF, slew rates and padding are keyed on what the plugin file
holds as well as its path, and the replies, listed RF and padding also on its
modification time. Another plugin staged at the same slot, or a slot linked to
another plugin file, therefore starts from none of these, and a file replaced
by an identical copy keeps its slew rate. The solved trains and pulses are
keyed on their own arguments and shared by every plugin that asks for them.

Nothing kept outlives the server, which is restarted to take up a changed
package. A call answered in its own process keeps nothing.

With `PULSERVER_MODULE_COSTS` set to anything but `0`, every evaluation logs the
load of each sequence-module role (`pypulseqpp.module_costs`): one `module cost`
line per role for the RF of the representative sequence's first repetition with
the RF layout's period, and one per role for each subsequence of the gradient
layout over its heaviest repetition with its share of the period. Energies are
in Hz² s and (Hz/m)² s per channel axis.

## Sequence description

Whether forwarded or reconstructed by a worker, a series carries after its
header and before its first acquisition ISMRMRD waveforms that describe the
sequence chain for a signal simulation, so that every MRD writer keeps them
with the series. Per file of the chain there is a header (`waveform_id` 1024)
and an event list (1025), and per RF definition one waveform (1026), in the
word layout {func}`pulserver.proxy._seqdesc.waveforms` documents. The
description is not relayed back to the client.

- The event list holds one row per block of one repetition: RF at the pulse
  centre, ADC at the sample nearest the k-space centre.
- The repetition is the one whose readout passes nearest the k-space centre,
  navigators aside, as `pypulseqpp.Sequence.repetition` divides the file; a file
  that does not repeat is described whole.
- An RF definition states the bandwidth its slice is selected over, which with
  the event's slice-select gradient gives the thickness.

## Design intake

{class}`~pulserver.proxy.DesignIntake` is an HTTP endpoint that writes pushed
designs into the proxy's `--store`:

| Request | Reply |
| --- | --- |
| `HEAD /designs/<scan>/<id>` | 200 when the scan holds the design, 404 otherwise; a stored design's scan is marked as used for `prune` |
| `PUT /designs/<scan>/<id>` | 201 for a stored bundle, 200 for a design already stored, 400 with the reason for a bundle that is not the design its path names |

A bundle is a gzip-compressed tar of the files of a design's directory, stored
only when every file has the SHA-256 its manifest records.

## Shipped plugin evaluation

Each shipped sequence plugin evaluates a protocol from a few repetitions of the
scan, without dummy repetitions: the lines or partitions at the centre and edge
of k-space, eight spokes or interleaves, an echo train, or an inversion shot of
one slice. Most call the sequence function with the arguments that reduce it to
those repetitions; `epi3d` builds one repetition from the modules its function
is built from. `evaluate` is a simplified design: it states the scan time
exactly, an upper bound of the RF and one repetition whose gradients stand for
the scan's, and leaves to `generate` whatever takes a fit, an optimization or
the whole scan. Where the angles of a train are solved for, the train at their
largest angle lasts as long, so `fse3d` designs that train and asks the solve
for the effective TE, for whether a train exists and for the RMS of its angles,
once per train under a warm design server.

### Scan time

The duration of the repetition times the number of repetitions the prescription
plays, with the slices that share a TR counted in the packets the sequence
plays them in, plus the dummy repetitions: those of `user0` or, at −1, the
count {func}`pypulseqpp.sequences.steady_state_dummies` gives for that TR and
flip angle.

### Resolved values

The values the main sequence states for the prescription, where the plugin has
the entry:

- the echo time and repetition time in its `TE` and `TR` definitions
  (`EffectiveEchoTime` takes precedence where supplied); a multi-echo sequence
  lists every echo time and the `TE` entry holds the first;
- the receiver bandwidth as the inverse of the dwell time of the first ADC
  event;
- the slice thickness in its `SliceThickness` definition.

`epi2d` and `epi3d` state in the protocol's note why the bandwidth differs from
the one asked: the sampling interval is a multiple of the ADC raster, EPI adds
samples at that interval to cover the gradient-limited acquisition window, and
where the receiver's sample limit prevents that count the interval increases
instead. The displayed pixel bandwidth uses the achieved ADC window duration.
A prescription the design refuses is invalid, with the message of its error.

### Representative sequence

The representative sequence is what the design service checks for nerve
stimulation and slew rate before the scan is designed.

- A Cartesian sequence designs the views at the centre and at the edge of each
  phase-encoding axis, a lattice at half the matrix with no calibration region,
  partial Fourier or CAIPI shift: the largest phase encode of each axis, at one
  edge of k-space.
- `mprage3d` designs them as short shots beside the shot its scan time and RF
  are read from.
- A sequence that turns one readout about the slice axis, a spoke or an
  interleaf, designs eight of them, evenly spread in angle.
- `fse3d` designs the packed echo train, startup echoes included, at a constant
  refocusing angle, the largest of the Busse train. `epi3d` states none.

The nerve response read on these is the scan's largest under a nerve model that
is the same on every axis, and so are the slew rate and the amplitude on an
axis-aligned prescription. The slew rate on a physical axis of an oblique
prescription is not bounded, since the scan plays the other edge of k-space
too. The design service therefore holds the readings to 97 % of the limits, and
the check of the generated design finds any excess for `generate` to lower the
slew rate again.

### RF layout

The first TR of the repetition, its shot repeated once per slice of the largest
packet, with the TR as its period. The TR of a fast spin echo holds an echo
train, that of an MPRAGE an inversion shot, that of `epi3d` a volume; for the
balanced steady state it is the TR after the half-angle pulse.

The prescans of `epi2d` and `epi3d` each repeat at their own shortest TR, which
the console's TR does not set: the calibration (FLEET or gradient echo), the
volumes of the whole stack or slab, the field pair and the SBRef. The layout is
the TR of the main sequence alone; a scanner costs each prescan over its own
repetition when it checks the design, lowering the peak B1 and, for the field
pair, lengthening the pair's own period (`field_pair` in the `[Padding]`
block), never the TR. The fat saturation of `epi2d` is numbered after the
excitation, so the excitation keeps the number the listing gives it with the
fat saturation on or off.

### Gradient layout

The heaviest repetition of the representative design, repeated as the TR plays
it, over the TR: once, or once per shot of the largest packet, for the plugins
whose evaluation designs a few repetitions.

- `epi2d`: the shots of a packet in one group per shot of a slice, each cycle
  closed by its wait.
- `epi3d`: one group per shot of a volume, a shot built from its modules with
  every encode at the edge of k-space, which bounds every shot's gradients.
- Both state their calibration's shot, FLEET or gradient echo, at its shortest,
  over the period the calibration plays, named `calibration`. `epi2d` states the
  heaviest shot of the calibration it designs for one slice group; `epi3d` that
  of the calibration as it plays, or its edge shot where a shot is not one
  repetition, as where a reversed shot leaves line 0 unsampled.
- Both state the field pair's shots over the pair's own TR, named `field_pair`;
  `epi3d`'s pair reads the scan's lines, without partial Fourier. The SBRef
  states none.
- The balanced SSFP cine states the heaviest TR of its centre and edge lines.
- The fast spin echo states its whole echo train and `mprage3d` its whole
  inversion shot, each the train the evaluation designs with its phase encodes
  rescaled to those of the scan's train of most encode energy
  ({func}`~pulserver.tools.heaviest_encoding`). The stacks of stars and spirals
  state the inversion shot of their edge partition.

Each is stated at its shortest, at the slew rate the evaluation is made at, over
the TR.

### Display figures

Every plugin states the bandwidth of a pixel of its readout, the inverse of the
first readout's sampling window, which an oversampled readout needs: the
console's own quotient of the receive bandwidth by the readout matrix is too
large by the oversampling. The fast spin echo and the EPIs state their echo
spacing; the time series and the cine their frame time.

## Refocusing train of `fse3d`

The refocusing train is Busse's (Busse et al., Magn Reson Med 2006): a
pseudo-steady-state signal prescribed by the minimum, centre and maximum
angles, its angles solved by inverse EPG with blochsim.

- At generation the three angles are fitted, each within 20° of its
  prescription and the maximum at most the prescribed, to lower the train's RF
  energy plus the width of its point-spread function for a set of tissues and B1
  scales. The contrast of the reference pair changes by at most 4.5 %, the
  energy stays within the prescribed train's, and the effective TE stays within
  0.1 ms (or 5 % of the echo spacing) of the prescribed train's. blochsim's
  forward EPG gives the gradients of the objective by automatic
  differentiation.
- A shuffled scan resolves every echo, so its train keeps the prescribed angles.
- Every train is packed: the read prephaser shares the excitation block and each
  echo's rewinders end in the next refocusing pulse's dead time, so the train
  plays as one segment. Startup pulses play without acquisition.
- The TE entry prescribes the effective TE, the echo time at which a
  constant-flip CPMG train of reference T1/T2 1000/100 ms gives the centre
  echo's signal. The nearest feasible centre echo is chosen, and the effective
  TE it gives is stated as TE and recorded in `EffectiveEchoTime`.
- The console's RF estimate plays the refocusing pulses at the RMS of the
  solved angles. `busse_radial` requires the centre acquired echo 0 and is
  refused at evaluation otherwise.
- `fse3d` is costed under the SAR burst limits.
