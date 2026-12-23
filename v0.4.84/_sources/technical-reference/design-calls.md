# Design call implementation

This page specifies the design constraints, caching, sequence description and
design intake. The commands and their Python interfaces are described in
{doc}`../user-guide/running` and {doc}`../api/host`, respectively.

## Peak B1

`max_b1` is the maximum peak B1 permitted by the transmit chain, and
`design_max_b1` is the peak B1 limit requested for sequence design, both in µT.
The effective design limit is the lower of these two values. The selective
and non-selective excitation and refocusing modules in pypulseqpp preserve the
pulse duration if the peak B1 is within the effective limit after application
of `pypulseqpp.MAX_B1_DERATE`. Otherwise, the modules increase the duration
until the limit is satisfied while preserving the flip angle and time-bandwidth
product. This decreases RF pulse energy but increases the fraction of TR required
for the pulse.

Adiabatic inversion pulses, fat inversion and T2 preparation are stretched
while maintaining their adiabaticity, up to a factor of
`ADIABATIC_MAX_STRETCH`. If necessary, the adiabaticity is then reduced to a
fraction no lower than `ADIABATICITY_FLOOR` of its original value. Both constants
are defined by the pypulseqpp excitation modules. If these constraints cannot
be satisfied, the protocol is invalid. The plugin calculates the minimum TE
and TR using the resulting pulse durations; an explicitly prescribed echo
spacing or TE is invalid if the pulses cannot fit. Spectral, spectral-spatial,
two-dimensional, multiband, saturation and diffusion-preparation pulses are
designed without this adjustment.

### Peak B1 by module role

`design_b1_by_role` defines the minimum peak B1 for the scanner's search as a
fraction of `max_b1`. When this option is enabled and `design_max_b1` is
below `max_b1`, the design service varies the limit by module role:

- A slack role contains pulses for which reducing the peak B1 to the minimum
  fraction of the role's own peak affects none of the reported parameters
  (TE, TE2, TR, TI and echo train) except the estimated scan time.
  The period of a prescan may increase.
- Other roles and pulses not associated with a module are critical.
- Roles whose pulse durations do not increase under a peak B1 limit are
  assigned to neither group.

As `design_max_b1` decreases from `max_b1` to the minimum value, the
peak B1 limits for slack roles decrease first, from each role's own peak
to the corresponding fraction of that peak. This part of the interval
is proportional to their fraction of the evaluated RF energy. The remaining
part of the interval reduces the limit on critical roles to the minimum
fraction of `max_b1`.

The limit on critical roles (including pulses outside modules) is at least
`design_max_b1`. A prescan pulse not included in the evaluation is therefore
subject to a reduction no greater than under the scan-wide limit. Each role's
limit decreases monotonically with `design_max_b1`, so the scanner can still
search over one variable. At the minimum value, every role has a limit at
most equal to the corresponding scan-wide limit.

The design service first evaluates at the full peak B1 and then at the
minimum peak for each role, once per generated design request. Validation of a request without a
cached plan uses the last plan for the corresponding plugin variant.
Setting `plan_b1_roles` to 1 forces recomputation.

## Gradient and slew limits

The design amplitude and slew-rate limits cannot exceed the corresponding
scanner limits. An unspecified design limit defaults to the scanner limit.
Conversely, the design dead times cannot be shorter than the scanner dead
times. Design dead times reserve additional time around RF pulses and
readouts for scanner-specific event layouts, for instance when an acquisition
immediately follows an excitation. The sequence design includes this margin in
all layouts. Checks, including those for imported chains, use the actual
scanner dead times.

The plugin uses the design limits scaled by `pypulseqpp.apply_system_derates`:
`pypulseqpp.MAX_GRAD_DERATE` for gradient amplitude, `MAX_SLEW_DERATE` for
slew rate and `MAX_B1_DERATE` for peak B1. The scaling is applied once.
The checks, the design identity and the manifest use the limits supplied by
the interpreter without these design margins. Both `validate` and
`generate` use the same design limits.

When the scanner enables `pmc_enable` and the plugin sets `enable_pmc`
(the generated sequence specifies `EnablePmc`), the scanner can
modify the prescription orientation during acquisition using poses published
by reconstruction. Such rotations are not known at design time. The plugin
uses the `_any_rotation` design limits. The gradient checks also apply the
limits `max_grad` and `max_slew` to the gradient
amplitude and slew rate summed over the three axes, since a rotation can align the vector with a single
physical axis. The manifest records `design_rotation` as `any` or
`prescribed`, distinguishing rotation-independent design from design for the
prescribed orientation.

(slew-rate-search)=
### Slew-rate search

If a design exceeds `pns_limit`, or for prospective motion correction the
three-axis `max_slew` limit, Pulserver attempts redesign at a reduced slew
rate, up to three times. All checks are repeated for each design.
`validate` performs the same search using the representative sequence
provided by the plugin evaluation ({ref}`evaluating-a-protocol`), so the console
can display the corresponding design parameters.

- Each step fits a model to the available estimates. The first step uses
  the PNS estimate from the last search for this plugin or from a single
  ramp under the nerve model. Typically, a request exceeding a limit is
  evaluated twice.
- The target for each estimate is 97 % of its limit. If the check of the
  generated design identifies violations not bounded by the representative
  sequence ({ref}`representative-sequence`), `generate` reduces the slew
  rate further.
- If the plugin cannot design the sequence at the modelled slew rate, the
  search reduces it further.
- Pulserver rejects the request if it still violates a limit after the last
  iteration. It also rejects a design exceeding a gradient amplitude limit;
  reducing slew rate does not resolve that violation.
- Pulserver caches the final slew rate for each request. `generate` uses it
  as its initial value, and repeated validation of the same request requires
  a single evaluation. A subsequent request for the same plugin under the same
  limits starts from the rate at which the previous estimates reached their
  targets. The rate is retained when the new estimates are within and close
  to their limits; otherwise, the model adjusts it once.
- The search uses the requested `design_max_grad`. With a lower gradient
  amplitude, smaller changes in gradient amplitude may cause less PNS,
  allowing a higher slew rate. The search results are cached separately
  for each set of limits.

Each Pulseq file records the design limits per logical axis, including
the design margin: `DesignMaxSlew` (T/m/s), `DesignMaxGrad` (mT/m) and,
where pulse design includes a peak B1 constraint, `DesignMaxB1` (µT).
The manifest records them as `design_max_slew_t_per_m_per_s`,
`design_max_grad_mt_per_m` and `design_max_b1_ut` (`null` without a B1
limit), the number of passes as `slew_passes`, and the original limits as
`limits`. For a strict plugin
({attr}`~pulserver.design.SequencePlugin.strict_limits`) or a sequence
setting `StrictLimits`, violations cause rejection without redesign.
The manifest's `strict_limits` records this constraint. Imported chains
are not redesigned; the gradient amplitude and slew rate are checked against
`max_grad` and `max_slew` alone.

## Waves and the minimum TR

Pulserver rejects a design whose streamed waveforms cannot be loaded within
the available time, and reports the required TR. If the protocol specifies
the *Minimum* TR preset, `generate` redesigns at the required TR up to six
times. The `TR` definition, the resolved protocol and the manifest's
`scan_time` then reflect the resulting design. Waveform streaming depends
on the complete waveform set of the acquisition and therefore cannot be
determined from the evaluation alone. The minimum TR reported by `validate`
can consequently be shorter than that of the final design.

## Sequencer timing

When `segment_*` limits ({class}`~pulserver.ir.SequencerTiming`) are
specified, Pulserver requires the execution time to match the total block
duration in the Pulseq file, subject to the triggering and final segment gaps.
The manifest records the execution time as `played_time_s` and the total
block duration as `blocks_time_s`. Only the gaps associated with trigger waits
and the gap after the last segment account for a difference.

- A segment gap is accommodated within event-free time at the end of the
  segment or within a following pure delay. The available interval must
  accommodate the gap, tail and margin after the last gradient, RF pulse,
  readout or digital output, including any associated sequencer busy time.
  A pure delay at least as long as the minimum wait plus two gaps and a tail
  becomes an independent wait and accommodates the gap; a shorter delay remains
  within the segment.
- Insufficient event-free time between adjacent segments causes both validation
  and generation to fail. The diagnostic identifies the segment, its last
  Pulseq block and the missing time. A digital output whose busy time extends
  beyond the segment also causes failure, with the corresponding Pulseq block
  identified.
- For a sequencer that terminates segments early, the readout modules reserve
  the required event-free time at the end of each repetition. The minimum TR
  includes it via `pypulseqpp.Opts.segment_dead_time` and
  `segment_ringdown_time`, derived from the scanner limits.
- A train bounded by the `PACK_START` and `PACK_END` labels is executed as a
  single segment. The constraint on event-free time or delay applies only at
  the end of this segment.

Segmentation is specified in {doc}`ir-cache`.

## Warm design server

When a design call runs in an independent process, importing the design
engine accounts for most of its startup overhead. The warm server imports
the engine once, then designs, checks and converts a single initialization
sequence. It also imports blochsim and PyTorch without using them to design
a refocusing train, since a forked process cannot perform automatic
differentiation after its parent has done so. The server imports the plugins
in every directory supplied through `--plugins` at startup.

Each design call forwarded through the server socket runs in a forked child
process. A plugin that terminates its process therefore fails only that call,
with the response `ERROR the design call ended with exit status N`.

In-memory state in a child process is lost when the process exits. To reuse
results across calls, the server creates a directory under the system's
temporary directory at startup and removes it at shutdown. It caches the
following quantities:

- Responses to `list` and `validate` requests, reused for identical calls
  while the plugin file, its content and the files referenced by the limits
  remain unchanged. A `validate` response is also invalidated when
  `generate` decreases the slew rate further for that request or, for plugins
  with hooks accepting `exam`, when the exam cache files change.
- RF definitions listed by each plugin under specified limits. The amplitudes
  in `[RfLayout]` returned by `validate` are normalized to these definitions.
- The reduced slew rate for each request and the final slew rate of the last
  request to the plugin.
- Whether TR padding is permitted for a plugin. This is determined on the
  first `validate` call requesting it, by designing the default protocol
  twice, for each plugin file and set of options.
- The effective TE of the `fse3d` Busse refocusing train, or the reason it is
  infeasible, once per train and set of limits.
- SLR pulses designed by pypulseqpp, whose in-memory cache is process-local.
  The first call requiring a selective spin echo, saturation band or fat
  saturation pulse designs it; subsequent calls reuse the stored result.

Responses, RF definitions, slew rates and TR-padding results are keyed by both
plugin file path and content. Responses, RF definitions and padding also
depend on the file modification time. Replacing a plugin with different
content or changing a symbolic link to point to a different file invalidates
these caches; replacing a file with an identical copy preserves the cached slew
rate. The solved refocusing trains and pulses are keyed by their design
arguments and shared between plugins.

The cache lifetime is the server lifetime. A change to an installed package
requires a server restart. Calls running in independent processes do not
persist these cached results.

If `PULSERVER_MODULE_COSTS` is set to any value other than `0`, each
evaluation logs the sequence-module contributions returned by
`pypulseqpp.module_costs`. For each module role, one `module cost` line
reports RF energy in the representative sequence's first repetition and the
RF layout period. The log also includes one line per role for each subsequence
of the gradient layout, reporting the gradient energy of its highest-energy
repetition and the corresponding share of its period. Energy units are Hz² s
for RF and (Hz/m)² s per gradient axis.

## Sequence description

For series forwarded to a reconstruction server or processed locally by a
worker, the proxy includes ISMRMRD waveforms describing the sequence chain for
signal simulation. These records follow the MRD header and precede the first
acquisition so that MRD writers retain the description with the series.
Each Pulseq file has a header (`waveform_id` 1024) and an event list (1025);
each RF definition has a waveform (1026). The word layout is documented by
`pulserver.proxy._seqdesc.waveforms`. The description is not returned to the
reconstruction client.

- The event list has one row per block of a representative repetition: RF
  timing corresponds to the pulse centre, and ADC timing to the sample
  closest to the k-space centre.
- Among the repetitions identified by
  `pypulseqpp.Sequence.repetition`, the selected repetition is the one with
  the readout closest to the k-space centre, excluding navigators. If the
  Pulseq file is not periodic, the description covers the complete subsequence.
- An RF definition includes its excitation bandwidth, which, together with the
  corresponding slice-select gradient, determines the slice thickness.

## Design intake

{class}`~pulserver.proxy.DesignIntake` is an HTTP endpoint that stores
pushed designs in the reconstruction proxy's `--store` directory:

| Request | Reply |
| --- | --- |
| `HEAD /designs/<scan>/<id>` | 200 if the design exists in the scan directory, 404 otherwise. A successful lookup marks the scan as used for `prune`. |
| `PUT /designs/<scan>/<id>` | 201 if the bundle is stored, 200 if the design already exists, or 400 with a diagnostic if the bundle does not match the scan and design identifiers in the path. |

A bundle is a gzip-compressed tar archive of the files in the design
directory. The intake stores the bundle only if every file matches the
SHA-256 recorded in the manifest.

## Shipped plugin evaluation

Each shipped sequence plugin evaluates a protocol from a small subset of the
repetitions, excluding dummy repetitions. The subset includes lines or
partitions at the centre and edge of k-space, eight spokes or interleaves,
an echo train, or an inversion shot for one slice, depending on the sequence.
Most plugins invoke the sequence function with arguments selecting those
repetitions. `epi3d` constructs one repetition directly from the sequence
modules. For refocusing trains with numerically determined flip angles,
a train at the maximum flip angle has the same duration. The `fse3d` plugin
designs that train and uses the refocusing solution to calculate the effective
TE, determine feasibility and obtain the RMS flip angle. The warm server
caches the solution for each train.

### Scan time

The scan time is the duration of a repetition multiplied by the number of
repetitions implied by the prescription, including dummy repetitions. Slices
sharing a TR are counted as a packet in accordance with the sequence design.
The number of dummy repetitions is specified by `user0`; at −1, the plugin
uses {func}`pypulseqpp.sequences.steady_state_dummies` with the TR and flip
angle.

### Resolved values

The plugin obtains the following protocol entries, when present, from the
main sequence:

- Echo and repetition times from the `TE` and `TR` definitions, with
  `EffectiveEchoTime` taking precedence where supplied. For a multi-echo
  sequence, the definitions list all echo times and the `TE` protocol entry
  contains the first.
- Receiver bandwidth as the inverse dwell time of the first ADC event.
- Slice thickness from the `SliceThickness` definition.

`epi2d` and `epi3d` explain discrepancies between the requested and resolved
bandwidth in the protocol's information message. The sampling interval must
be a multiple of the ADC raster. EPI increases the number of samples to cover
the gradient-limited acquisition window at this interval; if the receiver's
sample limit prevents that sample count, the sampling interval is increased.
The displayed pixel bandwidth is calculated from the resulting ADC window
duration. If the sequence design raises an error, the request is invalid and
the reply includes the error message.

(representative-sequence)=
### Representative sequence

The design service checks the representative sequence for PNS and slew-rate
violations before generating the full scan.

- A Cartesian sequence includes views at the centre and edge of each
  phase-encoding axis. These are obtained on a lattice at half the prescribed
  matrix size, without a calibration region, partial Fourier or CAIPI shift:
  the subset includes the maximum phase encode of each axis at one edge
  of k-space.
- `mprage3d` generates these views as short shots in addition to the shot
  used to determine scan time and RF layout.
- A sequence that rotates a readout (a spoke or an interleaf) around the slice
  axis includes eight readouts at uniformly spaced angles.
- `fse3d` generates the packed echo train, including startup echoes, at a
  constant refocusing flip angle equal to the maximum of the Busse train.
  `epi3d` does not provide a representative sequence.

For a nerve model identical along all axes, the PNS estimate on the
representative sequence is the largest of the scan. The same holds for
gradient amplitude and slew rate with an axis-aligned prescription.
The subset does not bound physical-axis slew rates for oblique prescriptions,
because the full scan also includes the other edge of k-space.

### RF layout

The RF layout describes the first TR of the repetition, with the shot
repeated for each slice in the largest packet. Its period is the TR.
For fast spin echo, the TR contains an echo train; for MPRAGE it contains
an inversion shot; for `epi3d`, a volume. In balanced steady-state
acquisitions, the layout describes the TR following the half-angle pulse.

The prescans of `epi2d` and `epi3d` (FLEET or gradient-echo calibration,
volumes of the whole stack or slab, field pair and SBRef) each use their
own minimum TR, independent of the console's TR. The RF layout describes
the main sequence alone. When the scanner checks the complete design, it
evaluates the RF exposure of each prescan over its own repetition, reduces
its peak B1 and, for the field pair, can increase the field pair period
(`field_pair` in the `[Padding]` block) without changing the main sequence TR.
In `epi2d`, fat saturation is assigned an RF definition number after the
excitation, so the excitation retains the number in the listing regardless
of whether fat saturation is enabled.

### Gradient layout

For plugins that construct a small number of representative repetitions, the
layout includes the repetition with the highest gradient energy, replicated
as required by a full TR: once, or once per shot of the largest packet. The
layout period is the TR.

- `epi2d`: the shots of a packet, grouped by shot of a slice, including
  the corresponding delay at the end of each cycle.
- `epi3d`: one group per volume shot, constructed from the sequence modules
  with every phase encode at the edge of k-space to bound gradient energy
  across shots.
- Both plugins describe a calibration shot (FLEET or gradient echo) at its
  minimum duration, over the corresponding calibration period, named
  `calibration`. For `epi2d`, the highest-energy shot is selected from the
  calibration constructed for one slice group. For `epi3d`, it is selected
  from the full calibration or from its edge shot if a shot does not
  correspond to a repetition, for instance when line 0 is omitted in a
  reversed shot.
- Both plugins describe the field pair shots over their own TR, named
  `field_pair`. The `epi3d` field pair includes the imaging phase-encoding
  lines without partial Fourier. Neither plugin supplies a layout for the
  SBRef.
- Balanced SSFP cine: the highest-energy TR among the centre and edge lines.
- Fast spin echo and `mprage3d`: the complete echo train or inversion shot
  generated by the evaluation, with the phase-encoding amplitudes rescaled
  to those in the train with the largest phase-encoding energy
  ({func}`~pulserver.tools.heaviest_encoding`). Stacks of stars and spirals
  describe the inversion shot of the edge partition.

Each layout reports the minimum-duration waveforms at the slew rate used for
evaluation, over the TR.

### Display figures

Every plugin reports the pixel bandwidth, defined as the inverse duration of
the sampling window of the first readout. Dividing the receive bandwidth by
the reconstructed readout matrix instead would overestimate the pixel
bandwidth by the readout oversampling factor. The fast spin echo and EPI
plugins also report the echo spacing; time-series and cine plugins report
the frame time.

## Refocusing train of `fse3d`

The refocusing train follows the method of Busse et al. (Magn Reson Med
2006). The minimum, centre and maximum flip angles specify a
pseudo-steady-state signal evolution; blochsim calculates the corresponding
flip-angle train by inverse EPG.

- During generation, the design service optimizes the three flip angles
  to reduce a combined objective consisting of RF energy and point-spread
  function width over a set of tissue parameters and B1 scales. Each angle
  remains within 20° of its prescribed value, and the maximum angle
  cannot exceed its prescribed value. The optimization constrains the
  reference-pair contrast change to 4.5 %, the RF energy to at most that of
  the prescribed train, and the effective TE deviation to 0.1 ms (or 5 %
  of the echo spacing). blochsim calculates gradients of the objective
  by automatic differentiation through the forward EPG model.
- The train is packed into one segment: the readout prephaser shares the
  excitation block and each echo's rewinders terminate within the dead time
  of the subsequent refocusing pulse. Startup pulses are executed without
  acquisition.
- The TE entry specifies the effective TE, defined as the echo time at which
  a constant-flip-angle CPMG train with reference T1/T2 of 1000/100 ms
  produces the signal at the centre echo. The plugin selects the nearest
  feasible centre echo, reports its effective TE as TE and records it in
  `EffectiveEchoTime`.
- For the console's RF estimate, the refocusing pulses use the RMS of the
  solved flip angles. `busse_radial` requires the centre acquired echo to
  have index 0; evaluation rejects other prescriptions.
- The scanner evaluates the RF exposure of `fse3d` under the SAR burst limits.
