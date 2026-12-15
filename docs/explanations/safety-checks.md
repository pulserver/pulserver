# Safety checks

```{admonition} TL;DR
:class: tldr

- Every design is checked on the physical gradient axes before it is stored.
- A violation stores nothing; every check but sound pressure is mandatory on a scanner.
- SAR and heating run on the scanner; pulserver supplies their inputs.
```

pulserver checks every scan, generated or imported, against the scanner's
limits on the physical gradient axes, oblique rotation included. Lesson 4 of
the {doc}`Course <../examples/course>` runs the checks on a design that fails.

The checks compute estimates. Passing them does not establish scanner or
patient safety.

## Background

A sequence that is valid Pulseq is not necessarily playable. The scanner
imposes limits at several levels:

- **Hardware.** Gradient amplitude and slew rate, RF peak amplitude, dead
  times and rasters. A violation cannot be played.
- **Physiological.** A fast-changing gradient induces currents in the body.
  Above a threshold it stimulates peripheral nerves (PNS), which the operator
  feels as tingling or twitching. Thresholds follow a rheobase-chronaxie
  model, or the scanner's own, which grows with the gradient step and falls
  with the time it takes.
- **Mechanical.** The gradient coil has resonances. A gradient train that
  drives one wears the hardware and can damage it; forbidden frequency bands
  are avoided or the amplitude is limited.
- **Energy.** RF deposits heat in tissue (SAR) and the transmit chain; gradients
  heat the coil. These depend on the whole repetition, so the scanner costs
  them from the layouts the plugin states.
- **Acoustic.** Gradient switching is loud, and standards bound the peak and
  weighted average sound pressure.

Oblique prescriptions complicate the first two. A sequence is designed on
logical axes (readout, phase, slice) that are rotated to the scanner's
physical axes, and two logical gradients can add on one physical axis. The
limits that count are those of the physical axes, so pulserver designs under
the share of each limit the rotation leaves every logical axis, then checks
the rotated scan on the physical axes. The estimates are models: passing them
does not establish safety, and the scanner's own routines have the last say.

## Capabilities

:::{container} capabilities

- **Checks every file of a `NextSequence` chain and stores nothing on a violation.**

  Code: {func}`~pulserver.ir.check_limits`, called by the design calls. Tests: *a design beyond the scanner limits is refused and stores nothing*; *an import beyond the scanner limits is refused* (`test_design_service.py`).
- **Rotates each block to the prescription, except `NOROT` blocks.**

  Code: `check(rotation=...)`. Tests: *a gradient within the limit on each logical axis can exceed it on a physical one*; *a block labelled NOROT is checked as it plays unrotated* (`test_ir_checks.py`).
- **Designs under per-logical-axis limits; checks against per-physical-axis limits.**

  Code: `design_max_grad`, `design_max_slew` in the call's limits. Test: *an oblique design is held under the design limits and checked against the scanner's* (`test_design_service.py`).
- **Designs under the gradient amplitude and peak B1 the scanner lowers for heating or SAR, and records both.**

  Code: `design_max_grad`, `design_max_b1`; the `DesignMaxGrad` and `DesignMaxB1` definitions. Tests: *a request is validated and designed under a lowered design peak b1*; *every file records the gradient amplitude and peak b1 it was designed under* (`test_design_service.py`).
- **Designs a scan past the nerve limit again at a lower slew rate.**

  Code: `pulserver.host._slew`, {attr}`~pulserver.design.SequencePlugin.strict_limits`, the `DesignMaxSlew` and `StrictLimits` definitions. Tests: *a design past the nerve limit is designed again at a lower slew rate*; *a strict plugin is refused as designed and says so in its files* (`test_slew_derate.py`).
- **Designs and checks a scan that follows motion-correction poses for every rotation.**

  Code: `design_max_grad_any_rotation`, `design_max_slew_any_rotation`, `pmc_enable`; `CheckLimits.follows_poses`. Tests: *a navigated scan at a site following poses is designed for every rotation*; *a sequence setting EnablePmc unannounced is refused where poses could turn it* (`test_any_rotation.py`).
- **Resamples RF and arbitrary gradients onto the scanner's rasters; refuses times off them.**

  Code: `off_raster_problems` and `_resample` in `src/pulserver/ir/_source.py`. Tests: *a file raster converts only as an integer multiple of the scanner's* (`test_ir.py`); *an rf pulse given at time points keeps its corners on the system raster* (`test_ir_rasters.py`).
- **Checks timing: gradient continuity, dead times and ringdown.**

  Code: `pypulseqpp.check_timing`. Test: *a dead time the file does not leave is a timing problem* (`test_ir.py`).
- **Checks gradient amplitude and slew rate on the physical axes.**

  Code: `pypulseqpp.safety.check_max_grad`, `check_max_slew`. Test: *limits without check limits check timing and gradients only* (`test_limits.py`).
- **Refuses an RF pulse above the peak B1 `max_b1`.**

  Code: `_peak_b1` in {func}`~pulserver.ir.check_limits`. Test: *an RF pulse peaking above the coil's B1 limit is refused* (`test_ir_checks.py`).
- **Refuses readouts closer than `adc_gap_us`, and a block playing an RF pulse and an ADC together.**

  Code: `CheckLimits(adc_gap=...)`. Tests: *readouts closer than the receiver restarts are refused*; *a block playing an RF pulse and an ADC is refused* (`test_ir_checks.py`).
- **Refuses an arbitrary gradient longer than the waveform memory.**

  Code: `CheckLimits(wave_memory=...)`. Test: *an arbitrary gradient longer than the waveform memory is refused* (`test_ir_checks.py`).
- **Checks PNS under the scanner's nerve model (chronaxie or SAFE).**

  Code: `CheckLimits(pns=..., pns_limit=...)`, `pypulseqpp.safety.check_pns`. Test: *PNS is refused from the fraction of threshold the limits allow* (`test_ir_checks.py`).
- **Refuses gradient trains in forbidden mechanical-resonance bands.**

  Code: `CheckLimits(bands=...)`, `pypulseqpp.safety.check_mech_resonance`; thresholds in {doc}`../developer-guide/internals/ir-cache`. Tests: *a gradient train in a forbidden band is refused on the axis it plays*; *a band stating no amplitude is held to 8 mt per m* (`test_ir_checks.py`).
- **Holds the loudest repetition to 140 dB peak and 99 dB(A) average (IEC 60601-2-33).**

  Code: `CheckLimits(acoustic=...)`, `spl_levels`, `SplLevels`. Tests: *a repetition too loud on the physical axis it plays on is refused*; *the levels the cache carries are those the check holds to its limits* (`test_ir_checks.py`).
- **For pTx, writes SAR ratios from the VOPs into the cache for the vendor's SAR routine.**

  Code: `sar_ratios`, `SarRatio`. Tests: *a repetition's SAR is measured against the same repetition of reference pulses*; *the checks apply no SAR limit* (`test_ir_checks.py`).
- **Refuses a VOP file for another transmit configuration.**

  Code: `CheckLimits(vop_coil=...)`. Tests: *the VOP file must name the transmit configuration the scanner reports* (`test_ir_checks.py`); *a design is made under the VOPs of the exam's transmit coil* (`test_console.py`).
- **Writes a request for SAR burst limits into the cache.**

  Code: `EnableSarBurstMode` definition. Test: *a scan asking for SAR burst limits says so in its cache* (`test_ir_repetition.py`).
- **Makes the limits and the VOP file part of the design's identity.**

  Code: `design_identity`. Test: *a design is one of the VOP file contents its SAR ratios came from* (`test_design_service.py`).

:::

## Division of responsibility

- **The interpreter** computes the design limits from the gradient
  specification and the rotation. It changes no waveform; it refuses what it
  cannot play.
- **The vendor's routines** compute SAR, RF coil heating and gradient heating,
  as for a product sequence. They may lower `design_max_grad` or
  `design_max_b1`, or lengthen a padded *Minimum* TR, from the evaluation's
  layouts ({ref}`grad-layout`), and refuse a stored design that does not fit.

## Method

```{figure} ../_static/safety.svg
:figclass: only-light

Rotated, checked on the physical axes, then refused or converted.
```

```{figure} ../_static/safety-dark.svg
:figclass: only-dark

Rotated, checked on the physical axes, then refused or converted.
```

### Physical frame

Two logical axes at 0.8 of the limit put $0.8\sqrt{2}$ of it on one physical
axis at 45°. The sequence is designed under `design_max_grad` and
`design_max_slew`, the share of the coil limit the rotation leaves each
logical axis, less a design margin. The rotated scan is checked on each
physical axis against `max_grad` and `max_slew`. The sequence function never
sees the rotation.

A scan following motion-correction poses (`pmc_enable`, `EnablePmc`) may be
turned by any rotation. It is designed under the `_any_rotation` limits, and
its root sum of squares over the axes is held to the per-axis limits.

### Slew rate and nerve stimulation

The nerve response to a ramp of step $\Delta G$ at slew rate $S$ is
$\Delta G / (b\,(c + \Delta G/S))$, for rheobase $b$ and chronaxie $c$, summed
over the axes. A design above `pns_limit` is designed again at a lower slew
rate chosen from the measured response ({ref}`slew-rate-search`). A strict
plugin is refused instead.

### Limit sources

Every call carries the scanner's `[Limits]` ({ref}`scanner-limits`).
{func}`~pulserver.ir.check_limits` skips a check whose model it is not given.

### Sound pressure and SAR

Sound pressure is that of the repetition with the most gradient energy,
filtered through the acoustic transfer function. SAR ratios relate each
subsequence's pulses to a 1 ms, 180° hard pulse in the default shim, the pulse
the vendor's SAR routine is calibrated for
({doc}`../developer-guide/internals/sar-ratios`).

## Examples

- {doc}`../generated/gallery/01-course/04_scanner_representation`: a design
  refused on PNS, accepted at a lower slew rate.
- {doc}`../api/ir`: {func}`~pulserver.ir.check_limits`, {class}`~pulserver.ir.CheckLimits`.
