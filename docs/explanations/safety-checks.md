# Safety checks

```{admonition} TL;DR
:class: tldr

- A design is checked under its oblique prescription, on the physical gradient axes, before it is stored.
- Checks: timing and rasters, gradient amplitude and slew, RF peak, PNS, mechanical resonance, sound pressure, VOPs.
- SAR and heating are computed by the scanner from the evaluation's layouts; the checks are estimates, not a safety guarantee.
```

A sequence that is valid Pulseq is not necessarily playable. A design is checked against the scanner's limits, under its oblique prescription, before it is stored. The checks compute estimates; passing them does not establish scanner or patient safety, and the scanner's own routines have the last say.

## Scanner limits

- **Hardware.** Gradient amplitude and slew rate, RF peak amplitude, dead times and rasters. A violation cannot be played.
- **Physiological.** A fast-changing gradient induces currents in the body. Above a threshold it stimulates peripheral nerves (PNS), which the operator feels as tingling or twitching.
- **Mechanical.** The gradient coil has resonances. A gradient train that drives one wears the hardware and can damage it, so forbidden frequency bands are avoided or the amplitude is limited.
- **Energy.** RF deposits heat in tissue (SAR) and in the transmit chain, and gradients heat the coil. These depend on the whole repetition, so the scanner costs them from the layouts the plugin states.
- **Acoustic.** Gradient switching is loud. IEC 60601-2-33 bounds the peak and the weighted average sound pressure.

## Logical and physical axes

A sequence is designed on logical axes (readout, phase, slice) that the prescription rotates onto the scanner's physical axes. Two logical gradients can add on one physical axis. With rotation matrix $R$ and logical gradient vector $\mathbf{g}$, the physical gradient is

$$
\mathbf{g}_\text{phys} = R\,\mathbf{g},
$$

where:

- $\mathbf{g}$ is the gradient amplitude on the logical axes, in mT/m;
- $R$ is the 3x3 rotation from logical to physical axes;
- $\mathbf{g}_\text{phys}$ is the amplitude on the physical axes, in mT/m.

Worked example. The 45° prescription of the gradient echo turns its readout and phase-encode axes about the slice axis. Where both logical gradients play at 0.8 of the coil limit at once, as during the spoiler, they add to $0.8\sqrt{2} \approx 1.13$ of the limit on one physical axis. The sequence is therefore designed under `design_max_grad` and `design_max_slew`, the share of the coil limit the rotation leaves every logical axis less a design margin, and the rotated scan is checked on each physical axis against `max_grad` and `max_slew`. The sequence function never sees the rotation. Blocks labelled `NOROT` are checked as they play, unrotated.

A scan that follows motion-correction poses may be turned by any rotation. It is designed under the `any_rotation` limits, and its root sum of squares over the axes is held to the per-axis limits.

## Nerve stimulation

A gradient ramp of step $\Delta G$ at slew rate $S$ drives a nerve response

$$
r = \frac{\Delta G}{b\,\bigl(c + \Delta G/S\bigr)},
$$

where:

- $\Delta G$ is the step of the gradient ramp, in mT/m;
- $S$ is the slew rate of the ramp, in T/m/s;
- $b$ is the rheobase of the nerve model, in mT/m;
- $c$ is the chronaxie, in ms.

The responses are summed over the axes. A design whose response exceeds the PNS limit is designed again at a lower slew rate chosen from the measured response. A plugin declared strict is refused instead. The scanner's own nerve model, a SAFE model, replaces the chronaxie model where it is given.

## Checks before storage

Every file of a scan, generated or imported, is checked and nothing is stored on a violation. The checks are:

- timing: gradient continuity, dead times, ringdown, and RF and gradient samples on the scanner's rasters;
- gradient amplitude and slew rate on the physical axes;
- RF peak amplitude against the coil's peak B1;
- spacing of readouts, and a block that plays an RF pulse and an ADC together;
- the length of an arbitrary gradient against the waveform memory;
- PNS under the scanner's nerve model;
- gradient trains in forbidden mechanical-resonance bands;
- sound pressure of the loudest repetition, held to 140 dB peak and 99 dB(A) average;
- the VOP file, which must name the transmit configuration the scanner reports.

A check is skipped when the scanner does not supply its model. Every check but sound pressure is mandatory on a scanner.

```{figure} ../_static/safety.svg
:figclass: only-light

A design is rotated, checked on the physical axes, then refused or converted.
```

```{figure} ../_static/safety-dark.svg
:figclass: only-dark

A design is rotated, checked on the physical axes, then refused or converted.
```

## SAR and heating

SAR, RF coil heating and gradient heating are computed by the scanner's routines, as for a product sequence. pulserver supplies their inputs: the RF and gradient layouts of the evaluation and, for parallel transmit, SAR ratios from the virtual observation points (VOPs). A SAR ratio relates each subsequence's pulses to a 1 ms, 180° hard pulse in the default shim, the pulse the scanner's SAR routine is calibrated for. The scanner may lower the gradient amplitude or peak B1 the design is held to, or lengthen a padded *Minimum* $T_R$, and refuse a stored design that does not fit. The limits and the VOP file are part of the design's identity, so a design is always the one that was checked.

## Checks in code

```python
from pulserver import ir

limits = ir.CheckLimits(pns_limit=0.8, adc_gap=10e-6, wave_memory=2e-3)
problems = ir.check_limits(path, system, rotation=rotation, limits=limits)
```

- `path` is a Pulseq file of the design and `system` the scanner's gradient and RF limits, a {class}`pypulseqpp.Opts`.
- `rotation` is the 3x3 prescription rotation; every block but those labelled `NOROT` is checked after it, on the physical axes.
- {class}`~pulserver.ir.CheckLimits` carries the models a scanner supplies: the PNS limit as a fraction of threshold, the readout gap and the waveform memory here. A check without its model is skipped.
- {func}`~pulserver.ir.check_limits` returns one message per violation; an empty list passes, and the design calls store nothing otherwise.

## Wrapping up

The gradient echo is designed under the share of the limits its 45° rotation leaves each logical axis, and checked on the physical axes before it is stored. A checked design is still a Pulseq file of thousands of blocks, while a scanner prepares only a few waveforms and plays them many times ({doc}`scanner-representation`).

```{note}
{func}`~pulserver.ir.check_limits` and {class}`~pulserver.ir.CheckLimits` run the checks; {doc}`../api/ir` lists the objects.
```

```{tip}
{doc}`../generated/gallery/01-course/04_scanner_representation` refuses a design on PNS and accepts it at a lower slew rate.
```
