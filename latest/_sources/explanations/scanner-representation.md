# PulSeg representation

```{admonition} TL;DR
:class: tldr

- A scanner prepares a few waveforms and plays them many times; a sequence is converted into that form.
- The model is PulSeg's: base blocks, virtual segments, segment instances and the execution stream.
- Between repetitions only gradient amplitudes and the RF and ADC phase and frequency change.
```

A scanner does not hold thousands of distinct waveforms. It prepares a few and plays them many times, changing only what each repetition needs. The checked gradient echo is converted into that form, in the terms of PulSeg 2.1-alpha ([HarmonizedMRI/pulseg](https://github.com/HarmonizedMRI/pulseg)): base blocks, virtual segments, segment instances and the execution stream, with the RF phase convention the cache uses.

## Distinct waveforms

A scan of 64 phase-encoding lines is 64 repetitions of a gradient echo, each a handful of blocks. Between repetitions only a few things change: the phase-encode gradient amplitude and the RF phase of the spoiling schedule. Preparing a waveform is slow compared with playing it, so the fewer distinct waveforms a scan has, the faster it starts and the less memory it takes.

## The PulSeg model

```{figure} ../_static/pulseg.svg
:figclass: only-light

Base blocks, virtual segments and the execution stream of segment instances.
```

```{figure} ../_static/pulseg-dark.svg
:figclass: only-dark

Base blocks, virtual segments and the execution stream of segment instances.
```

- A **base block** fixes event shapes and timing at normalised amplitude; equal blocks are stored once.
- A **virtual segment** is an ordered list of base blocks that the scanner prepares together, such as an excitation followed by a readout.
- A **segment instance** is one occurrence of a segment, with its own amplitudes, rotation, offsets, shim, triggers and block durations.
- The **execution stream** is the ordered list of segment instances: the whole scan.

An instance plays

$$
\mathbf{g}(t) = R\, s\, \hat{\mathbf{g}}(t),
$$

where:

- $\hat{\mathbf{g}}(t)$ is the base block's normalised gradient waveform;
- $s$ is the instance's amplitude scale;
- $R$ is the rotation of the prescription, applied after each block's own.

An output trigger's timing belongs to the base block, so each trigger timing needs its own block.

Worked example. In the gradient echo, one excitation, readout and spoiler form one virtual segment. The dummy repetitions that reach the steady state and the 2 slices of 64 lines all play it, so the execution stream holds those 128 instances and the dummies, all of one segment. They differ only in the phase-encode amplitude scale, the RF and ADC phase of the spoiling schedule and the RF frequency that selects each slice. The scanner prepares the segment once and plays the stream.

## Repetition

The repetition is what `pypulseqpp.Sequence.repetition` reports for each file.
It starts at the first block and is the first that applies of:

1. a `TRSize` definition shorter than the sequence that the blocks repeat (a hyper-TR);
2. the shortest period of block definitions that every later block repeats;
3. the shortest period over which blocks match in duration and active channels, so shots with their own pulses or gradient shapes still repeat;
4. the whole file.

A block played once makes the whole file one repetition.

```{figure} ../_static/repetition.svg
:figclass: only-light

One repetition of three segments played N times.
```

```{figure} ../_static/repetition-dark.svg
:figclass: only-dark

One repetition of three segments played N times.
```

## Segmentation

A {class}`~pulserver.ir.Grouping` places the segment boundaries within the repetition:

- only between a readout and the next RF pulse, where every gradient is near zero, and where the `NOROT` or `PMC` label changes;
- at the start and end of a `PACK_START`/`PACK_END` section, never inside it.

A repetition played with other pulses, timing or gradient shapes has its own segment variant. Segments are cut where a segment can end and the next begin without a discontinuity. The conversion changes no waveform and keeps the file's duration under the sequencer's timing constraints, or refuses. Waves that do not fit waveform memory at once stream through a ring of slots, and a *Minimum* $T_R$ is lengthened until they load in time.

## Field-of-view offset

The scanner applies the offset as RF and ADC frequency and phase offsets, so each offset is its own design. The proxy applies the remaining phase under a varying readout gradient ({doc}`raw-data`).

(transmit-phase-convention)=
## RF phase convention

Units are Pulseq's: phase shapes in cycles, phase offsets in radians,
frequencies in hertz; ppm offsets resolve at the Larmor frequency.

An RF waveform $b_c(t)$ and shim weight $w_c$ are the complex drive of
channel $c$, the envelope of a carrier $e^{+i\omega_0 t}$. With $s^+_c$ the
channel's transmit sensitivity, the field that rotates the protons is

$$
b^+(\mathbf{r}, t) = \sum_c \overline{w_c\, b_c(t)}\; s^+_c(\mathbf{r}).
$$

A drive phase of $+\phi$ turns the magnetization and the image by $-\phi$;
an ADC phase offset of $+\theta$ turns them by $+\theta$. A pulse of phase
zero tips $+z$ towards $+y$. The SAR of a pulse is $v^H Q\, v$ for
$v_c = d\, w_c\, b_c(t)$, with $d$ the drive per hertz of RF amplitude.

A per-channel image of a small-angle excitation has the phase of $s^+_c$ plus
the receive phase and a constant. A shim fitted to such maps under the model
$\sum_c w_c\, s^+_c$ is written as $\overline{w_c}$.

## Conversion in code

```python
from pulserver import ir

cache = ir.convert(path, system, fov_offset=(0.0, 0.0, 0.01))
```

- `path` is the checked Pulseq file and `system` the scanner limits; the conversion reads the file with pypulseqpp.
- `fov_offset` is the prescription's offset in metres along the logical axes, applied as RF and ADC frequency and phase offsets.
- {func}`~pulserver.ir.convert` writes the IR cache beside the file, with base blocks, virtual segments and the execution stream, and returns its path; it refuses where the file's timing cannot be kept.

## Wrapping up

The gradient echo becomes one virtual segment played once per line and slice, which the scanner prepares once. The stream tells the scanner what to play, not what each readout encodes: the labels stay in the design, so the readouts the scanner sends carry no line or slice ({doc}`raw-data`).

```{note}
{func}`~pulserver.ir.convert` writes the cache, {class}`~pulserver.ir.Grouping` sets the boundaries, {class}`~pulserver.ir.SequencerTiming` and {class}`~pulserver.ir.WaveBudget` hold the playout constraints, and {func}`~pulserver.ir.played_blocks` reads blocks back. {doc}`../developer-guide/internals/ir-cache` describes the passes, the cache file and how the model differs from PulSeg 2.1-alpha.
```

```{tip}
{doc}`../generated/gallery/01-course/04_scanner_representation` converts `gre2d`.
```
