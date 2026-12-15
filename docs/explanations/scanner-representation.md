# PulSeg representation

```{admonition} TL;DR
:class: tldr

- Each Pulseq file becomes an IR cache of base blocks, virtual segments prepared once, and a stream of segment instances.
- Segments are cut within pypulseqpp's repetition where the gradients are near zero between a readout and the next RF pulse, or at `PACK_START` and `PACK_END`.
- The interpreter reads the cache through a C89 library pulserver ships.
```

A scanner prepares each distinct piece of a sequence once, then updates only
amplitudes, phases and rotations. pulserver finds those pieces, in the terms of
PulSeg 2.1-alpha ([HarmonizedMRI/pulseg](https://github.com/HarmonizedMRI/pulseg)).
Lesson 4 of the {doc}`Course <../examples/course>` converts `gre2d`.

## Capabilities

:::{container} capabilities

- **Converts a text or binary Pulseq chain into an IR cache.**

  Code: {func}`~pulserver.ir.convert`. Tests: *a converted cache reads back as the sequence it came from*; *the scanner plays every block as its file designs it* (`test_ir.py`).
- **Segments within the repetition pypulseqpp reports.**

  Code: `src/cpp/ir/structure.cpp`. Tests: *the ir segments the repetition pypulseqpp finds*; *a hyper tr declared as pypulseqpp writes it is the repeating unit* (`test_ir_repetition.py`).
- **Cuts segments where the gradients are near zero between a readout and the next RF pulse.**

  Code: {class}`~pulserver.ir.Grouping`. Tests: *the default grouping is what a conversion does unasked*; *a grouping moves the boundaries and not the gradient* (`test_ir_grouping.py`).
- **Plays a section between `PACK_START` and `PACK_END` as one segment.**

  Code: `src/cpp/ir/structure.cpp`, `pypulseqpp.Sequence.pack_sections`. Tests: *a packed section keeps the join before each excitation inside one segment*; *contiguous packed sections are cut exactly where one ends and the next starts* (`test_ir_segments.py`).
- **Keeps the file's timing under the sequencer's constraints, or refuses the conversion.**

  Code: {class}`~pulserver.ir.SequencerTiming`, {func}`~pulserver.ir.convert`. Tests: *a long delay is a wait of its own that gives the gap back exactly*; *back to back segments are refused naming the segment and what ends it* (`test_played_time.py`).
- **Converts under the grouping and number formats a vendor file states.**

  Code: {func}`~pulserver.ir.read_vendor`, `ir_vendor_file`. Tests: *a design is converted under the vendor file its limits name*; *an unreadable vendor file is refused and stores nothing* (`test_design_service.py`).
- **Gives a repetition with other pulses, timing or gradient shapes its own segment variant.**

  Code: `src/cpp/ir/`. Tests: *repetitions that play different pulses each play their own*; *repetitions whose gradients differ in timing each play their own* (`test_ir_segments.py`).
- **Streams waves through waveform memory, lengthening a *Minimum* TR until they load in time.**

  Code: {class}`~pulserver.ir.WaveBudget`, `generate` in `pulserver.host._service`. Tests: *waves that do not fit at once stream through a ring of slots per position*; *an instance that cannot load while the one before it plays is refused* (`test_ir_waves.py`).
- **Sets triggers, digital outputs and the `NOROT` exemption per block from the labels.**

  Code: `src/cpp/ir/`. Tests: *the scan waits for a cardiac trigger without driving an output*; *the scan pulses each output and leaves norot blocks unrotated* (`test_ir_playout.py`).
- **Applies the field-of-view offset with RF and ADC frequency and phase offsets alone.**

  Code: `prescribe`. Tests: *a prescribed offset moves every readout of a file by one frequency*; *a prescribed slice offset moves every excitation by one frequency* (`test_ir.py`).
- **Writes each subsequence's sound pressure levels and SAR ratios into the cache.**

  Code: {func}`~pulserver.ir.convert`. Tests: *each file of a chain carries its sound pressure levels into the cache*; *each file of a chain carries its sar ratios into the cache* (`test_ir.py`).
- **Ships the C89 reader the interpreter links.**

  Code: `src/c/`, {func}`~pulserver.ir.play`. Tests: *a vendor cache written here loads in the scanner reader*; *a reader built for another vendor refuses the cache* (`test_ir.py`).

:::

## Division of responsibility

The scanner:

- **prepares each virtual segment once and plays its instances**;
- **generates its instructions** from waves already on its rasters;
- **applies the prescription's rotation** after each block's own.

## Method

### The PulSeg model

```{figure} ../_static/pulseg.svg
:figclass: only-light

Base blocks, virtual segments and the execution stream of segment instances.
```

```{figure} ../_static/pulseg-dark.svg
:figclass: only-dark

Base blocks, virtual segments and the execution stream of segment instances.
```

- A **base block** fixes event shapes and timing at normalised amplitude; equal ones are stored once.
- A **virtual segment** is an ordered list of base blocks, such as an excitation and readout.
- A **segment instance** is one occurrence of a segment, with its own amplitudes, rotation, offsets, shim, triggers and block durations.
- The **execution stream** is the ordered list of instances: the whole scan.

An instance plays $\mathbf{g}(t) = R\, s\, \hat{\mathbf{g}}(t)$: the base
block's normalised waveform, scaled by $s$ and rotated by $R$.

An output trigger's timing belongs to the base block: each trigger timing
needs its own block.

### Repetition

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

### Segmentation

A {class}`~pulserver.ir.Grouping` places the boundaries within the repetition:

- only between a readout and the next RF pulse, where every gradient is near
  zero, and where the `NOROT` or `PMC` label changes;
- at the start and end of a `PACK_START`/`PACK_END` section, never inside it.

A conversion keeps the file's duration or refuses
({doc}`../developer-guide/internals/ir-cache`).

### Field-of-view offset

The scanner applies the offset as RF and ADC frequency and phase offsets, so
each offset is its own design. The proxy applies the remaining phase under a
varying readout gradient ({doc}`raw-data`).

(transmit-phase-convention)=
### RF phase convention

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

### Differences from PulSeg 2.1-alpha

| Aspect | PulSeg 2.1-alpha | pulserver |
| --- | --- | --- |
| Segment boundaries | `TRID` labels (§4.2) | The {class}`~pulserver.ir.Grouping` within the repetition, and `PACK_START`/`PACK_END` |
| `TRID` | Identifies an instance's virtual segment | Carried per block; places no boundary |
| Periodicity | Not in the model | From pypulseqpp; encodes the stream |
| Multishot gradient variants | Shot variants chosen by `gradient_shot_index` | Each block instance names the shape its arbitrary gradient plays |

## Examples

- {doc}`../generated/gallery/01-course/04_scanner_representation`: `gre2d`
  converted.
- {doc}`../developer-guide/internals/ir-cache`: passes, waves, playout, cache file.
