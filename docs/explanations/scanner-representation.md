# PulSeg representation

```{admonition} TL;DR
:class: tldr

- Each Pulseq file becomes an IR cache in PulSeg's terms: base blocks, virtual segments prepared once, and a stream of segment instances.
- The repetition is pypulseqpp's period of the block table; segments are cut within it between a readout and the next RF pulse where the gradients are near zero, or at the sections `PACK_START` and `PACK_END` mark.
- The interpreter reads the cache through a C89 library pulserver ships.
```

A scanner plays faster and loads less when it prepares each distinct piece of
the sequence once and then only updates amplitudes, phases and rotations.
pulserver finds those pieces in each file of a `NextSequence` chain, in the
terms of PulSeg 2.1-alpha ([HarmonizedMRI/pulseg](https://github.com/HarmonizedMRI/pulseg)).
Lesson 4 of the {doc}`Course <../examples/course>` converts `gre2d` and
examines its segments.

## Capabilities

:::{container} capabilities

- **Converts a text or binary Pulseq chain into an IR cache that plays every block as designed.**

  Code: {func}`~pulserver.ir.convert`. Tests: *a converted cache reads back as the sequence it came from*; *the scanner plays every block as its file designs it*; *a binary file segments into the scan its text does*; *a chain plays its prescan file then its scan* (`test_ir.py`).
- **Takes the repetition pypulseqpp reports, and segments within it.**

  Code: `src/cpp/ir/structure.cpp`. Tests: *the ir segments the repetition pypulseqpp finds*; *a hyper tr declared as pypulseqpp writes it is the repeating unit* (`test_ir_repetition.py`).
- **Treats a sequence that does not repeat as one repetition, however long it plays.**

  Code: `src/cpp/ir/structure.cpp`. Tests: *a sequence that does not repeat is one repetition*; *a sequence that does not repeat is one repetition however long it plays* (`test_ir_repetition.py`); *a repetition past a 32 bit count of microseconds reads the same in the scanner reader* (`test_ir.py`).
- **Cuts virtual segments only where every gradient is near zero, between a readout and the next RF pulse, under a tunable grouping.**

  Code: {class}`~pulserver.ir.Grouping`. Tests: *the default grouping is what a conversion does unasked*; *a grouping moves the boundaries and not the gradient* (`test_ir_grouping.py`); *a gradient its file ends live may not end the repetition* (`test_ir.py`); *a spin echo plays its excitation refocusing and readout in one segment*; *a t2 preparation is not cut between its pulses* (`test_ir_segments.py`).
- **Plays a section marked with `PACK_START` and `PACK_END` as one segment, cut at its start and end only.**

  Code: `src/cpp/ir/structure.cpp`, `pypulseqpp.Sequence.pack_sections`. Tests: *a packed section keeps the join before each excitation inside one segment*; *contiguous packed sections are cut exactly where one ends and the next starts*; *a packed section starting under a gradient is refused*; *a rotation change inside a packed section is refused*; *a long pure delay inside a packed section stays one of its blocks*; *a pure delay after a packed section is its quiet tail unless it is a wait of its own* (`test_ir_segments.py`).
- **Keeps the time the file states under a sequencer's timing, or refuses the conversion.**

  Code: {class}`~pulserver.ir.SequencerTiming`, {func}`~pulserver.ir.convert`. Tests: *a long delay is a wait of its own that gives the gap back exactly*; *a short delay after a spoiler stays in its segment as its quiet tail*; *back to back segments are refused naming the segment and what ends it*; *an output busy past the end of its segment is refused naming its block* (`test_played_time.py`); *a repetition closed by a delay longer than one inside it ends on its own silence*; *a segment lasts what its repetition plays after a longer delay first in the file*; *a pure delay between pulses is defined at its own length after a longer wait* (`test_ir_segments.py`); *a shipped sequence at its shortest tr plays each segment for what its file states* (`test_limits.py`).
- **Converts under the grouping and number formats a vendor file states.**

  Code: {func}`~pulserver.ir.read_vendor`, `ir_vendor_file`. Tests: *a design is converted under the vendor file its limits name*; *an unreadable vendor file is refused and stores nothing* (`test_design_service.py`); *a vendor file stating anything else is refused* (`test_ir_vendor.py`).
- **Gives repetitions that differ in pulses, timing or arbitrary gradients their own segment variant.**

  Code: `src/cpp/ir/`. Tests: *repetitions that play different pulses each play their own*; *repetitions whose gradients differ in timing each play their own* (`test_ir_segments.py`).
- **Streams waves through waveform memory, and refuses a conversion whose waves cannot load in time; a *Minimum* TR is lengthened until they do.**

  Code: {class}`~pulserver.ir.WaveBudget`, `generate` in `pulserver.host._service`. Tests: *waves that do not fit at once stream through a ring of slots per position*; *an instance that cannot load while the one before it plays is refused* (`test_ir_waves.py`); *the shortest tr is lengthened until the waves stream in and the design states it*; *a tr asked for too short to stream the waves in is refused naming one that is not* (`test_design_service.py`).
- **Sets triggers, digital outputs and the `NOROT` exemption per block, as the labels state.**

  Code: `src/cpp/ir/`. Tests: *the scan waits for a cardiac trigger without driving an output*; *the scan pulses each output and leaves norot blocks unrotated* (`test_ir_playout.py`).
- **Moves the design to the field-of-view offset with RF and ADC frequency and phase offsets alone.**

  Code: `prescribe`. Tests: *a prescribed offset moves every readout of a file by one frequency*; *a prescribed slice offset moves every excitation by one frequency* (`test_ir.py`).
- **Writes the sound pressure levels and SAR ratios of each subsequence into the cache.**

  Code: {func}`~pulserver.ir.convert`. Tests: *each file of a chain carries its sound pressure levels into the cache*; *each file of a chain carries its sar ratios into the cache* (`test_ir.py`).
- **Ships the C89 reader and playout the interpreter links, tested 32-bit and vendor-tagged.**

  Code: `src/c/`, {func}`~pulserver.ir.play`. Tests: *a vendor cache written here loads in the scanner reader*; *a reader built for another vendor refuses the cache* (`test_ir.py`).

:::

## Division of responsibility

- **Prepares each virtual segment once and plays its instances**, loading waves into waveform memory on the cache's schedule.
- **Generates the scanner's instructions** from waves already on its rasters ({doc}`safety-checks`).
- **Applies the prescription's rotation**, after each block's own.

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

- A **base block** fixes the shapes and timing of its events at normalised amplitude; equal ones are stored once.
- A **virtual segment** is an ordered list of base blocks, such as an excitation and readout.
- A **segment instance** is one occurrence of a segment: gradient scales and rotation, swapped gradient waveforms, RF amplitude, offsets and shim, ADC offsets or no acquisition, triggers, outputs and block durations.
- The **execution stream** is the ordered list of instances, and it is the whole scan.

An output trigger's delay and duration belong to the base block: blocks that
differ only in them share one, and every instance fires the first block's
trigger. Varying the trigger timing takes a block of its own duration per
timing.

An instance plays $\mathbf{g}(t) = R\, s\, \hat{\mathbf{g}}(t)$: the base
block's normalised waveform, scaled by $s$ and rotated by $R$.

### Repetition detection

The repetition, the TR the scanner prepares for, is what
`pypulseqpp.Sequence.repetition` reports for each file of the chain. It starts
at the first block and is the first of these that applies:

1. A `TRSize` definition in the file, when it is shorter than the sequence,
   divides it and the blocks repeat it: a hyper-TR.
2. The shortest period of the block definitions that every later block
   repeats, the last copy possibly cut short.
3. The shortest period dividing the sequence over which blocks match in
   duration and in the channels they play, so that shots with their own
   pulses or gradient shapes still repeat.
4. Otherwise the whole file is one repetition, however long. Nothing holds a
   repetition's samples: the timing and RF costing walk its blocks and plays,
   and gradient heating is costed over stretches of at most `PULSEG_STRETCH_US`.

A slice played with its own preparation and dummy shots is therefore one
repetition, and a block played once makes the whole file one. The segment IDs
of the execution stream are then run-length encoded over the shortest period
the whole stream repeats with.

```{figure} ../_static/repetition.svg
:figclass: only-light

One repetition of three segments played N times: IDs stored once, parameters per instance.
```

```{figure} ../_static/repetition-dark.svg
:figclass: only-dark

One repetition of three segments played N times: IDs stored once, parameters per instance.
```

### Segmentation

Within the repetition, a {class}`~pulserver.ir.Grouping` decides where one
virtual segment ends and the next begins.

- A boundary falls only between a readout and the next RF pulse, where every
  gradient is near zero, and where the `NOROT` or `PMC` label changes.
- A section marked `PACK_START` and `PACK_END` is one segment, cut at its start
  and end only.
- Under a sequencer's timing, a conversion preserves the file's duration or
  refuses it, naming the segment that ends with too little silence.

A repetition whose pulses, timing or arbitrary gradients differ from the first
plays its own variant of a segment. The rules, the segment timing and the
vendor file that states the grouping are in
{doc}`../developer-guide/internals/ir-cache`.

### Field-of-view offset

The scanner applies the offset as RF and ADC frequency and phase offsets at
the middle of each window, so two offsets give two caches and two designs. The
remaining phase under a varying readout gradient is applied by the proxy
({doc}`raw-data`).

(transmit-phase-convention)=
### RF phase convention

Phases and frequencies keep Pulseq's units: an RF phase shape holds cycles, RF
and ADC phase offsets and RF shim phases are in radians, and frequency offsets
are in hertz. The ppm offsets are resolved to hertz and radians at the
scanner's Larmor frequency when the IR is built.

An RF waveform $b_c(t)$ and an RF shim weight $w_c$ are the complex drive of
transmit channel $c$, the envelope of a carrier $e^{+i\omega_0 t}$. Protons
precess clockwise about the static field, and the part of the field that turns
them is the conjugate of the drive times the channel's transmit sensitivity
$s^+_c$, the rotating field of a unit drive:

$$
b^+(\mathbf{r}, t) = \sum_c \overline{w_c\, b_c(t)}\; s^+_c(\mathbf{r}).
$$

A drive of phase $+\phi$, on one channel through its shim weight or its
waveform, or on every channel through the pulse's phase offset, turns the
excited magnetization and the reconstructed image by $-\phi$; an ADC phase
offset of $+\theta$ turns them by $+\theta$, so a receiver that follows the
pulse's phase offset cancels it. A pulse of phase zero tips $+z$ towards $+y$.
The virtual scanner follows the same convention, and the VOP check
takes the drives as they are written: the SAR of a pulse is $v^H Q\, v$ for
$v_c = d\, w_c\, b_c(t)$, with $d$ the drive per hertz of RF amplitude.

A per-channel image of a small-angle excitation has the phase of $s^+_c$ plus
the receive phase and a constant. A shim fitted to such maps under the model
$\sum_c w_c\, s^+_c$ is written as $\overline{w_c}$.

### Differences from PulSeg 2.1-alpha

| Aspect | PulSeg 2.1-alpha | pulserver |
| --- | --- | --- |
| Segment-instance boundaries | Marked by the sequence designer with `TRID` labels (§4.2) | Found within the repetition under the {class}`~pulserver.ir.Grouping`, and at the start and end of each section the designer packs with `PACK_START` and `PACK_END` |
| `TRID` | Identifies the virtual segment an instance plays | Carried with each block; it places no segment boundary |
| Periodicity | Not part of the model | Taken from pypulseqpp when present, and used to encode the stream |
| Multishot gradient variants | One base block with shot variants, chosen per instance by the optional `gradient_shot_index` | No shot index: each block instance names the shape its arbitrary gradient plays, so one base block plays a different shape per instance |

## Examples

- {doc}`../generated/gallery/01-course/04_scanner_representation`: `gre2d`
  converted, its segments, and what changes from one TR to the next.
- {doc}`../developer-guide/internals/ir-cache`: the conversion passes, waves,
  the two stages of a playout and the cache file.
- {doc}`../api/ir`: the conversion interface.
