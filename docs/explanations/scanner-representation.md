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
Lesson 3 of the {doc}`Course <../examples/course>` converts `gre2d` and looks at
its segments.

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

  Code: {func}`~pulserver.ir.prescribe`. Tests: *a prescribed offset moves every readout of a file by one frequency*; *a prescribed slice offset moves every excitation by one frequency* (`test_ir.py`).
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

An output trigger's delay and duration belong to the base block. Blocks that
differ only in them share one, and every instance fires the first block's
trigger. To vary the trigger timing, give each timing a block of its own
duration.

An instance plays $\mathbf{g}(t) = R\, s\, \hat{\mathbf{g}}(t)$: the base
block's normalised waveform, scaled by $s$ and rotated by $R$.

### Repetition detection

The repetition, the TR the scanner prepares for, is what
`pypulseqpp.Sequence.repetition` reports for each file of the chain. It starts
at the first block and is the first of these that applies:

1. A `TRSize` definition in the file, when it is shorter than the sequence,
   divides it and the blocks repeat it. This is how you declare a hyper-TR.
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

### Segmentation rules

Within the repetition, a {class}`~pulserver.ir.Grouping` decides where one
virtual segment ends and the next begins:

- a boundary **may** fall between two blocks only where every gradient is
  within `boundary_gradient_hz_per_m` of zero at the join (100 Hz/m);
- a boundary falls only between a readout and the next RF pulse, at the
  last such join before that pulse. The pulses from the repetition's start,
  or from the first RF pulse after a readout, up to the next readout
  (preparation, excitation, refocusing) play in one segment with it, and a
  spoiler after a readout plays in the readout's segment; a readout and an RF
  pulse with no join at rest between them play in one segment;
- a boundary **must** fall where the `NOROT` or `PMC` label changes, since the
  scanner sets one prescription rotation per segment instance; a change under
  a gradient is refused;
- a **packed section**, the blocks from one marked `PACK_START` to one marked
  `PACK_END`, both included, is cut at its start and at its end and nowhere
  inside, so a train of repetitions plays from one segment. Both joins must
  be at rest, the rotation must not change inside, and its pure delays,
  however long, stay blocks of it; a pure delay right after it that is no
  wait of its own (below) ends its segment as its quiet tail, as it ends any
  segment, and the blocks after that are cut as from the repetition's start. `PACK_END` on one block and `PACK_START` on the next make two
  sections back to back, and a block carrying both is a section of its own;
- a boundary is **added** around navigator readouts (`split_navigators`),
  around pure delays that are waits of their own (`split_edge_delays`), and
  between runs that play other RF or ADC events (`split_by_pulses`,
  `split_by_readouts`).

A pure delay is a wait of its own where the sequencer's timing allows it
(below): one at least the shortest wait segment long, wherever it falls. A
shorter one stays an ordinary block of the segment around it: the quiet tail
of the segment it ends, the start of the segment it leads, or a pause between
active blocks. The segment holds it at the length its instances wait there;
where they wait different lengths, the scanner sets that wait per instance.
Without a sequencer timing, every pure delay at a segment's edge is a wait of
its own.

### Segment timing

A scanner's sequencer takes a gap after every segment instance and plays an
active one a short tail past its blocks
({class}`~pulserver.ir.SequencerTiming`). Converted under that timing, a scan
plays the time its file states, or the conversion is refused. The sequencer
ends an active instance early inside its **quiet tail**, the silence from its
last event to its end: an RF pulse counts until the time the playout keeps
busy after it, a readout likewise after its last sample, a digital output
likewise after it ends, a gradient until it returns to zero. A digital
output's busy time must end within its segment, or the conversion is refused,
naming the output's block. A segment that ends on at least the gap, the tail and the
sequencer's margin of quiet tail gives the gap back itself. Where
it does not, the pure delay after it gives back the rest together with its
own gap, and still waits the sequencer's least wait; a pure delay is a wait
of its own only where it is long enough to do so whatever ends before it, the
least wait plus two gaps and a tail
({attr}`~pulserver.ir.SequencerTiming.shortest_wait_segment_us`). A segment
followed at once by the next, with too little silence at its end, is refused,
naming the segment, the file block it ends on, what its silence counts from
and how much is missing. Such a train plays as one segment where its joins
are under a gradient or it is a packed section, or ends each segment on
enough silence, as every design made under the sequencer's limits does at the
end of each repetition, its shortest TR included. The end of a packed section is a boundary like any other:
the section, with a shorter pure delay after it as its quiet tail, ends on
enough silence, or the wait after it gives the gap back. A delay that
waits for a trigger keeps its time, which is the trigger's.
{func}`~pulserver.ir.played_time` walks the scan the same way.

A repetition whose pulses, timing or arbitrary gradients differ from the
first plays its own variant of a segment, up to 64 per segment.

### Vendor configuration

The grouping and the number formats the cache is written in are the
interpreter's, not the sequence's. An interpreter states them in a vendor file
and names it with `ir_vendor_file` in the limits it sends
({doc}`../user-guide/running`):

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
laid out for ({class}`~pulserver.ir.WaveBudget`), and the `segment_` limits
the sequencer's timing. Every field must be stated, and
{func}`~pulserver.ir.read_vendor` refuses a file that leaves one out.

### Field-of-view offset

The offset is applied by {func}`~pulserver.ir.prescribe` as RF and ADC
frequency and phase offsets at the middle of each window; the remaining phase
under a varying readout gradient is applied by the proxy ({doc}`raw-data`).
Two offsets give two caches, and two designs.

### Differences from PulSeg 2.1-alpha

| Aspect | PulSeg 2.1-alpha | pulserver |
| --- | --- | --- |
| Segment-instance boundaries | Marked by the sequence designer with `TRID` labels (§4.2) | Found within the repetition under the {class}`~pulserver.ir.Grouping`, and at the start and end of each section the designer packs with `PACK_START` and `PACK_END` |
| `TRID` | Identifies the virtual segment an instance plays | Carried with each block; it places no segment boundary |
| Periodicity | Not part of the model | Taken from pypulseqpp when present, and used to encode the stream |
| Multishot gradient variants | One base block with shot variants, chosen per instance by the optional `gradient_shot_index` | Supported without a shot index: each block instance names the shape its arbitrary gradient plays (`gx_shape_id`, `gy_shape_id`, `gz_shape_id`; the first through `pulseg_get_grad_initial_shape_id`), and the shapes are held in waveform memory, all resident or streamed through slots, so one base block plays a different shape per instance |

## Examples

- {doc}`../generated/gallery/01-course/03_scanner_representation`: `gre2d`
  converted, its segments, and what changes from one TR to the next.
- {doc}`/generated/gallery/02-tours/02_segmentation`: the segmentation of the
  shipped sequences.
- {doc}`../developer-guide/internals/ir-cache`: the conversion passes, waves,
  the two stages of a playout and the cache file.
- {doc}`../api/ir`: the conversion interface.
