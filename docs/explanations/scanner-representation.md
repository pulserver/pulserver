# PulSeg representation

```{admonition} TL;DR
:class: tldr

- PulSeg separates reusable waveform definitions from the parameters that vary during an acquisition.
- Pulseq sequences are partitioned into virtual segments that the scanner can prepare once and execute repeatedly.
- Conversion accounts for scanner-specific waveform memory and sequencer timing constraints.
```

In a Pulseq sequence composed of many repetitions, the waveforms often differ
only in amplitude, phase or frequency offset. By separating waveform
definitions from the parameters of their individual occurrences, the IR
allows the interpreter to reuse prepared waveforms, reducing waveform memory
requirements and scan preparation time.

Pulserver converts the Pulseq sequence chain into a binary intermediate
representation (IR) derived from the [PulSeg data model](https://github.com/HarmonizedMRI/pulseg).

## Base blocks and virtual segments

```{figure} ../_static/pulseg.svg
:figclass: only-light

The hierarchy of base blocks, virtual segments and segment instances in the PulSeg representation.
```

```{figure} ../_static/pulseg-dark.svg
:figclass: only-dark

The hierarchy of base blocks, virtual segments and segment instances in the PulSeg representation.
```

The IR model distinguishes four levels:

- A **base block** specifies the event definitions and timing with normalized waveform amplitudes.
- A **virtual segment** is an ordered list of base blocks, prepared as a reusable structural unit.
- A **segment instance** is one occurrence of a virtual segment, specifying the amplitudes, frequency and phase offsets, rotations, RF shim, trigger information and variable delay durations of its constituent blocks.
- The **execution stream** is the ordered sequence of segment instances covering the entire acquisition.

For example, consider a 2D Cartesian gradient-echo acquisition in which each
repetition contains excitation, phase encoding, readout and spoiling. A
single virtual segment can represent this structure, with individual
instances specifying different phase-encoding amplitudes, RF and ADC phase
offsets, and slice-selective RF frequency offsets.

For a block with three normalized gradient waveforms $\hat{\mathbf{g}}(t)$, the physical gradient can be represented as

$$
\mathbf{g}_{\mathrm{phys}}(t)
= R_{\mathrm{presc}} R_{\mathrm{block}} \, D \, \hat{\mathbf{g}}(t),
$$

where $D$ is the diagonal matrix of gradient amplitude scales in mT/m, $R_{\mathrm{block}}$ is the block rotation, and $R_{\mathrm{presc}}$ is the prescription rotation from logical to physical coordinates. The resulting gradient vector is in mT/m. $R_{\mathrm{block}}$ is the identity when no block rotation is specified. $R_{\mathrm{presc}}$ is replaced by the identity for a block labelled `NOROT`.

## Repetition and segmentation

The repetition is determined automatically from the structure of the Pulseq
sequence. Sequence developers can suggest a longer repetition (hyper-TR)
using `TRSize` in the Pulseq `[DEFINITIONS]` section. The suggested period
is used only if it divides the sequence and the block definitions repeat over
that extent.

A repetition may contain one or more virtual segments. Their boundaries are
determined by the interpreter's grouping constraints. For example, a segment
boundary normally requires the gradients to be at rest, and RF pulses
associated with a readout are grouped with that readout.

```{figure} ../_static/repetition.svg
:figclass: only-light

A repetition partitioned into three virtual segments, with segment instances repeated over the acquisition.
```

```{figure} ../_static/repetition-dark.svg
:figclass: only-dark

A repetition partitioned into three virtual segments, with segment instances repeated over the acquisition.
```

Although segmentation is automatic, sequence developers can explicitly group
blocks into a single segment instance using the `PACK_START` and `PACK_END`
labels. The resulting grouping must remain compatible with the scanner's
constraints.

## Scanner resource requirements

Reusing waveform definitions and virtual segments reduces the requirements
for waveform and instruction memory, respectively. Waveform memory stores the
samples to be played, whereas instruction memory stores the corresponding
sequencer instructions. When all required waveforms fit in memory, they can
be stored before acquisition. Otherwise, waveform memory can be reused by
loading the waveforms required by upcoming segment instances while earlier
instances are being executed.

## Spatial prescription

The Pulseq sequence is designed in a logical coordinate system, independently
of the prescribed field-of-view position and orientation.

A translation of the field of view is implemented through transmit and receive
frequency and phase corrections, without changing the gradient waveforms.
The interpreter applies the RF corrections and the ADC frequency and phase
offsets, while the reconstruction proxy applies any residual receive phase
correction for time-varying readout gradients. Blocks labelled `NOPOS` are
exempt from the positional correction.

The prescription rotation is applied by the interpreter, rather than
incorporated into the gradient waveforms stored in the IR cache. See
{doc}`raw-data` for the receive phase correction and {doc}`rf-phase-conventions`
for the transmit and receive phase conventions.

```{note}
Sequence developers can use {func}`~pulserver.ir.convert` to generate the IR
cache and {func}`~pulserver.ir.played_blocks` to inspect the resulting block
waveforms. The {doc}`IR cache internals <../developer-guide/internals/ir-cache>`
describe the detailed conversion and segmentation rules.
```

```{tip}
The course lesson on {doc}`the scanner representation <../generated/gallery/01-course/04_scanner_representation>`
demonstrates the conversion of a 2D gradient-echo sequence to the IR cache.
```
