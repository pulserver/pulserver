# MRD enrichment

```{admonition} TL;DR
:class: tldr

- The proxy rewrites each MRD stream from the design the header names, before any reconstruction code reads it.
- Every readout gets counters, flags, echo sample and, where needed, trajectory from the sequence.
- Samples are left as received, except for the field-of-view phase the scanner's offsets cannot apply.
```

The scanner's client sends every readout as line 0 of slice 0. The sequence
knows each readout's line, slice, echo and navigator, and its k-space
position. The proxy writes these into the stream, which stays ISMRMRD v1, so a
recon plugin receives what a product reconstruction receives. Lesson 6 of the
{doc}`Course <../examples/course>` prints the stream before and after.

## Background

A scanner sends raw data as a stream of readouts, each a block of complex
samples per receiver channel with a header. The header fields the
reconstruction relies on, the counters, state which line, slice, echo and
repetition each readout belongs to. A product sequence writes them from its
loop structure.

A Pulseq sequence has no loops the scanner understands. Its readouts carry
*labels* (`LIN`, `SLC`, `ECO`, ...) that say what each encodes, and its
definitions give the matrix and field of view. The scanner's client does not
see them, so every readout reaches the proxy as line 0 of slice 0 and cannot
be sorted into k-space. The proxy therefore completes the stream from the
stored design: it writes each readout's counters, the encoding spaces and the
trajectory into the stream, and the reconstruction receives what a product
reconstruction receives.

The field-of-view offset is part of this. The scanner plays it as a frequency
and phase offset per readout, which shifts the image correctly only when the
readout gradient is constant; for ramp-sampled and non-Cartesian readouts the
proxy adds the remaining phase.

## Capabilities

:::{container} capabilities

- **Sets encoding counters from the Pulseq labels in force at each readout.**

  Code: {class}`~pulserver.proxy.SequenceTable`. Tests: *counters are the labels each readout sees* (`test_enrich.py`); *labels are the values in force at each readout* (`test_mrd_sequence.py`).
- **Sets first-in, last-in and navigator flags.**

  Code: {class}`~pulserver.proxy.SequenceTable`. Tests: *a slice closes once per echo*; *only the last readout of a chain ends the measurement* (`test_enrich.py`).
- **Describes each encoding space: full-echo readout, 2D slices as slices, navigators apart.**

  Code: {doc}`pulserver.proxy <../api/proxy>`. Tests: *the header describes each encoding space*; *the encoded readout is the full echo with its oversampling* (`test_enrich.py`).
- **Centres the encoding limits on the sequence's k-space centre.**

  Code: {doc}`pulserver.proxy <../api/proxy>`. Tests: *the limits centre is the centre line the sequence defines*; *the limits centre is the middle of the lines when the sequence defines none* (`test_enrich.py`).
- **Sets each readout's echo sample to the design's k-space centre.**

  Code: {class}`~pulserver.proxy.SequenceTable`. Tests: *the echo index is the design centre sample*; *reversed lines meet the echo at the mirrored sample* (`test_mrd_sequence.py`).
- **Attaches a trajectory to non-Cartesian and ramp-sampled readouts only.**

  Code: `Sequence.adc_kspace` (pypulseqpp). Tests: *a non cartesian readout carries its absolute k*; *a ramp sampled cartesian readout carries its k as one axis* (`test_enrich.py`).
- **Integrates k one run of readouts at a time; memory does not grow with the scan.**

  Code: {class}`~pulserver.proxy.SequenceTable`. Tests: *k integrated a run at a time is k integrated from the first block*; *a spin echo train keeps the k its refocusing pulses reverse* (`test_mrd_sequence.py`).
- **Applies the field-of-view phase the scanner's offsets cannot.**

  Code: {doc}`pulserver.proxy <../api/proxy>`. Tests: *a curving readout carries the phase its receiver cannot apply*; *a steady readout needs no curve* (`test_enrich.py`).
- **Centres the reconstruction grid on the field of view.**

  Code: `SequenceTable.grid_offset_m`. Tests: *the reconstruction grid is centred half a voxel from an fft one* (`test_enrich.py`); *a point off the centre reconstructs where it was acquired* (`test_proxy.py`).
- **Writes TR, TE, TI and flip angles into the header, measuring those the sequence does not define.**

  Code: {doc}`pulserver.mrd <../api/mrd>`. Tests: *te and tr a sequence does not define are the ones pypulseqpp measures*; *the header lists every flip angle the sequence plays* (`test_mrd_sequence.py`, `test_enrich.py`).
- **Refuses a stream that does not match the design.**

  Code: {doc}`pulserver.proxy <../api/proxy>`. Tests: *a gap in the scan counters stops the series unreconstructed* (`test_proxy.py`); *an acquisition shorter than its row is refused* (`test_enrich.py`).

:::

## Division of responsibility

- **The scanner's client** sends every readout in play order, with the design identifier and the recon plugin's name.
- **The recon plugin** sorts readouts into k-space by their counters ({doc}`reconstruction`).

## Method

### Field-of-view phase

The scanner plays the offset as frequency and phase offsets at the centre of
each window ({doc}`scanner-representation`). That is the whole phase only under
a constant readout gradient. On ramp-sampled and non-Cartesian readouts the
proxy applies the remainder:

$$
\phi(t) = 2\pi\, \mathbf{c} \cdot \bigl(\mathbf{k}(t) - \mathbf{k}(t_c)
- \dot{\mathbf{k}}(t_c)\,(t - t_c)\bigr),
$$

with $\mathbf{c}$ the offset along the logical axes and $t_c$ the window
centre. An ADC phase modulation stored in the file is not applied, since it
would add to the converted shift.

### Trajectory

Acquisitions are matched to the design's readouts by position in the stream
({class}`~pulserver.proxy.SequenceTable`). k is the gradient integral in 1/m,
reset at each excitation. A plugin reads it in grid units through
{meth}`~pulserver.recon.ReconBuffer.grid_trajectory`
({doc}`../developer-guide/internals/reconstruction-proxy`).

## Examples

- {doc}`../generated/gallery/01-course/06_reconstruction_plugin`: a stream
  before and after enrichment.
- {doc}`../api/proxy`: the enrichment interface.
