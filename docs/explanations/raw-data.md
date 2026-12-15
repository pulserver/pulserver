# MRD enrichment

```{admonition} TL;DR
:class: tldr

- Readouts reach the proxy without the line and slice they encode; the proxy restores the MRD counters from the stored design's labels.
- Non-Cartesian and ramp-sampled readouts get their trajectory, integrated from the gradients.
- The field-of-view phase the scanner cannot apply on non-constant readout gradients is applied by the proxy.
```

A scanner sends raw data as a stream of readouts, each a block of complex samples per receiver channel with a header. The readouts of a Pulseq sequence reach the reconstruction proxy without the line and slice they encode; the proxy completes the stream from the stored design, so that a reconstruction plugin receives what a product reconstruction receives, and carries the field-of-view offset into the data.

## Counters and encoding spaces

The header fields the reconstruction relies on, the **counters**, state which line, slice, echo and repetition each readout belongs to. A product sequence writes them from its loop structure. A Pulseq sequence has no loops the scanner understands. Its readouts carry **labels** (`LIN`, `SLC`, `ECO`, ...) that say what each encodes, and its definitions give the matrix and field of view. The scanner's client does not see them, so every readout reaches the proxy as line 0 of slice 0 and cannot be sorted into k-space.

The proxy writes into the stream, which stays ISMRMRD v1:

- the counters, from the labels in force at each readout;
- first-in, last-in and navigator flags;
- the encoding spaces: the full-echo readout with its oversampling, 2D slices as slices and navigators apart;
- the encoding limits, centred on the sequence's k-space centre or, when it defines none, on the middle of the lines;
- the echo sample of each readout, at the design's k-space centre; reversed lines meet the echo at the mirrored sample;
- TR, TE, TI and every flip angle, measured where the sequence does not define them.

A stream that does not match the design is refused: a gap in the scan counters stops the series unreconstructed.

Worked example. The gradient echo's 128 readouts, of 128 samples each with twofold readout oversampling, arrive all labelled line 0 of slice 0. The design lists 128 readouts in play order, with line numbers 0 to 63 in its `LIN` labels and slices 0 and 1 in its `SLC` labels. The proxy matches the n-th acquisition to the n-th readout of the design and writes both counters, and the reconstruction sorts each slice's readouts by line into a 64 x 128 k-space.

## Trajectory

k is the gradient integral

$$
\mathbf{k}(t) = \frac{\gamma}{2\pi} \int_{t_0}^{t} \mathbf{g}(\tau)\, d\tau,
$$

where:

- $\mathbf{g}$ is the gradient waveform on the logical axes, in T/m;
- $\gamma/2\pi$ is the gyromagnetic ratio in Hz/T;
- $t_0$ is the most recent excitation, where k is reset;
- $\mathbf{k}$ is in 1/m.

A trajectory is attached to non-Cartesian and ramp-sampled readouts only; a Cartesian readout on the flat top needs none. k is integrated one run of readouts at a time, so memory does not grow with the scan, and a spin echo train keeps the k its refocusing pulses reverse. Acquisitions are matched to the design's readouts by position in the stream. A plugin reads k in grid units through {meth}`~pulserver.recon.ReconBuffer.grid_trajectory`, and the reconstruction grid is centred half a voxel from an FFT one, so a point off the centre reconstructs where it was acquired.

## Field-of-view phase

The scanner plays a field-of-view offset as a frequency and phase offset at the centre of each readout window. That is the whole phase only under a constant readout gradient. On ramp-sampled and non-Cartesian readouts the proxy applies the remainder:

$$
\phi(t) = 2\pi\, \mathbf{c} \cdot \bigl(\mathbf{k}(t) - \mathbf{k}(t_c) - \dot{\mathbf{k}}(t_c)\,(t - t_c)\bigr),
$$

where:

- $\mathbf{c}$ is the offset along the logical axes, in m;
- $t_c$ is the centre of the readout window;
- $\mathbf{k}$ is the trajectory and $\dot{\mathbf{k}}$ its derivative, in 1/m and 1/(m s).

An ADC phase modulation stored in the file is not applied, since it would add to the shift the conversion already made. Samples are otherwise left as received.

## The design table in code

```python
from pulserver.proxy import SequenceTable

table = SequenceTable.read(path)
len(table)                 # readouts the design plays
table.spaces[0].matrix     # (readout, phase encodes, partitions)
```

- {meth}`~pulserver.proxy.SequenceTable.read` reads the stored design's Pulseq file and lists its readouts in play order, with the counters, flags, echo sample and trajectory of each.
- The proxy matches the n-th acquisition of the stream to the n-th row and writes that row into the acquisition's header.
- `spaces` describes each encoding space, from which the proxy writes the encoding section of the MRD header.

## Wrapping up

The 128 readouts of the gradient echo reach the reconstruction with their line and slice, their echo sample and, where needed, their trajectory. An enriched stream is one series, but an exam sends several, each needing a worker, memory and possibly a GPU while the next one is already arriving ({doc}`reconstruction-session`).

```{note}
{class}`~pulserver.proxy.SequenceTable` holds the design's readouts, and {doc}`../api/proxy` and {doc}`../api/mrd` list the enrichment and the MRD objects. {doc}`../developer-guide/internals/reconstruction-proxy` states the placement rules.
```

```{tip}
{doc}`../generated/gallery/01-course/06_reconstruction_plugin` prints a stream before and after enrichment.
```
