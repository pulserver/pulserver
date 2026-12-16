# IR conversion API

Conversion of a Pulseq `NextSequence` chain into the IR cache the scanner
loads, its checks and its playout.

```{eval-rst}
.. currentmodule:: pulserver.ir
```

The chain is read with `pypulseqpp.Sequence`, text or binary. Event
deduplication, segmentation of the repetition pypulseqpp finds, and the
execution stream are computed in the compiled extension, and the cache is
written by the C library
the interpreter reads it back with. The files are read in the logical frame and
moved to the prescribed field-of-view offset before they are segmented. ADC
phase modulation is not stored in the cache; the reconstruction proxy computes
the phase an offset adds to a readout from the sequence and the offset. The
representation is described in {doc}`../explanations/scanner-representation`, and
the cache layout in {doc}`../developer-guide/internals/ir-cache`.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.ir.convert` | Segment a sequence file and write its IR cache beside it. |
| {obj}`~pulserver.ir.check_limits` | Timing, gradient, PNS, forbidden-band and sound pressure problems of a chain under a scanner's limits, in the physical frame. |
| {obj}`~pulserver.ir.CheckLimits` | The nerve model, forbidden bands and acoustic transfer function a chain is checked against, and the VOPs of its SAR ratios, besides the gradient limits. |
| {obj}`~pulserver.ir.segmentation` | Subsequences, segments, readouts, readout labels and RF spectral statistics of a sequence, from the chain or from its cache. |
| {obj}`~pulserver.ir.played_blocks` | Every block a cache plays, resolved as the scanner's playout resolves it, with its gradient waveforms on request. |
| {obj}`~pulserver.ir.chain_files` | Files of the `NextSequence` chain starting at a sequence file, in play order. |
