# IR conversion

Segmentation of a Pulseq sequence and its `NextSequence` chain into the binary
IR cache the scanner interpreter loads beside the sequence file.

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
| {obj}`~pulserver.ir.prescribe` | Move a logical-frame sequence to a prescribed field-of-view centre, in place. |
| {obj}`~pulserver.ir.check` | Timing, gradient, PNS, forbidden-band and sound pressure problems of a chain under a scanner's limits, in the physical frame. |
| {obj}`~pulserver.ir.CheckLimits` | The nerve model, forbidden bands and acoustic transfer function a chain is checked against, and the VOPs of its SAR ratios, besides the gradient limits. |
| {obj}`~pulserver.ir.sar_ratios` | The RF energy of each subsequence of a chain at the VOPs, against the same repetitions of a hard, 180°, 1 ms reference pulse. |
| {obj}`~pulserver.ir.SarRatio` | The local and global SAR ratios of one subsequence, as the cache carries them. |
| {obj}`~pulserver.ir.spl_levels` | The peak and A-weighted average sound pressure levels of each subsequence of a chain, its loudest repetition played without end, in the prescription frame. |
| {obj}`~pulserver.ir.SplLevels` | The sound pressure levels of one subsequence, as the cache carries them. |
| {obj}`~pulserver.ir.played_rf` | The definition and designed flip angle of each RF row a sequence plays, definitions numbered as the cache numbers them. |
| {obj}`~pulserver.ir.summary` | Subsequences, segments, readouts, readout labels and RF spectral statistics of a sequence, from the chain or from its cache. |
| {obj}`~pulserver.ir.play` | Every block a cache plays, resolved as the scanner's playout resolves it, with its gradient waveforms on request. |
| {obj}`~pulserver.ir.plan_waves` | Where a playout holds a cache's waves in its waveform memory, all at once or a ring of slots per position, and whether it loads them in time: the layout the cache carries, or one for another budget. |
| {obj}`~pulserver.ir.played_time` | The time a chain plays under a sequencer's segment timing, against the time its blocks take. |
| {obj}`~pulserver.ir.SequencerTiming` | How a playout's sequencer plays segments: the time between them, an active segment's tail, the shortest wait a pure delay plays and its raster, and how early it ends a segment inside the silence the segment ends on. |
| {obj}`~pulserver.ir.PlayedTime` | The time a chain plays and the time its blocks take. |
| {obj}`~pulserver.ir.WaveBudget` | The waveform memory, gradient raster, load rate and slots per position a playout affords the waves, which a cache is converted for. |
| {obj}`~pulserver.ir.Grouping` | The rule by which a repetition's blocks are grouped into virtual segments: where a boundary may fall, where it must, and which runs are split. |
| {obj}`~pulserver.ir.VendorProfile` | What a cache holds its numbers as, for the machine that reads it: a sequencer that plays integers is given integers, already scaled, so it converts nothing while it plays. |
| {obj}`~pulserver.ir.read_vendor` | The profile and grouping a vendor file states, refusing a file that states anything else or leaves a field out. |
| {obj}`~pulserver.ir.Quantity` | The format one quantity is stored in, and the SI value of one integer step. |
| {obj}`~pulserver.ir.Format` | Whether a quantity is stored as a float in its SI unit or as an integer. |
| {obj}`~pulserver.ir.sample_wave` | A cache's wave on a playout's gradient raster, as loaded into a region of its waveform memory. |
| {obj}`~pulserver.ir.playout` | Both stages of a segmented playout of a cache, the scan or its receive-gain prescan, recorded: what each position prepares, the registers of each block, what each wave reads from waveform memory and, on request, the waveforms each block plays. |
| {obj}`~pulserver.ir.Prescan` | The receive-gain calibration a playout plays instead of the scan: one subsequence, to the instance completing its readouts, after a prescan-only subsequence other than it. |
| {obj}`~pulserver.ir.channel_drives` | The largest drive each transmit channel receives in the scan, or in a prescan: what tells whether a prescan has driven every channel as hard as the scan. |
| {obj}`~pulserver.ir.receive_calibration` | The subsequence a prescan calibrates the receive gain on: the generated, prescan-only one where the cache holds it, else the only one that reads out. |
| {obj}`~pulserver.ir.receive_calibration_sequence` | The receive-gain calibration generated from a chain whose start does not stand for the rest: the excitation that bounds its signal, played twice from relaxed magnetization. |
| {obj}`~pulserver.ir.gradient_stretch` | The gradients of a subsequence's hyper-repetition-long stretch of most gradient energy, or of the one from its heaviest repetition, as corner points and on a raster: what a scanner's heating model is evaluated on. |
| {obj}`~pulserver.ir.heaviest_repetitions` | The gradients of the heaviest repetition of each sequence of a chain as designed, by the rule of `gradient_stretch`, writing no cache: what a gradient layout states. |
| {obj}`~pulserver.ir.chain` | Files of the `NextSequence` chain starting at a sequence file, in play order. |
| {obj}`~pulserver.ir.cache_path` | Cache file of a sequence file. |
