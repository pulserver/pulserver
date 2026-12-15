# Explanations

These pages follow one exam from the console to the images: a calibration scan, then a 2D spoiled gradient echo with two interleaved slices, a 64 x 64 matrix, TE set to *Minimum* and a 45° oblique prescription. Each page solves one problem the exam raises, and its solution leaves the problem the next page solves.

The operator's request for TE *Minimum* has no number until the sequence is designed, so the protocol is first resolved into what the design achieves. The resolved design is then checked against the scanner's limits, where the oblique prescription adds gradients on the physical axes, and converted into the few waveforms a scanner prepares and the stream it plays. The readouts the scanner sends carry no line or slice, so the proxy completes them from the stored design, schedules each series into a worker, and hands the reconstruction plugin one unit per slice; the coil maps those units cannot estimate themselves come from the calibration scan. Finally, the virtual scanner replaces the scanner with a signal model, so the whole exam runs without one.

| Page | Explains |
| --- | --- |
| {doc}`architecture` | The stages of a scan, the two services and the design store |
| {doc}`protocol` | How a requested protocol resolves to the protocol a design achieves |
| {doc}`safety-checks` | The scanner's limits, the checks run before a design is stored and the SAR and heating inputs |
| {doc}`scanner-representation` | Base blocks, virtual segments, segment instances and the RF phase convention |
| {doc}`raw-data` | How the proxy completes the MRD stream: counters, trajectory and field-of-view phase |
| {doc}`reconstruction-session` | The MRD messages of a series, workers, slots and forwarding |
| {doc}`reconstruction` | Gadgets, units and the images a reconstruction plugin returns |
| {doc}`calibration-context` | Reuse of coil maps and other calibration across the series of an exam |
| {doc}`virtual-scanner` | The phantom, extended phase graphs and the Fourier engine of the virtual scanner |

```{toctree}
:hidden:

architecture
protocol
safety-checks
scanner-representation
raw-data
reconstruction-session
reconstruction
calibration-context
virtual-scanner
```
