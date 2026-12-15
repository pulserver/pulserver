# Explanations

The pages follow one exam: a calibration scan, then a 2D spoiled gradient echo of two interleaved slices with TE set to *Minimum*, prescribed 45° oblique.

| Page | Question it answers |
| --- | --- |
| {doc}`architecture` | Where does each stage of the exam run, and how does the reconstruction find the design? |
| {doc}`protocol` | What echo time does *Minimum* resolve to? |
| {doc}`safety-checks` | May the scanner play that design at a 45° prescription? |
| {doc}`scanner-representation` | How does the scanner play a design of thousands of blocks from a few waveforms? |
| {doc}`raw-data` | Which line and slice does each readout the scanner sends encode? |
| {doc}`reconstruction-session` | How are the exam's series reconstructed as they arrive? |
| {doc}`reconstruction` | How does each slice become an image before the series ends? |
| {doc}`calibration-context` | Where do the coil maps of a slice come from? |
| {doc}`virtual-scanner` | How does the exam run without a scanner? |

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
