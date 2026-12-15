# Explanations

A pulserver exam runs a Pulseq sequence on a clinical scanner as a product sequence runs: the console's protocol resolves to what the design achieves, the design is checked against the scanner's limits and converted into the waveforms and stream the scanner plays, and the raw data it sends are completed from the stored design and reconstructed series by series, slice by slice, with calibration shared across the exam. The pages below follow one such exam, a calibration scan and an oblique 2D gradient echo with TE set to *Minimum*, through each of these steps in turn, and end with the virtual scanner that runs the same exam without hardware.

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
