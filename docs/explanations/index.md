# Explanations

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
