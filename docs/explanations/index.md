# Explanations

The following pages describe the acquisition, scanner execution and reconstruction
models underlying Pulserver. They complement the practical workflows in the
{doc}`../examples/course` and the interface specifications in the {doc}`../api/index`.

| Page | Scope |
| --- | --- |
| {doc}`architecture` | Acquisition pipeline, service architecture and design identity. |
| {doc}`protocol` | Parameterization, interactive protocol evaluation and timing constraints. |
| {doc}`safety-checks` | Whole-sequence checks, coordinate frames and scanner supervision. |
| {doc}`scanner-representation` | Conversion of Pulseq sequences to the intermediate representation (IR). |
| {doc}`raw-data` | Association of the sequence design with the MRD acquisition stream. |
| {doc}`reconstruction-session` | Reconstruction workers, series processing and session management. |
| {doc}`reconstruction` | Reconstruction plugin interface, k-space assembly and image formation. |
| {doc}`calibration-context` | Sharing and reuse of calibration data across an exam. |
| {doc}`virtual-scanner` | Simulation of scanner execution and MR signal acquisition without hardware. |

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
