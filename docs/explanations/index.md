# Explanations

Pulserver connects interactive protocol prescription, Pulseq sequence generation,
scanner execution and image reconstruction. This section describes the physical
models, data representations and computational principles underlying these
stages.

For practical examples of sequence and reconstruction development, follow the
{doc}`../examples/course`. For detailed programming interfaces, consult the
{doc}`../api/index`; for implementation details and interoperability
specifications, consult the {doc}`../technical-reference/index`.

## Acquisition

- {doc}`architecture` — Coordination of sequence design, execution and reconstruction.
- {doc}`protocol` — Interactive parameterization and timing constraints.
- {doc}`safety-checks` — Hardware, physiological and acoustic constraints.
- {doc}`scanner-representation` — Representation of pulse sequences for scanner execution.
- {doc}`rf-phase-conventions` — Transmit and receive phase conventions and RF shimming.

## Reconstruction

- {doc}`raw-data` — Encoding information, trajectories and spatial conventions.
- {doc}`reconstruction` — Streaming data processing, buffering and image formation.
- {doc}`calibration-context` — Estimation and reuse of calibration data.
- {doc}`reconstruction-session` — Series processing and computational resource management.

## Simulation

- [Virtual scanner explanations](https://pulserver.github.io/pulserver-virtual-scanner/latest/explanations/index.html) — MR signal acquisition simulation.

```{toctree}
:hidden:

architecture
protocol
safety-checks
scanner-representation
rf-phase-conventions
raw-data
reconstruction
calibration-context
reconstruction-session
```
