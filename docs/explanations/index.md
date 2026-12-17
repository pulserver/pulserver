# Explanations

Pulserver connects interactive protocol prescription, Pulseq sequence generation,
scanner execution and image reconstruction. This section describes the physical
models, data representations and computational principles underlying these
stages.

For practical examples of sequence and reconstruction development, follow the
{doc}`../examples/course`. For detailed interface specifications, consult the
{doc}`../api/index`.

**Acquisition workflow:** Protocol prescription → Sequence design and
verification → Scanner execution → MRD enrichment → Image reconstruction.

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

- {doc}`virtual-scanner` — Simulation of MR signal acquisition from the executed pulse sequence.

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
virtual-scanner
```
