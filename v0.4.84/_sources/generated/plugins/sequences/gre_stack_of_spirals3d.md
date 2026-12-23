# `gre_stack_of_spirals3d`

Scanner sequence plugin for 3D stack-of-spirals gradient echo, implemented in pypulseqpp.

The console slice count specifies the number of partitions. Each TR comprises
slab-selective excitation, a spiral interleaf with the partition-encoding
gradient, and the partition rewinder and spoiler.

Sequence function: `pypulseqpp.sequences.sequence.gre_stack_of_spirals3D_sequence.gre_stack_of_spirals3d`.
Paired reconstruction plugin: [`pics_noncart`](../recon/pics_noncart.md).

## Protocol

Console parameters exposed by this plugin and their default values.
Selecting *Minimum* for TE or TR requests the shortest duration achievable
by the sequence design.

| Entry | Argument | Default | Range or choices | Unit |
| --- | --- | --- | --- | --- |
| `imaging_mode` |  | 3d | fixed |  |
| `excitation` | `excitation` | slab | slab, spsp, nonselective |  |
| `flip` | `flip_angle_deg` | 12 | 1 to 90 | deg |
| `TE` | `te` | Minimum | 1000 to 80000; menu Minimum | us |
| `TR` | `tr` | Minimum | 2000 to 5000000; menu Minimum | us |
| `bandwidth` | `readout_bandwidth_hz` | 250000 | 1000 to 1000000 | Hz |
| `fov` | `fov` | 220 | 50 to 500 | mm |
| `nx` | `n` | 128 | 32 to 512 |  |
| `num_shots` | `n_shots` | 16 | 1 to 128 |  |
| `nslices` | `n_z` | 64 | 4 to 256 |  |
| `slice_thickness` | `slice_thickness` | 2 | 0.1 to 20 | mm |
| `Ry` | `ry` | 1 | 1 to 4 |  |
| `Rz` | `rz` | 1 | 1 to 4 |  |
| `user0`: Dummy scans, -1 until steady state | `n_dummy` | -1 | -1 to 4096 |  |
| `user3`: Partial Fourier z | `partial_fourier_z` | 1 | 0.75 to 1 |  |
| `user5`: ACS lines z | `n_acs_z` | 16 | 0 to 128 |  |
| `user42`: Variable density: 0 off, 1 on | `variable_density` | 0 | 0 to 1 |  |
| `nex` |  | 1 | 1 to 16 |  |
| `swap_phase_freq` |  | True |  |  |

:::{admonition} Source
:class: dropdown

```{literalinclude} ../../../../src/pulserver/_zoo/sequences/gre_stack_of_spirals3d.py
:language: python
```
:::

