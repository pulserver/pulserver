# `se_spiral2d`

Scanner sequence plugin for 2D spiral spin echo, implemented in pypulseqpp.

Each shot comprises slice-selective excitation, slice rephasing,
slice-selective refocusing, the delay before the echo, a spiral interleaf
and the delay before the next shot. Each interleaf has its own waveform,
constructed before the loop. Shots for all slices in a packet occupy one TR.

Sequence function: `pypulseqpp.sequences.sequence.se_spiral2D_sequence.se_spiral2d`.
Paired reconstruction plugin: [`pics_noncart`](../recon/pics_noncart.md).

## Protocol

Console parameters exposed by this plugin and their default values.
Selecting *Minimum* for TE or TR requests the shortest duration achievable
by the sequence design.

| Entry | Argument | Default | Range or choices | Unit |
| --- | --- | --- | --- | --- |
| `imaging_mode` |  | 2d | fixed |  |
| `TE` | `te` | Minimum | 2000 to 200000; menu Minimum | us |
| `TR` | `tr` | 500000 | 10000 to 10000000; menu Minimum | us |
| `bandwidth` | `readout_bandwidth_hz` | 250000 | 1000 to 1000000 | Hz |
| `fov` | `fov` | 220 | 50 to 500 | mm |
| `nx` | `n` | 128 | 32 to 512 |  |
| `num_shots` | `n_shots` | 16 | 1 to 128 |  |
| `nslices` | `n_slices` | 1 | 1 to 64 |  |
| `slice_spacing` | `slice_spacing` | 0 | 0 to 100 | mm |
| `Ry` | `ry` | 1 | 1 to 4 |  |
| `slice_thickness` | `slice_thickness` | 5 | 1 to 20 | mm |
| `user0`: Dummy scans, -1 until steady state | `n_dummy` | -1 | -1 to 4096 |  |
| `user42`: Variable density: 0 off, 1 on | `variable_density` | 0 | 0 to 1 |  |
| `nex` |  | 1 | 1 to 16 |  |
| `swap_phase_freq` |  | True |  |  |

:::{admonition} Source
:class: dropdown

```{literalinclude} ../../../../src/pulserver/_zoo/sequences/se_spiral2d.py
:language: python
```
:::

