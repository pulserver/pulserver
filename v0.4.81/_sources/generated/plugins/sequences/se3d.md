# `se3d`

Scanner sequence plugin for 3D spin echo, implemented in pypulseqpp.

The console slice count specifies the number of partitions. One TR comprises
slab-selective excitation, a delay and crusher before the non-selective
refocusing pulse, the second crusher, the readout prephaser and phase and
partition encoding gradients, the readout, the spoiler with both encoding
rewinders, and the delay before the next TR.

Sequence function: `pypulseqpp.sequences.sequence.se3D_sequence.se3d`.
Paired reconstruction plugin: [`pics`](../recon/pics.md).

## Protocol

Console parameters exposed by this plugin and their default values.
Selecting *Minimum* for TE or TR requests the shortest duration achievable
by the sequence design.

| Entry | Argument | Default | Range or choices | Unit |
| --- | --- | --- | --- | --- |
| `imaging_mode` |  | 3d | fixed |  |
| `excitation` | `excitation` | slab | slab, spsp, nonselective |  |
| `TE` | `te` | Minimum | 2000 to 200000; menu Minimum | us |
| `TR` | `tr` | 100000 | 10000 to 10000000; menu Minimum | us |
| `bandwidth` | `readout_bandwidth_hz` | 250000 | 1000 to 1000000 | Hz |
| `fov` | `fov_x` | 220 | 50 to 500 | mm |
| `phase_fov` | `fov_y` | 220 | 50 to 500 | mm |
| `nx` | `n_x` | 128 | 32 to 512 |  |
| `ny` | `n_y` | 128 | 32 to 512 |  |
| `nslices` | `n_z` | 64 | 4 to 256 |  |
| `slice_thickness` | `slice_thickness` | 2 | 0.1 to 20 | mm |
| `Ry` | `ry` | 1 | 1 to 4 |  |
| `Rz` | `rz` | 1 | 1 to 4 |  |
| `user0`: Dummy scans, -1 until steady state | `n_dummy` | -1 | -1 to 4096 |  |
| `user1`: Partial echo | `partial_fourier_x` | 1 | 0.75 to 1 |  |
| `user2`: Partial Fourier y | `partial_fourier_y` | 1 | 0.75 to 1 |  |
| `user3`: Partial Fourier z | `partial_fourier_z` | 1 | 0.75 to 1 |  |
| `user4`: ACS lines y | `n_acs_y` | 24 | 0 to 128 |  |
| `user5`: ACS lines z | `n_acs_z` | 16 | 0 to 128 |  |
| `user6`: Readout oversampling | `readout_oversampling` | 2 | 1 to 4 |  |
| `user9`: CAIPI shift | `caipi_shift` | 0 | 0 to 3 |  |
| `user40`: Elliptical sampling: 0 off, 1 on | `elliptical_sampling` | 1 | 0 to 1 |  |
| `nex` |  | 1 | 1 to 16 |  |
| `swap_phase_freq` |  | True |  |  |

:::{admonition} Source
:class: dropdown

```{literalinclude} ../../../../src/pulserver/_zoo/sequences/se3d.py
:language: python
```
:::

