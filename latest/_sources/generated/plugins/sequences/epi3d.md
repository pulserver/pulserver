# `epi3d`

Scanner sequence plugin for 3D gradient-echo EPI, implemented in pypulseqpp.

The console slice count specifies the number of partitions. Each shot starts
with slab excitation, followed by navigator readouts without phase blips and
the phase and partition prephasers. The imaging echo train contains readout
lobes with phase and partition blips, followed by rewinders and the delay
before the next shot. One shot from each shell constitutes one volume TR.

Sequence function: `pypulseqpp.sequences.sequence.epi3D_sequence.NAVIGATOR_LINES`.
Paired reconstruction plugin: [`epi_3d`](../recon/epi_3d.md).

## Protocol

Console parameters exposed by this plugin and their default values.
Selecting *Minimum* for TE or TR requests the shortest duration achievable
by the sequence design.

| Entry | Argument | Default | Range or choices | Unit |
| --- | --- | --- | --- | --- |
| `imaging_mode` |  | 3d | fixed |  |
| `excitation` | `excitation` | spsp | slab, spsp, nonselective |  |
| `flip` | `flip_angle_deg` | 20 | 1 to 90 | deg |
| `TE` | `te` | Minimum | 1000 to 200000; menu Minimum | us |
| `TR` | `tr` | Minimum | 10000 to 60000000; menu Minimum | us |
| `bandwidth` | `readout_bandwidth_hz` | 500000 | 1000 to 2000000 | Hz |
| `fov` | `fov_x` | 220 | 50 to 500 | mm |
| `phase_fov` | `fov_y` | 220 | 50 to 500 | mm |
| `nx` | `n_x` | 128 | 32 to 512 |  |
| `ny` | `n_y` | 128 | 32 to 512 |  |
| `nslices` | `n_z` | 32 | 4 to 128 |  |
| `slice_thickness` | `slice_thickness` | 3 | 0.1 to 20 | mm |
| `num_frames` | `n_frames` | 1 | 1 to 1000 |  |
| `num_shots` | `n_shots` | 1 | 1 to 16 |  |
| `Ry` | `ry` | 1 | 1 to 4 |  |
| `Rz` | `rz` | 1 | 1 to 4 |  |
| `user13`: Slab oversampling, 0 to the slab profile's stopband | `slab_oversampling` | 0 | 0 to 4 |  |
| `user0`: Dummy scans, -1 until steady state | `n_dummy` | -1 | -1 to 4096 |  |
| `user2`: Partial Fourier y | `partial_fourier_y` | 1 | 0.75 to 1 |  |
| `user3`: Partial Fourier z | `partial_fourier_z` | 1 | 0.75 to 1 |  |
| `user4`: ACS lines y | `n_acs_y` | 32 | 0 to 128 |  |
| `user5`: ACS lines z | `n_acs_z` | 32 | 0 to 128 |  |
| `user6`: Readout oversampling | `readout_oversampling` | 2 | 1 to 4 |  |
| `user35`: TTL output per volume: 0 off, 1 on | `volume_output` | 0 | 0 to 1 |  |
| `user12`: Calibration: 0 fleet, 1 gre | `calibration` | 0 | 0 to 1 |  |
| `user36`: Navigator: 0 off, 1 on | `navigator` | 1 | 0 to 1 |  |
| `nex` |  | 1 | 1 to 16 |  |
| `swap_phase_freq` |  | True |  |  |

:::{admonition} Source
:class: dropdown

```{literalinclude} ../../../../src/pulserver/_zoo/sequences/epi3d.py
:language: python
```
:::

