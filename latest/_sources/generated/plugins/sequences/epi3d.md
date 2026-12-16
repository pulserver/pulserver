# `epi3d`

pypulseqpp's 3D gradient-echo EPI bound to the scanner UI, its partitions counted by the number of slices.

One shot, in play order: the slab excitation; the navigator lines, read
lobes without blips; the phase and partition prephasers; the echo train, each
line a read lobe with its blips; the rewinders; the wait to the next shot. One
shot of every shell makes one volume TR.

Sequence function: `pypulseqpp.sequences.sequence.epi3D_sequence.NAVIGATOR_LINES`.
Reconstruction a console pairs it with: [`epi_3d`](../recon/epi_3d.md).

## Protocol

The console entries this plugin offers, at the sequence function's
defaults. *Minimum* on the TE or TR menu asks for the shortest the plugin
can play.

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

