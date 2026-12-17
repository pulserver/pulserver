# `epi2d`

Scanner sequence plugin for 2D gradient-echo EPI, implemented in pypulseqpp.

Each shot consists of a fat-saturation pulse and spoiler, slice-selective
excitation, readout, phase and slice prephasers, the EPI echo train with phase
blips, rewinders and the delay before the next shot. The shots of one slice
group occupy one TR.

Sequence function: `pypulseqpp.sequences.sequence.epi2D_sequence.NAVIGATOR_LINES`.
Paired reconstruction plugin: [`epi_2d`](../recon/epi_2d.md).

## Protocol

Console parameters exposed by this plugin and their default values.
Selecting *Minimum* for TE or TR requests the shortest duration achievable
by the sequence design.

| Entry | Argument | Default | Range or choices | Unit |
| --- | --- | --- | --- | --- |
| `imaging_mode` |  | 2d | fixed |  |
| `FatSat` | `fat_saturation` | True |  |  |
| `flip` | `flip_angle_deg` | 70 | 1 to 90 | deg |
| `TE` | `te` | Minimum | 1000 to 200000; menu Minimum | us |
| `TR` | `tr` | Minimum | 10000 to 10000000; menu Minimum | us |
| `bandwidth` | `readout_bandwidth_hz` | 500000 | 1000 to 2000000 | Hz |
| `fov` | `fov_x` | 220 | 50 to 500 | mm |
| `phase_fov` | `fov_y` | 220 | 50 to 500 | mm |
| `nx` | `n_x` | 128 | 32 to 512 |  |
| `ny` | `n_y` | 128 | 32 to 512 |  |
| `nslices` | `n_slices` | 1 | 1 to 64 |  |
| `slice_spacing` | `slice_spacing` | 0 | 0 to 100 | mm |
| `slice_thickness` | `slice_thickness` | 5 | 1 to 20 | mm |
| `num_frames` | `n_frames` | 1 | 1 to 1000 |  |
| `num_shots` | `n_shots` | 1 | 1 to 16 |  |
| `Ry` | `ry` | 1 | 1 to 4 |  |
| `multiband` | `multiband` | 1 | 1 to 8 |  |
| `user0`: Dummy scans, -1 until steady state | `n_dummy` | -1 | -1 to 4096 |  |
| `user2`: Partial Fourier y | `partial_fourier_y` | 1 | 0.75 to 1 |  |
| `user4`: ACS lines y | `n_acs_y` | 24 | 0 to 128 |  |
| `user6`: Readout oversampling | `readout_oversampling` | 2 | 1 to 4 |  |
| `user35`: TTL output per volume: 0 off, 1 on | `volume_output` | 0 | 0 to 1 |  |
| `user12`: Calibration: 0 fleet, 1 gre | `calibration` | 0 | 0 to 1 |  |
| `user36`: Navigator: 0 off, 1 on | `navigator` | 0 | 0 to 1 |  |
| `nex` |  | 1 | 1 to 16 |  |
| `swap_phase_freq` |  | True |  |  |

:::{admonition} Source
:class: dropdown

```{literalinclude} ../../../../src/pulserver/_zoo/sequences/epi2d.py
:language: python
```
:::

