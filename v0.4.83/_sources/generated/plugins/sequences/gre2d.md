# `gre2d`

Scanner sequence plugin for 2D gradient echo, implemented in pypulseqpp.

Each shot begins with prescribed saturation bands, followed by slice-selective
excitation and slice rephasing. The readout prephaser and phase-encoding
gradient precede the readout; the spoiler and phase rewinder precede the delay
before the next shot. Shots for all slices in a packet occupy one TR.

Sequence function: `pypulseqpp.sequences.sequence.gre2D_sequence.gre2d`.
Paired reconstruction plugin: [`pics`](../recon/pics.md).

## Protocol

Console parameters exposed by this plugin and their default values.
Selecting *Minimum* for TE or TR requests the shortest duration achievable
by the sequence design.

| Entry | Argument | Default | Range or choices | Unit |
| --- | --- | --- | --- | --- |
| `imaging_mode` |  | 2d | fixed |  |
| `flip` | `flip_angle_deg` | 12 | 1 to 90 | deg |
| `TE` | `te` | 8000 | 1000 to 80000; menu Minimum, 5000, 8000 | us |
| `TR` | `tr` | 250000 | 1000 to 5000000; menu Minimum | us |
| `bandwidth` | `readout_bandwidth_hz` | 250000 | 1000 to 1000000 | Hz |
| `fov` | `fov_x` | 220 | 50 to 500 | mm |
| `phase_fov` | `fov_y` | 220 | 50 to 500 | mm |
| `nx` | `n_x` | 128 | 32 to 512 |  |
| `ny` | `n_y` | 128 | 32 to 512 |  |
| `nslices` | `n_slices` | 1 | 1 to 64 |  |
| `slice_spacing` | `slice_spacing` | 0 | 0 to 100 | mm |
| `slice_thickness` | `slice_thickness` | 5 | 1 to 20 | mm |
| `Ry` | `ry` | 1 | 1 to 4 |  |
| `user0`: Dummy scans, -1 until steady state | `n_dummy` | -1 | -1 to 4096 |  |
| `user1`: Partial echo | `partial_fourier_x` | 1 | 0.75 to 1 |  |
| `user2`: Partial Fourier y | `partial_fourier_y` | 1 | 0.75 to 1 |  |
| `user4`: ACS lines y | `n_acs_y` | 24 | 0 to 128 |  |
| `user6`: Readout oversampling | `readout_oversampling` | 2 | 1 to 4 |  |
| `nex` |  | 1 | 1 to 16 |  |
| `exsat_mask` | `exsat_mask` | 0 | 0 to 63 |  |
| `exsat<n>_normal_x` | `exsat<n>_normal_x` | 1 | -1 to 1 |  |
| `exsat<n>_normal_y` | `exsat<n>_normal_y` | 0 | -1 to 1 |  |
| `exsat<n>_normal_z` | `exsat<n>_normal_z` | 0 | -1 to 1 |  |
| `exsat<n>_loc` | `exsat<n>_loc` | 150 | -500 to 500 | mm |
| `exsat<n>_thickness` | `exsat<n>_thickness` | 40 | 5 to 200 | mm |
| `swap_phase_freq` |  | True |  |  |

`exsat<n>_` entries are repeated for each of the 6 saturation bands. The table shows the default values for band 1.

:::{admonition} Source
:class: dropdown

```{literalinclude} ../../../../src/pulserver/_zoo/sequences/gre2d.py
:language: python
```
:::

