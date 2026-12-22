# `fse3d`

Scanner sequence plugin for 3D fast spin echo, implemented in pypulseqpp.

The console slice count specifies the number of partitions. Each echo train
starts with slab-selective excitation and the readout prephaser. Each echo
comprises the refocusing pulse at its prescribed flip angle, phase and
partition encoding gradients, the readout and encoding rewinders.

Sequence function: `pypulseqpp.sequences.sequence.fse3D_sequence.fse3d`.
Paired reconstruction plugin: [`pics_train_wave`](../recon/pics_train_wave.md).

## Protocol

Console parameters exposed by this plugin and their default values.
Selecting *Minimum* for TE or TR requests the shortest duration achievable
by the sequence design.

| Entry | Argument | Default | Range or choices | Unit |
| --- | --- | --- | --- | --- |
| `imaging_mode` |  | 3d | fixed |  |
| `excitation` | `excitation` | slab | slab, spsp, nonselective |  |
| `TE` | `busse_effective_te` | Minimum | 2000 to 500000; menu Minimum | us |
| `TR` | `tr` | 1800000 | 10000 to 10000000; menu Minimum | us |
| `etl` | `etl` | 45 | 1 to 256 |  |
| `bandwidth` | `readout_bandwidth_hz` | 250000 | 1000 to 1000000 | Hz |
| `fov` | `fov_x` | 160 | 50 to 500 | mm |
| `phase_fov` | `fov_y` | 160 | 50 to 500 | mm |
| `nx` | `n_x` | 320 | 32 to 512 |  |
| `ny` | `n_y` | 240 | 32 to 512 |  |
| `nslices` | `n_z` | 240 | 4 to 256 |  |
| `slice_thickness` | `slice_thickness` | 0.666667 | 0.1 to 20 | mm |
| `Ry` | `ry` | 1 | 1 to 4 |  |
| `Rz` | `rz` | 1 | 1 to 4 |  |
| `user0`: Dummy scans, -1 until steady state | `n_dummy` | -1 | -1 to 4096 |  |
| `user1`: Partial echo | `partial_fourier_x` | 1 | 0.75 to 1 |  |
| `user2`: Partial Fourier y | `partial_fourier_y` | 1 | 0.75 to 1 |  |
| `user3`: Partial Fourier z | `partial_fourier_z` | 1 | 0.75 to 1 |  |
| `user4`: ACS lines y | `n_acs_y` | 24 | 0 to 128 |  |
| `user5`: ACS lines z | `n_acs_z` | 16 | 0 to 128 |  |
| `user6`: Readout oversampling | `readout_oversampling` | 2 | 1 to 4 |  |
| `user7`: Echo spacing, 0 the shortest | `esp` | 0 | 0 to 100 | ms |
| `user9`: CAIPI shift | `caipi_shift` | 0 | 0 to 3 |  |
| `nex` |  | 1 | 1 to 16 |  |
| `user39`: View order: 0 radial, 1 busse radial | `ordering` | 0 | 0 to 1 |  |
| `user37`: Wave-CAIPI: 0 off, 1 on | `wave` | 0 | 0 to 1 |  |
| `flip` | `busse_maximum_angle_deg` | 120 | 60 to 179 | deg |
| `user14`: Busse minimum flip | `busse_minimum_angle_deg` | 25 | 1 to 90 | deg |
| `user15`: Busse centre flip | `busse_centre_angle_deg` | 70 | 2 to 178 | deg |
| `user16`: Busse startup echoes | `busse_startup_echoes` | 6 | 0 to 32 |  |
| `user17`: Busse centre acquired echo, -1 midpoint | `busse_centre_echo` | -1 | -1 to 255 |  |
| `user19`: Read-axis crusher cycles | `crusher_cycles` | 0.5 | 0 to 8 |  |
| `swap_phase_freq` |  | True |  |  |

:::{admonition} Source
:class: dropdown

```{literalinclude} ../../../../src/pulserver/_zoo/sequences/fse3d.py
:language: python
```
:::

