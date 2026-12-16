# `mprage3d`

pypulseqpp's 3D MPRAGE bound to the scanner UI, its partitions counted by the number of slices.

One inversion shot, in play order: the inversion pulse; its spoiler; the
wait to the first excitation; a train of excitations, each followed by the read
prephaser with the phase and partition encodes, the readout and the spoiler with
both rewinders; the recovery to the next inversion.

Sequence function: `pypulseqpp.sequences.sequence.mprage3D_sequence.mprage3d`.
Reconstruction a console pairs it with: [`pics_train_wave`](../recon/pics_train_wave.md).

## Protocol

The console entries this plugin offers, at the sequence function's
defaults. *Minimum* on the TE or TR menu asks for the shortest the plugin
can play.

| Entry | Argument | Default | Range or choices | Unit |
| --- | --- | --- | --- | --- |
| `imaging_mode` |  | 3d | fixed |  |
| `excitation` | `excitation` | slab | slab, spsp, nonselective |  |
| `flip` | `flip_angle_deg` | 9 | 1 to 90 | deg |
| `TE` | `te` | Minimum | 1000 to 80000; menu Minimum | us |
| `TR` | `tr` | 5000000 | 100000 to 20000000; menu Minimum | us |
| `prep_time` | `ti` | 900000 | 50000 to 5000000 | us |
| `bandwidth` | `readout_bandwidth_hz` | 250000 | 1000 to 1000000 | Hz |
| `fov` | `fov_x` | 256 | 50 to 500 | mm |
| `phase_fov` | `fov_y` | 256 | 50 to 500 | mm |
| `nx` | `n_x` | 256 | 32 to 512 |  |
| `ny` | `n_y` | 256 | 32 to 512 |  |
| `nslices` | `n_z` | 176 | 4 to 256 |  |
| `slice_thickness` | `slice_thickness` | 1 | 0.1 to 20 | mm |
| `Ry` | `ry` | 1 | 1 to 4 |  |
| `Rz` | `rz` | 1 | 1 to 4 |  |
| `user0`: Dummy scans | `n_dummy` | 1 | 0 to 4096 |  |
| `user1`: Partial echo | `partial_fourier_x` | 1 | 0.75 to 1 |  |
| `user2`: Partial Fourier y | `partial_fourier_y` | 1 | 0.75 to 1 |  |
| `user3`: Partial Fourier z | `partial_fourier_z` | 1 | 0.75 to 1 |  |
| `user4`: ACS lines y | `n_acs_y` | 24 | 0 to 128 |  |
| `user5`: ACS lines z | `n_acs_z` | 16 | 0 to 128 |  |
| `user6`: Readout oversampling | `readout_oversampling` | 2 | 1 to 4 |  |
| `user7`: Line spacing (inner TR), 0 the shortest | `esp` | 0 | 0 to 100 | ms |
| `user9`: CAIPI shift | `caipi_shift` | 0 | 0 to 3 |  |
| `user37`: Wave-CAIPI: 0 off, 1 on | `wave` | 0 | 0 to 1 |  |
| `nex` |  | 1 | 1 to 16 |  |
| `swap_phase_freq` |  | True |  |  |

:::{admonition} Source
:class: dropdown

```{literalinclude} ../../../../src/pulserver/_zoo/sequences/mprage3d.py
:language: python
```
:::

