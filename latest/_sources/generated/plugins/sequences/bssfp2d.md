# `bssfp2d`

pypulseqpp's 2D balanced SSFP bound to the scanner UI: free-running, retrospective and prospective cine.

One TR, in play order: the slice-selective excitation; the readout with its
prephasers on all three axes; the rewinders that balance every axis. Each
slice plays its own train, and the frames of a cine follow one another.

Sequence function: `pypulseqpp.sequences.sequence.bssfp2D_sequence.bssfp2d`.
Reconstruction a console pairs it with: [`cine`](../recon/cine.md).

## Protocol

The console entries this plugin offers, at the sequence function's
defaults. *Minimum* on the TE or TR menu asks for the shortest the plugin
can play.

| Entry | Argument | Default | Range or choices | Unit |
| --- | --- | --- | --- | --- |
| `imaging_mode` |  | 2d | fixed |  |
| `flip` | `flip_angle_deg` | 45 | 1 to 90 | deg |
| `TR` | `tr` | Minimum | 2000 to 20000; menu Minimum | us |
| `bandwidth` | `readout_bandwidth_hz` | 250000 | 1000 to 1000000 | Hz |
| `fov` | `fov_x` | 300 | 50 to 500 | mm |
| `phase_fov` | `fov_y` | 300 | 50 to 500 | mm |
| `nx` | `n_x` | 192 | 32 to 512 |  |
| `ny` | `n_y` | 192 | 32 to 512 |  |
| `nslices` | `n_slices` | 1 | 1 to 64 |  |
| `slice_spacing` | `slice_spacing` | 0 | 0 to 100 | mm |
| `slice_thickness` | `slice_thickness` | 8 | 1 to 20 | mm |
| `Ry` | `ry` | 1 | 1 to 4 |  |
| `trigger_type` | `trigger_type` | none | none, physio1, physio2 |  |
| `num_frames` | `n_phases` | 25 | 1 to 100 |  |
| `trigger_delay` | `trigger_delay` | 0 | 0 to 2000 | ms |
| `trigger_window` | `trigger_window` | 0 | 0 to 1000 | ms |
| `heart_rate` | `heart_rate_bpm` | 60 | 30 to 200 | bpm |
| `user12`: Phase resolution of interleaved real-time, % | `phase_resolution` | 45 | 25 to 100 | % |
| `user0`: Dummy scans, -1 until steady state | `n_dummy` | -1 | -1 to 4096 |  |
| `user2`: Partial Fourier y | `partial_fourier_y` | 1 | 0.75 to 1 |  |
| `user4`: ACS lines y | `n_acs_y` | 24 | 0 to 128 |  |
| `user6`: Readout oversampling | `readout_oversampling` | 1 | 1 to 4 |  |
| `user39`: View order: 0 sequential, 1 golden, 2 interleaved | `ordering` | 0 | 0 to 2 |  |
| `user44`: Retrospective gating: 0 off, 1 on | `retrospective` | 0 | 0 to 1 |  |
| `nex` |  | 1 | 1 to 16 |  |
| `swap_phase_freq` |  | True |  |  |

:::{admonition} Source
:class: dropdown

```{literalinclude} ../../../../src/pulserver/_zoo/sequences/bssfp2d.py
:language: python
```
:::

