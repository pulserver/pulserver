# `gre_multiecho2d`

pypulseqpp's 2D multi-echo gradient echo bound to the scanner UI.

One shot, in play order: the slice-selective excitation; the read prephaser
with the phase encode and slice rephaser; the echoes, each a readout followed
by the read gradient to the next echo; the spoiler with the phase rewinder
after the last echo; the wait to the next shot. The shots of the slices in a
packet fill one TR.

Sequence function: `pypulseqpp.sequences.sequence.gre_multiecho2D_sequence.gre_multiecho2d`.
Reconstruction a console pairs it with: [`pics`](../recon/pics.md).

## Protocol

The console entries this plugin offers, at the sequence function's
defaults. *Minimum* on the TE or TR menu asks for the shortest the plugin
can play.

| Entry | Argument | Default | Range or choices | Unit |
| --- | --- | --- | --- | --- |
| `imaging_mode` |  | 2d | fixed |  |
| `flip` | `flip_angle_deg` | 12 | 1 to 90 | deg |
| `TE` | `te` | Minimum | 1000 to 80000; menu Minimum | us |
| `TR` | `tr` | 250000 | 5000 to 5000000; menu Minimum | us |
| `num_echoes` | `n_echoes` | 4 | 1 to 16 |  |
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
| `user7`: Echo spacing, 0 the shortest | `echo_spacing` | 0 | 0 to 100 | ms |
| `user41`: Flyback: 0 off, 1 on | `flyback` | 1 | 0 to 1 |  |
| `nex` |  | 1 | 1 to 16 |  |
| `swap_phase_freq` |  | True |  |  |

:::{admonition} Source
:class: dropdown

```{literalinclude} ../../../../src/pulserver/_zoo/sequences/gre_multiecho2d.py
:language: python
```
:::

