# Built-in plugins

The ready-to-run acquisition and reconstruction plugins supplied by Pulserver.
For the interfaces used to develop plugins, see {doc}`writing` and the
{doc}`../examples/course`.

Plugin files in the directories specified by `--plugins` or
`--recon-plugins` take precedence over shipped plugins of the same name.
Additional plugins, including PROPELLER, ZTE, MRA, 3D phase-cycled bSSFP,
navigated MPRAGE and FSE, are available in
[pulserver-contrib](https://github.com/pulserver/pulserver-contrib).

(shipped-sequences)=
## Sequences

Each plugin binds a pypulseqpp sequence function to the scanner protocol.
The console uses the paired reconstruction plugin if none is specified for the scan.

| Plugin | Sequence | Paired reconstruction |
| --- | --- | --- |
| [`gre2d`](../generated/plugins/sequences/gre2d.md) | 2D gradient echo | [`pics`](../generated/plugins/recon/pics.md) |
| [`se2d`](../generated/plugins/sequences/se2d.md) | 2D spin echo | [`pics`](../generated/plugins/recon/pics.md) |
| [`gre_multiecho2d`](../generated/plugins/sequences/gre_multiecho2d.md) | 2D multi-echo gradient echo | [`pics`](../generated/plugins/recon/pics.md) |
| [`se3d`](../generated/plugins/sequences/se3d.md) | 3D spin echo | [`pics`](../generated/plugins/recon/pics.md) |
| [`gre3d`](../generated/plugins/sequences/gre3d.md) | 3D gradient echo | [`pics_wave`](../generated/plugins/recon/pics_wave.md) |
| [`gre_multiecho3d`](../generated/plugins/sequences/gre_multiecho3d.md) | 3D multi-echo gradient echo | [`qsm`](../generated/plugins/recon/qsm.md) |
| [`bssfp2d`](../generated/plugins/sequences/bssfp2d.md) | 2D balanced SSFP, free-running, retrospective and prospective cine | [`cine`](../generated/plugins/recon/cine.md) |
| [`fse3d`](../generated/plugins/sequences/fse3d.md) | 3D fast spin echo, Busse refocusing train | [`pics_train_wave`](../generated/plugins/recon/pics_train_wave.md) |
| [`mprage3d`](../generated/plugins/sequences/mprage3d.md) | 3D MPRAGE | [`pics_train_wave`](../generated/plugins/recon/pics_train_wave.md) |
| [`gre_radial2d`](../generated/plugins/sequences/gre_radial2d.md) | 2D radial gradient echo | [`pics_noncart`](../generated/plugins/recon/pics_noncart.md) |
| [`gre_spiral2d`](../generated/plugins/sequences/gre_spiral2d.md) | 2D spiral gradient echo | [`pics_noncart`](../generated/plugins/recon/pics_noncart.md) |
| [`se_radial2d`](../generated/plugins/sequences/se_radial2d.md) | 2D radial spin echo | [`pics_noncart`](../generated/plugins/recon/pics_noncart.md) |
| [`se_spiral2d`](../generated/plugins/sequences/se_spiral2d.md) | 2D spiral spin echo | [`pics_noncart`](../generated/plugins/recon/pics_noncart.md) |
| [`gre_stack_of_stars3d`](../generated/plugins/sequences/gre_stack_of_stars3d.md) | Stack-of-stars gradient echo | [`pics_noncart`](../generated/plugins/recon/pics_noncart.md) |
| [`gre_stack_of_spirals3d`](../generated/plugins/sequences/gre_stack_of_spirals3d.md) | Stack-of-spirals gradient echo | [`pics_noncart`](../generated/plugins/recon/pics_noncart.md) |
| [`mprage_stack_of_stars3d`](../generated/plugins/sequences/mprage_stack_of_stars3d.md) | MPRAGE on a stack of stars | [`pics_noncart_train`](../generated/plugins/recon/pics_noncart_train.md) |
| [`mprage_stack_of_spirals3d`](../generated/plugins/sequences/mprage_stack_of_spirals3d.md) | MPRAGE on a stack of spirals | [`pics_noncart_train`](../generated/plugins/recon/pics_noncart_train.md) |
| [`epi2d`](../generated/plugins/sequences/epi2d.md) | 2D and multiband gradient-echo EPI | [`epi_2d`](../generated/plugins/recon/epi_2d.md) |
| [`epi3d`](../generated/plugins/sequences/epi3d.md) | 3D gradient-echo EPI | [`epi_3d`](../generated/plugins/recon/epi_3d.md) |

### Protocol conventions

- For 3D sequences, the number-of-slices parameter specifies the number of
  partitions.
- `Ry` is the undersampling factor along the phase-encoding direction of
  Cartesian sequences, or for the spokes of radial sequences and the
  interleaves of spiral sequences. For 3D Cartesian sequences, `Rz` is the
  undersampling factor along the partition-encoding direction.
- The MPRAGE sequences specify inversion time through `prep_time`.

### Shared user entries

Built-in plugins expose each applicable control at the same user entry
across sequences. The wire format represents each entry with a
`user<n>_name` label and a `user<n>_value`. Plugin-specific user entries
start at `user12`; `user35` is reserved for the time-series TTL output.

| User entry | Control |
| --- | --- |
| `user0` | Number of dummy scans; the default, −1, requests automatic calculation for steady state (bSSFP, MPRAGE, ZTE and FSE determine their own counts) |
| `user1` | Partial echo, the fraction of the echo acquired |
| `user2`, `user3` | Partial Fourier along the phase- and partition-encoding directions |
| `user4`, `user5` | Calibration (ACS) lines along the phase- and partition-encoding directions |
| `user6` | Readout oversampling |
| `user7` | Echo spacing (ms); 0 requests the minimum. In MPRAGE, this is the interval between consecutive lines (inner TR) of the gradient-echo train |
| `user8` | Refocusing flip angle, in degrees |
| `user9` | CAIPIRINHA shift, in partitions per acquired line |
| `user10`, `user11` | Wave-encoding amplitude, in mT/m, and cycles per readout, shown while the `wave` option is on |
| `user35` | TTL output per volume (`epi2d`, `epi3d`): 0 (default) disables output; 1 generates a digital pulse on `ext1` at the first excitation of every time-series volume, including dummy volumes. Pulse duration is 1 ms or the excitation duration, whichever is shorter. No pulses occur during the reference or calibration acquisitions |

### Console controls

The following controls correspond to standard console parameters for
excitation, fat saturation, multiband acceleration and explicit saturation
bands:

| Plugin | Entry | Choice |
| --- | --- | --- |
| 3D Cartesian, stack and MPRAGE plugins | `excitation` | `slab`, `spsp` (water only) or `nonselective`; `slab` by default, `spsp` for `epi3d` |
| `epi2d` | `FatSat` | Fat saturation before every shot; on by default |
| `epi2d` | `multiband` | Simultaneous multislice factor; 1 selects single-slice excitation |
| `gre2d`, `se2d` | `exsat_mask` | Bit mask of prescribed explicit saturation bands; bit `n - 1` enables band `n`. Default: no bands |

For `gre2d` and `se2d`, explicit saturation bands are prescribed
graphically on the console. Every enabled band is applied before each
excitation. The plugins support up to six bands and reject masks that
exceed this limit. The `exsat<n>_normal_x`, `_y` and `_z` parameters
specify the normal along the physical axes. The `exsat<n>_loc` and
`exsat<n>_thickness` parameters specify the signed distance from the
isocentre along that normal and the band thickness, respectively, in mm.
The positions and orientations of the bands are unaffected by the
field-of-view offset and rotation.

### Options

Configuration choices that determine the plugin variant are declared as
user entries with `reload=True` ({ref}`plugin-options`). Each stores the
index of the selected option. Shared options in shipped plugins use
`user36` through `user44`, with consistent indices across plugins.
Plugin-specific options use entries starting at `user12`. On GE scanners,
`user45` has no corresponding console entry.

| Plugin | Option | User entry | Choices |
| --- | --- | --- | --- |
| `fse3d` | `ordering` | `user39` | `"radial"`, angular wedges sampled centre-out at the echo corresponding to TE, or `"busse_radial"`, radius then polar angle with the k-space centre at the first acquired echo, as in a CUBE-like acquisition |
| `fse3d` | Busse controls | `user14`–`user17` | Minimum angle, centre angle, startup count, acquired centre echo (`-1`: midpoint) |
| `fse3d` | Crusher cycles | `user19` | Read-axis crusher area in cycles across one readout voxel, default 0.5 |
| `gre3d`, `gre_multiecho3d`, `mprage3d`, `fse3d` | `wave` | `user37` | Wave-CAIPI; the calibration region is acquired first without wave encoding. The wave-compatible reconstruction paired with each sequence (see the sequence table) reconstructs the wave-encoded volume |
| `gre3d`, `se3d`, `gre_multiecho3d` | `elliptical` | `user40` | Sample only phase encodes within the ky–kz ellipse; enabled by default |
| `gre_multiecho2d`, `gre_multiecho3d` | `flyback` | `user41` | Monopolar echoes by default; disabling the option reverses the readout direction of even echoes |
| `gre_multiecho3d` | `qsm_anatomy` | `user13` | `"phantom"` (0, the default), `"brain"` (1) or `"body"` (2): specifies the anatomy-dependent maps generated by the `qsm` reconstruction via the `QsmAnatomy` reconstruction parameter |
| `gre_multiecho3d` | `sampling` | `user12` | `"lattice"`, the CAIPIRINHA lattice, the default; or `"poisson"`: a variable-density Poisson-disc sampling pattern with undersampling factor `ry * rz` for compressed-sensing reconstruction with `pics` |
| `epi2d`, `epi3d` | `calibration` | `user12` | `"fleet"` (0, default): acquire the central `n_acs_y` lines using `n_shots * ry` interleaved EPI shots with the imaging readout gradient, phase-encoding blip, echo spacing and echo time. Acquire the shots of each slice (`epi3d`: partition) in rapid succession at a flip angle of 10°, once for each phase-encoding polarity. This yields calibration with the same EPI distortion as the data in each polarity (Polimeni et al., Magn Reson Med 2016). `"gre"` (1): gradient-echo calibration with one echo per line, without EPI distortion |
| `bssfp2d` | `retrospective` | `user44` | ECG gating: off selects prospective gating with one trigger per slice or one per heartbeat when a trigger window is prescribed, acquiring each cardiac phase once per segment. On selects retrospective gating, acquiring each segment over `RETROSPECTIVE_WINDOW` heartbeats and binning readouts into cardiac phases during reconstruction |
| `bssfp2d` | `ordering` | `user39` | Ungated: `"sequential"`, sequential k-space order per frame; `"golden"`, every line once per frame in golden-ratio order for real-time or binned reconstruction; `"interleaved"`, reduced phase resolution with every `Ry`-th line acquired per real-time frame |
| `gre_spiral2d`, `se_spiral2d`, `gre_stack_of_spirals3d`, `mprage_stack_of_spirals3d` | `variable_density` | `user42` | Variable-density spirals |

### Balanced SSFP cine

`bssfp2d` uses the console's number-of-frames parameter to specify the
number of acquired frames for a free-running sequence, the number of
acquired cardiac phases per heartbeat for prospective gating, or the number
of cardiac phases for retrospective binning. An ungated acquisition
maintains the steady state between successive frames of the same slice.
The initial dummy excitations of each slice form a catalyst that ramps the
flip angle linearly up to the prescribed value. For ungated acquisitions,
the default dummy count targets a relative deviation from steady state
of 5 %; gating may impose other dummy counts.

Each ungated slice comprises two files of the Pulseq sequence chain:
one for the catalyst and dummy excitations, and one for the acquired frames.
Gradient waveforms return to zero at repetition boundaries. This permits
execution of one repetition per segment, reusing the virtual segment for
every acquired line in every frame. A sequencer that requires a gap between
segments needs a sufficiently long quiet interval at the end of each
repetition. IR conversion rejects the design under sequencer timing that
requires such an interval if the repetition provides none
({doc}`../explanations/scanner-representation`).

The trigger type, the `retrospective` option and the trigger window determine
the gating and acquisition timing:


| Trigger | Option | Acquisition | Reconstruction (`cine`) |
|---|---|---|---|
| None | `ordering` `"sequential"` | Every frame in k-space order | One image per frame |
| None | `ordering` `"golden"` | Every line of the grid once per frame, in golden-ratio order; consecutive subsets of readouts form undersampled frames | Real-time frames from one eighth of the lines, or, with `binning`, cardiac phases derived from the recorded ECG or pulse |
| None | `ordering` `"interleaved"` | Select the central fraction of k-space specified by `user12` (default: `REALTIME_PHASE_RESOLUTION`). Acquire every `Ry`-th line per frame, with offset equal to the frame index modulo `Ry`. All selected lines are acquired over `Ry` frames | Joint reconstruction of real-time frames using coil sensitivity maps from the time-averaged k-space and temporal total variation regularization |
| ECG | `retrospective` on | Acquire each segment over `RETROSPECTIVE_WINDOW` heartbeats at the prescribed heart rate, sampling each line across an interval 20 % longer than the nominal heartbeat | Assign readouts to heartbeats using recorded triggers, then interpolate each line to the cardiac phases |
| ECG, respiratory | `retrospective` off, window 0 | Trigger the first excitation of each slice; acquire the remainder without a further trigger, at the prescribed heart rate | One image per cardiac phase |
| ECG, respiratory | `retrospective` off, window > 0 | Trigger each heartbeat or breath separately, beginning with the catalyst and dummy excitations and reserving the trigger window for the next trigger | One image per cardiac phase |

With respiratory triggering, each breath acquires one segment for every
cardiac phase. The sequence uses a nominal breathing rate of 15 breaths
per minute and reserves at least 1.5 s for the next trigger. Each gated
slice is a continuous excitation train. Repetitions without readouts fill the trigger
delay and the interval from the last acquired cardiac phase to the end of
the nominal heartbeat. Trigger waits occur within the train, allowing the
scanner to prepare the entire slice before the trigger arrives.

Retrospective and golden-order binned cine reconstruction require the
physiological record (`opuser1`). The reconstruction assigns each readout
to a heartbeat using the recorded triggers. It rejects beats whose
interval differs from the median by more than the fraction
`ARRHYTHMIA_REJECTION`. Data from rejected beats are used only to fill
cardiac phases of lines that could not be reconstructed from regular
beats. For prospective cine with a physiological record, the reconstruction
maps irregular beats to the median beat duration and discards readouts
acquired after the next trigger. The sequence does not reacquire rejected
beats.

## Reconstructions

| Plugin | Reconstructs |
| --- | --- |
| [`pics`](../generated/plugins/recon/pics.md) | Cartesian SENSE with a wavelet prior (`bart pics -R W`) over nlinv maps; homodyne phase for partial Fourier |
| `pics_train` | `pics` for readouts numbered in an echo train or an inversion shot |
| `pics_wave` | `pics` and wave-CAIPI volumes |
| `pics_train_wave` | `pics_train` and wave-CAIPI volumes |
| [`pics_noncart`](../generated/plugins/recon/pics_noncart.md) | Radial, spiral and stack trajectories, `bart pics -t -R W` |
| `pics_noncart_train` | `pics_noncart` for readouts numbered in a train of excitations |
| [`cine`](../generated/plugins/recon/cine.md) | 2D cine: prospective, retrospective, golden-angle and interleaved real-time frames, ADMM with temporal total variation |
| [`epi_2d`](../generated/plugins/recon/epi_2d.md) | 2D and multiband EPI: GRAPPA or split-slice GRAPPA, MUSE for segmented units, optional PyHySCO unwarping |
| [`epi_3d`](../generated/plugins/recon/epi_3d.md) | 3D slab EPI: GRAPPA, shot-wise rigid motion for segmented slabs, optional PyHySCO unwarping |
| [`qsm`](../generated/plugins/recon/qsm.md) | Multi-echo 3D gradient echo: root sum of squares, T2*, QSM and SWI maps |

```{toctree}
:hidden:

../generated/plugins/sequences/bssfp2d
../generated/plugins/sequences/epi2d
../generated/plugins/sequences/epi3d
../generated/plugins/sequences/fse3d
../generated/plugins/sequences/gre2d
../generated/plugins/sequences/gre3d
../generated/plugins/sequences/gre_multiecho2d
../generated/plugins/sequences/gre_multiecho3d
../generated/plugins/sequences/gre_radial2d
../generated/plugins/sequences/gre_spiral2d
../generated/plugins/sequences/gre_stack_of_spirals3d
../generated/plugins/sequences/gre_stack_of_stars3d
../generated/plugins/sequences/mprage3d
../generated/plugins/sequences/mprage_stack_of_spirals3d
../generated/plugins/sequences/mprage_stack_of_stars3d
../generated/plugins/sequences/se2d
../generated/plugins/sequences/se3d
../generated/plugins/sequences/se_radial2d
../generated/plugins/sequences/se_spiral2d
../generated/plugins/recon/cine
../generated/plugins/recon/epi_2d
../generated/plugins/recon/epi_3d
../generated/plugins/recon/pics
../generated/plugins/recon/pics_noncart
../generated/plugins/recon/pics_noncart_train
../generated/plugins/recon/pics_train
../generated/plugins/recon/pics_train_wave
../generated/plugins/recon/pics_wave
../generated/plugins/recon/qsm
```

## Reconstruction corrections

A reconstruction client selects a plugin by name, such as `pics_noncart`,
without a file extension.

The shipped reconstruction plugins apply three image correction steps, in
the order listed below, where applicable to the image and the available
calibration data. The corresponding reconstruction parameter overrides the
plugin argument: 0, `off`, `false` or `no` disables the step; any nonzero
number, `on`, `true` or `yes` enables it. If the parameter is absent or
unrecognised, the plugin argument determines whether the step is enabled
(default: enabled).

| Correction | Recon parameter | Argument |
| --- | --- | --- |
| Fermi filter | `KSpaceFilter` | `kspace_filter` |
| Gradient nonlinearity | `GradientUnwarp` | `gradient_unwarp` |
| Receive-field (N4) intensity correction | `IntensityCorrection` | `intensity_correction` |

`IntensityCorrectionLevels` specifies the number of receive-field fitting
levels. For vial phantoms where preservation of relative intensities is
important, use two fitting levels or disable the correction with
`IntensityCorrection=0`:

```python
from pulserver.design import set_recon_parameters

set_recon_parameters(seq, IntensityCorrectionLevels=2)
```

A site-specific plugin can disable a correction through its constructor argument:

```python
from pulserver.recon.handlers.pics import PicsRecon

PLUGIN = PicsRecon(intensity_correction=False)
```

Methods: {doc}`../technical-reference/shipped-recons`.
