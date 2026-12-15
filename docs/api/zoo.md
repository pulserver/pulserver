# Shipped plugins

The scanner-sequence and reconstruction plugins pulserver ships.

Shipped plugins are searched last, so a file of the same name in a
`--plugins` or `--recon-plugins` directory replaces one. PROPELLER, ZTE, MRA,
3D phase-cycled bSSFP, navigated MPRAGE and FSE and others are in
[pulserver-contrib](https://github.com/pulserver/pulserver-contrib).

(shipped-sequences)=
## Sequences

Each plugin binds a pypulseqpp sequence to the scanner protocol. A console
uses the paired reconstruction when the scan names none.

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

- A 3D sequence takes its number of partitions from the number of slices.
- `Ry` undersamples the phase encode of the Cartesian sequences, the spokes of
  the radial ones and the interleaves of the spiral ones; `Rz` undersamples
  the partition encode of the 3D Cartesian ones.
- The MPRAGE sequences take their inversion time as `prep_time`.

### Shared user entries

Each shipped plugin offers every one of these controls that its sequence
function takes, at the same user entry in every plugin, each as a
`user<n>_name` label and a `user<n>_value`; a plugin's own user entries start at
`user12`, and `user35` lies above all of them:

| User entry | Control |
| --- | --- |
| `user0` | Dummy scans; −1, the default, plays until the steady state, where the sequence chooses it (bSSFP, MPRAGE, ZTE and FSE count their own) |
| `user1` | Partial echo, the fraction of the echo acquired |
| `user2`, `user3` | Partial Fourier along the phase and the partition encodes |
| `user4`, `user5` | Calibration (ACS) lines along the phase and the partition encodes |
| `user6` | Readout oversampling |
| `user7` | Echo spacing, in ms; 0 the shortest. In the MPRAGE plugins, the line spacing (inner TR) of the gradient-echo train |
| `user8` | Refocusing flip angle, in degrees |
| `user9` | CAIPIRINHA shift, in partitions per acquired line |
| `user10`, `user11` | Wave-encoding amplitude, in mT/m, and cycles per readout, shown while the `wave` option is on |
| `user35` | TTL output per volume: 0, the default, off; 1 plays a digital output on trigger channel `ext1`, 1 ms or the excitation if shorter, at the first excitation of every volume of the time series, dummy volumes included, and none in the reference volume or the calibration (`epi2d`, `epi3d`) |

### Console controls

The excitation, the fat saturation, the multiband factor and the explicit
saturation bands are the console's own controls:

| Plugin | Entry | Choice |
| --- | --- | --- |
| 3D Cartesian, stack and MPRAGE plugins | `excitation` | `slab`, `spsp` (water only) or `nonselective`; `slab` by default, `spsp` for `epi3d` |
| `epi2d` | `FatSat` | Fat saturation before every shot; on by default |
| `epi2d` | `multiband` | Simultaneous multislice factor; 1 plays one slice per excitation |
| `gre2d`, `se2d` | `exsat_mask` | The explicit saturation bands placed, bit `n - 1` for band `n`; none by default |

The saturation bands of `gre2d` and `se2d` are placed graphically, as a
console places an explicit band, and each is played before every excitation
while it is placed. A plugin offers six bands and refuses a mask placing more.
`exsat<n>_normal_x`, `_y` and `_z`, `exsat<n>_loc` and `exsat<n>_thickness`
give each band's normal along the physical axes, the distance of its centre
from the isocentre along that normal, and its thickness, in mm. The
field-of-view offset and rotation leave a band where it was placed.

### Options

Choices that set what a sequence is, rather than a value tuned from scan to
scan, are options: user entries declared with `reload=True`
({ref}`plugin-options`), each holding the index of its choice. The shipped plugins declare their
shared options at `user36` to `user44`, each at the same user entry in every
plugin. An option one plugin alone has takes one of its own entries, from
`user12`; `user45` reaches no console entry on a GE scanner.

| Plugin | Option | User entry | Choices |
| --- | --- | --- | --- |
| `fse3d` | `ordering` | `user39` | `"radial"`, angular wedges read centre-out at the TE echo; `"busse_radial"`, radius then polar angle with the k-space centre at the first acquired echo, as a CUBE-like scan reads it; or `"shuffling"`, Poisson-disc views in random order for a time-resolved reconstruction, its train at the prescribed controls |
| `mprage3d` | `ordering` | `user39` | `"radial"`, each partition's lines centre-out, or `"shuffling"`: Poisson-disc lines in random order, for a time-resolved reconstruction |
| `fse3d` | Busse controls | `user14`–`user17` | Minimum angle, centre angle, startup count, acquired centre echo (`-1`: midpoint) |
| `fse3d` | Crusher cycles | `user19` | Read-axis crusher area in cycles across one readout voxel, default 0.5 |
| `gre3d`, `gre_multiecho3d`, `mprage3d`, `fse3d` | `wave` | `user37` | Wave-CAIPI; the calibration region is acquired first without the wave, and `pics` reconstructs the wave-encoded volume |
| `gre3d`, `se3d`, `gre_multiecho3d` | `elliptical` | `user40` | Only the phase encodes inside the ky-kz ellipse; on by default |
| `gre_multiecho2d`, `gre_multiecho3d` | `flyback` | `user41` | Monopolar echoes, on by default; off reads even echoes reversed |
| `gre_multiecho3d` | `qsm_anatomy` | `user13` | `"phantom"` (0, the default), `"brain"` (1) or `"body"` (2): the maps the `qsm` reconstruction makes, stated to it as the `QsmAnatomy` recon parameter |
| `gre_multiecho3d` | `sampling` | `user12` | `"lattice"`, the CAIPIRINHA lattice, the default; or `"poisson"`: a variable-density Poisson-disc draw at the undersampling `ry * rz`, for the compressed-sensing `pics` solve |
| `epi2d`, `epi3d` | `calibration` | `user12` | `"fleet"` (0, the default): the central `n_acs_y` lines read by `n_shots * ry` interleaved EPI shots with the imaging train's read lobe, blip, echo spacing and echo time, a slice's (`epi3d`: a partition's) shots in rapid succession at 10 degrees, once in each phase-encode polarity, so each polarity of the EPI is unfolded by coil sensitivities distorted as its image is (Polimeni et al., Magn Reson Med 2016); `"gre"` (1): a gradient echo per line, undistorted |
| `bssfp2d` | `retrospective` | `user44` | ECG gating: off, prospective, each slice triggered once, or every heartbeat with a trigger window, and acquired once per cardiac phase; on, retrospective, each segment cycled over `RETROSPECTIVE_WINDOW` heartbeats and binned into cardiac phases by the reconstruction |
| `bssfp2d` | `ordering` | `user39` | Ungated: `"sequential"`, every frame in k-space order, `"golden"`, every line once a frame in golden-ratio order, for real-time or binned frames, or `"interleaved"`, the scanner's real-time cine at reduced phase resolution, every `Ry`-th line a frame |
| `gre_spiral2d`, `se_spiral2d`, `gre_stack_of_spirals3d`, `mprage_stack_of_spirals3d` | `variable_density` | `user42` | Variable-density spirals |

### Balanced SSFP cine

`bssfp2d` takes its frames from the console's number of frames. Ungated, each
slice's k-space is acquired that many times back to back, a free-running series
that keeps its steady state from one frame to the next; under prospective gating
they are the cardiac phases of each heartbeat, and under retrospective gating
the cardiac phases the reconstruction bins. Each slice opens with a catalyst,
its first dummies ramping the flip angle linearly up to the one prescribed. The
default dummies bring the steady state within 5 %.

Ungated, each slice is two files of the chain, its catalyst and dummies and then
its frames. Every repetition rests at its ends, so the scanner plays one
repetition per segment, the same segment for every line of every frame. A
sequencer that takes a gap between segments needs room for it at the end of each
repetition, which this design does not leave, so a conversion under its timing
refuses it ({doc}`../explanations/scanner-representation`).

The trigger type, the `retrospective` option and the trigger window select one
of three timings:


| Trigger | Option | Acquisition | Reconstruction (`cine`) |
|---|---|---|---|
| None | `ordering` `"sequential"` | Every frame in k-space order | One image per frame |
| None | `ordering` `"golden"` | Every line of the grid once a frame, in golden-ratio order, so any run of readouts is an undersampled frame | Real-time frames of an eighth of the lines; or, with `binning`, cardiac phases from the recorded ECG or pulse |
| None | `ordering` `"interleaved"` | The central phase resolution (`user12`, `REALTIME_PHASE_RESOLUTION` by default) of the lines, every `Ry`-th a frame from the frame number modulo `Ry`, so `Ry` frames sample every line once | Real-time frames, solved together with the coil maps of the time-averaged k-space and a temporal total variation |
| ECG | `retrospective` on | Each segment cycled over `RETROSPECTIVE_WINDOW` heartbeats at the heart rate entered, so a line spans a whole beat a fifth longer than the nominal one | Each readout placed in its beat by the recorded triggers, each line interpolated to every cardiac phase |
| ECG, respiratory | `retrospective` off, window 0 | Each slice's first excitation waits for one trigger; the slice then runs free at the heart rate entered | One image per cardiac phase |
| ECG, respiratory | `retrospective` off, window > 0 | Every heartbeat (breath) waits for its own trigger, opens with the catalyst and dummies again, and leaves the trigger window free for the next trigger | One image per cardiac phase |

Under a respiratory trigger each breath acquires one segment of every cardiac
phase, timed to 15 breaths a minute with at least 1.5 s left for the next
trigger. A gated slice is one train with no rest between its triggers, and
repetitions that do not acquire fill the trigger delay and each nominal
heartbeat after its cardiac phases. The train waits for its trigger itself, so
the scanner sets the whole slice up before the trigger arrives.

Retrospective and golden binned cines need the physiological record
(`opuser1`). The reconstruction places each readout in its beat by the recorded
triggers and rejects beats whose interval differs from the median by more than
`ARRHYTHMIA_REJECTION` of it, filling from them only the cardiac phases of a
line no regular beat reaches. Where the record is there, a prospective cine
stretches such a beat to the median beat and drops its readouts played after the
next trigger. No timing re-acquires a rejected beat.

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

A client names one, such
as `pics_noncart`, with no file.

Each corrects every image in three steps, in this order. A recon parameter of
0, `off`, `false` or `no` turns a step off; any other number, `on`, `true` or
`yes` turns it on; otherwise the plugin argument decides (default on).

| Correction | Recon parameter | Argument |
| --- | --- | --- |
| Fermi filter | `KSpaceFilter` | `kspace_filter` |
| Gradient nonlinearity | `GradientUnwarp` | `gradient_unwarp` |
| Receive-field (N4) intensity correction | `IntensityCorrection` | `intensity_correction` |

`IntensityCorrectionLevels` sets the receive-field fitting levels. For vial
phantoms whose intensity ratios matter, use 2, or `IntensityCorrection` 0:

```python
from pulserver.design import set_recon_parameters

set_recon_parameters(seq, IntensityCorrectionLevels=2)
```

A site turns a step off with the plugin argument:

```python
from pulserver.recon.handlers.pics import PicsRecon

PLUGIN = PicsRecon(intensity_correction=False)
```

Methods: {doc}`../developer-guide/internals/shipped-recons`.
