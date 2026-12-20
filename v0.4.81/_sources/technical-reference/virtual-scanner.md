# Virtual scanner implementation

This page specifies the virtual interpreter, Fourier acquisition engine
and its signal model, coil models, export to external Bloch simulators,
and real-time scan simulation.
The underlying concepts are introduced in {doc}`../explanations/virtual-scanner`.

(vs-played-waveforms)=
## Played waveforms

The function {func}`~pulserver.ir.playout` executes the IR cache using
the same two stages as the scanner playout: waveform preparation for the
events of each segment position, then a scan loop setting the registers
of each block of each segment instance ({doc}`ir-cache`). With
`waveforms` enabled, it returns the waveforms of each block, with time
relative to the block start.

For ordinary gradient events, playout uses the waveforms prepared for
the representative instance with the highest energy
(`pulseg_get_grad_amplitude` and `pulseg_get_grad_time_us`), scaled
by the amplitudes specified during the scan loop. For segment positions
with blocks that combine gradients through a rotation or have distinct
gradient shapes (e.g. spiral interleaves), the scan loop selects the
appropriate precomputed wave, returned by `pulseg_materialize_wave`,
and its amplitude. RF magnitude and phase shapes are obtained
from the prepared RF event (`pulseg_get_rf_magnitude` and
`pulseg_get_rf_phase`), with phase in cycles according to the Pulseq
convention and magnitude scaled by the block's RF amplitude.

A wave is interpolated linearly between its points according to the IR
definition; the model does not reproduce hardware-specific playback of
raster samples. {func}`~pulserver.ir.played_blocks` traverses the
same cache using a cursor and resolves every block instance independently.
Tests verify that both methods produce identical waveforms bit for bit.

## Played trajectory

The virtual scanner integrates the gradients returned by
{func}`~pulserver.ir.playout`
({ref}`Played waveforms <vs-played-waveforms>`) to determine the
k-space location $\mathbf{k}$ of every ADC sample in 1/m along the
physical axes. The prescribed logical-to-physical rotation $R$ is
supplied to the virtual interpreter, as for a scanner playout, rather
than stored in the IR cache ({doc}`../explanations/scanner-representation`).
It is composed after each block's rotation, except in segment instances
labelled `NOROT`, whose gradients are executed without the prescription
rotation. This produces the physical frame used by
{func}`~pulserver.ir.check_limits`. For an identity prescription,
the physical and logical frames coincide.

An excitation resets $\mathbf{k}$ to zero and a refocusing pulse negates
it, at the RF centre stored in the cache along with RF use.
Each file in a chain starts at zero. Tests compare this trajectory with
the source sequence under `pypulseqpp.TransformFOV` as used for the
checks; for an identity prescription, they also compare it with the
trajectory supplied during MRD enrichment.

## Signal model

The Fourier engine (`FourierPlayer`) simulates measurements of
phantom tissue using the RF pulses, gradients and ADC events of the
executed IR cache. Its signal model separates the time-dependent tissue
magnetization computed by extended phase graph simulation from the
spatial Fourier encoding determined by the trajectory.

### Tissue

The phantom lies in the physical frame, where a rotation and a position place
it ({class}`~pulserver.virtual.Phantom`).
{meth}`~pulserver.virtual.Phantom.tissue` samples it as cubes of uniform
magnetization (`Tissue`), $\Delta$ wide along the
axes the phantom spans: a square in the plane of a phantom of ellipses, a
cube of BrainWeb's head. Each cube $j$ holds a proton density $\rho_j$,
relaxation times $T_{1,j}$, $T_{2,j}$ and $T'_{2,j}$, and a frequency $f_j$
from the scanner's centre frequency: its chemical shift $\sigma$, in ppm from
water, resolved at the magnet's field $B_0$ with pypulseqpp's default
$\gamma$, in Hz/T, plus the precession in the field $\Delta B_j$, in T, the
subject adds and an off-resonance $\Delta f$ common to every cube,

$$
f_j = 10^{-6}\sigma_j\gamma B_0 + \gamma\,\Delta B_j + \Delta f .
$$

Cubes of the same $T_1$, $T_2$ and $T'_2$ form a class of tissue.

The frequency is assumed constant over each tissue element. When the
phantom is sampled no more finely than the acquired voxel grid, a
spatially varying field is discretized as voxel-wise steps. EPI
distortion that stretches the image along the phase-encoding axis can
separate these steps and produce a comb-like artifact. The engine
warns when the tissue sampling may produce this effect.
For submillimetre BrainWeb sampling at integer subdivisions of 1 mm,
each source voxel is divided into smaller elements and the field is
linearly interpolated at their centres.

### RF pulses

Each RF pulse turns the magnetization as a rotation at its centre. On
resonance, its flip angle $\alpha$ and the phase of the axis it turns about
are those of pypulseqpp's relaxation-free Bloch simulation
(`pypulseqpp.sim_bloch`) of the waveform the cache plays, the phase taken at
the pulse's centre: its phase offset plus its frequency offset times the time
since the pulse began. Its profile $P(\delta)$ is the angle the same
simulation tips magnetization at rest through at a detuning $\delta$ from the
pulse's frequency, over the angle on resonance. A pulse played under a
gradient $\mathbf{g}$, in Hz/m, held during it turns cube $j$ through

$$
\alpha_j = \alpha\,|b^+(\mathbf{r}_j)|\,P(\mathbf{g}\cdot\mathbf{r}_j + f_j - f_\mathrm{rf}),
$$

with $b^+$ relative to the pulse's nominal amplitude, about its axis turned as
a pulse phase of $-\arg b^+$ turns it ({ref}`transmit-phase-convention`). A
pulse played under a gradient that changes along one direction $\hat{\mathbf{n}}$, as a spectral-spatial pulse's
alternating lobes do, has a profile in both the field and the position along
it, $P(f_j - f_\mathrm{rf}, \hat{\mathbf{n}}\cdot\mathbf{r}_j)$, simulated
from its samples under that gradient; a pulse played under no gradient, or
under one that turns during it, selects by frequency alone. A pulse of phase zero turns
$+z$ towards $+y$: after a 90° excitation of phase $\phi_e$ the magnetization
is transverse at the phase $\pi/2 - \phi_e$. Cubes that every pulse turns
through about the same angle form a group.

### Configuration states

The gradient moment $\Delta\mathbf{m}$ in an interval between events,
in 1/m, produces a phase dispersion of
$\Delta\mathbf{m}\cdot\mathbf{v}$ cycles across a voxel of size
$\mathbf{v}$ along the tissue axes. The voxel resolution along each
logical axis is determined by the maximum extent of k-space,
the selected slab thickness for an unencoded dimension, or the tissue
extent where neither constraint applies. An interval whose phase
dispersion across a voxel reaches half a cycle produces a
configuration-state shift of one order, so its intravoxel magnetization
is represented through dephased pathways rather than spatially sampled
isochromats, as in the extended phase graph formalism
(Weigel, J Magn Reson Imaging 41:266, 2015,
doi:[10.1002/jmri.24619](https://doi.org/10.1002/jmri.24619)).
A phase-encoding moment cancelled over the intervals between two RF
pulses does not shift the configuration states. A moment varying between
repetitions that is not cancelled over those intervals (e.g. a rotated
radial prephaser) contributes to the shift. A readout samples the pathway
that passes through the k-space centre during the acquisition, either
free induction or an echo from an earlier interval (e.g. an SSFP-echo
readout). Its echo time is the time of the sample closest to the centre
along that pathway.

A *station* comprises the excitations associated with a common
gradient, frequency and profile selection, together with the subsequent
readouts. For each station, blochsim's EPG implementation simulates the
corresponding RF pulses and the configuration-state shifts at the
readouts for each tissue class and for discrete off-resonance and
transmit-field magnitudes. Interpolation gives the signal of each
tissue element. Off-resonance enters the configuration-state evolution
only if an interval between two RF pulses does not produce a state
shift, as for a balanced or refocused sequence. Otherwise it contributes
to sample phase alone.

### Temporal and readout bases

For a station, a set of temporal basis functions $u_p$ spans the
signals of the tissue classes and groups at the echoes of its readouts.
Within a readout, relative to the echo at $\tau = 0$, transverse
relaxation is represented by $e^{-\tau/T_2}$, dephasing by
$e^{-|t_u|/T'_2}$, where $t_u$ is the unrefocused evolution time, and
off-resonance evolution by $e^{-2\pi i f_j\tau}$ (or
$e^{-2\pi i f_j t_u}$ when not included in the states). A readout-time
basis $v_q$ spans these factors. Each tissue element defines a
coefficient for every pair $(u_p, v_q)$; compression of these
coefficients yields a smaller set of combined terms indexed by $t$.
The corresponding images $m_t(\mathbf{r})$ contain the coefficients
of each tissue element weighted by its proton density. The signal at
sample $n$ in receive coil $c$, with sensitivity $s_c(\mathbf{r})$, is

$$
S_c(n) = e^{i\psi_n} \sum_t w_t(n) \int s_c(\mathbf{r})\, m_t(\mathbf{r})\,
e^{-2\pi i\,\mathbf{k}(n)\cdot\mathbf{r}}\, d\mathbf{r},
$$

where $w_t(n)$ is the product-basis coefficient at the sample and
$\psi_n$ is the phase arising from RF pulse evolution that is
demodulated by the receiver phase. The image grid spans the encoded
logical axes over the tissue elements excited by the station. Its
resolution is determined by the maximum extent of the trajectory.
The rectangular support of each uniform element contributes its
Fourier transform as a sample factor. For each coil, the images weighted
by the coil sensitivity are transformed to the sampled k-space
trajectory with bartorch's NUFFT. Tissue sampling determines spatial
discretization accuracy, whereas encoding resolution is set by the
trajectory.

### Demodulation and the field-of-view offset

The playout demodulates $S_c$ by $\exp(i\theta(t))$, where the receiver phase
$\theta$ is the ADC phase offset at the ADC's start, advancing at its
frequency offset. The cache carries no ADC phase modulation: the
reconstruction proxy applies the rest of the field-of-view phase to the
received samples ({doc}`../explanations/raw-data`).

These are the conventions under which the field-of-view translation applied
when the IR is built ({doc}`../explanations/scanner-representation`) recentres an object. Where every block
is turned by $R$, $\mathbf{k}$ is $R\mathbf{k}_L$, with $\mathbf{k}_L$ its
value along the logical axes. An object displaced to the prescribed centre
$R\mathbf{d}$, for the offset $\mathbf{d}$ along the logical axes, gains the
phase $-2\pi\,(R\mathbf{d})\cdot(R\mathbf{k}_L) = -2\pi\,\mathbf{d}\cdot\mathbf{k}_L$,
which the demodulation removes where the readout gradient holds one value
across the sampling window; under one that varies, the demodulation removes
the line through the window centre and the proxy the rest. An object turned by $R$ presents at
$R\mathbf{k}_L$ its own transform at $\mathbf{k}_L$. An object posed at the
prescribed centre, its axes turned by $R$, is therefore acquired as the same
object at the isocentre under the identity, a reflection in $R$ included.

### Diffusion, motion and the gradient response

The diffusion attenuation at each readout for a tissue class with
diffusion coefficient $D$ is $e^{-bD}$, where
$b = (2\pi)^2\int |\mathbf{k}(t)|^2\,dt$ is integrated from the last
excitation. Here the moment is measured relative to the readout's
origins, accounting for the sign reversal at a refocusing pulse. The
model assumes isotropic diffusion. The diffusion term is omitted when
all classes have zero diffusion coefficient, or the maximum b-value
times the maximum diffusion coefficient of the phantom is less than
$0.01$.

A subject in rigid motion, {class}`~pulserver.virtual.RigidMotion`, is held in
the pose it has at each readout's echo for the whole readout. It is at rest
until its `start`, from which it plays its model at the time since; a `start`
of `"imaging"` is resolved when the player is built, to the last excitation at
or before the first readout of the chain's last file that reads out
(`_imaging_start`). The pose turns
the readout's k-space and shifts its phase, as a phantom placed in that pose
would be acquired; the transmit field and the relaxation move with the object.
The receive coils stay fixed in the physical frame. A subject whose point
$\mathbf{p}$ lies at $R\mathbf{p} + \mathbf{s}$ is received by coil $c$ as

$$
S_c(n) = e^{i\psi_n}\, e^{-2\pi i\,\mathbf{k}(n)\cdot\mathbf{s}} \sum_t w_t(n)
\int s_c(R\mathbf{p} + \mathbf{s})\, m_t(\mathbf{p})\,
e^{-2\pi i\,(R^T\mathbf{k}(n))\cdot\mathbf{p}}\, d\mathbf{p},
$$

so the images, which lie in the subject's frame, are weighted by the
sensitivities at the places the pose moves their points to. Each set of
sensitivities costs a transform of the images of its own, so each readout's
pose is held to whole steps of `_COIL_TURN` along its rotation vector and
`_COIL_SHIFT` along its shift, and the readouts held to one pose share one set.
Along an axis the images do not span, through a slice, the sensitivities are
taken in the plane the grid's centre is moved into, where the excited spins
lie; a phantom placed in the pose at rest is received the same way.

A gradient impulse response, {class}`~pulserver.virtual.Girf`, filters the
moment the gradients play on each physical axis, so the trajectory, the
origins and the dephasing all follow the filtered gradients.

### Model limitations

RF pulses are modeled as ideal instantaneous rotations at the pulse
centre with no relaxation during the pulse. Phase variation across a
slab due to a selective pulse beyond that represented by the ideal
rotation is omitted. For pTx pulses the channel waveforms are summed
as for unit, in-phase sensitivity. Readouts before the first excitation
of their subsequence return zero signal.

## Coils and the subject's field

A phantom is received by coils of its own. Its tissue can be sampled in one of
the scanner's {obj}`~pulserver.virtual.COILS` instead, fixed in the physical frame, each a transmit coil and a receive coil,
named `transmit/receive`: the body coil both ways, taken to be one channel of
unit sensitivity each way; the body coil transmitting to a 48-channel receive
head array, `body/head48`; and an 8-channel head coil for parallel transmission
with a 32-channel receive head array, `head8/head32`. The 8-channel coil is
BART's `HEAD_2D_8CH` model, constant along $z$. The receive arrays are
arrays of 48 and 32 circular loops of
7 cm diameter, their centres spread evenly over an ellipsoidal helmet about the
head, and each sensitivity is $B_x + jB_y$ of its loop by the Biot-Savart law.
The loops sit as close to the head as a product array's do, so their
sensitivities fall off from the scalp inwards and unfold parallel-imaging
aliasing with the g-factors of such an array. Each model is sampled over a cube
25.6 cm wide about the isocentre and interpolated linearly between the samples.
The receive sensitivities $s_c$ have a root sum of squares of 1 at the
isocentre. The transmit sensitivities $s^+_c$ are the complex conjugates of the
8-channel coil's receive sensitivities, the quasi-static limit of reciprocity;
the models show none of the dielectric effects of a wavelength comparable to
the head.

A pulse plays on every transmit channel, weighted by the coil's default shim,
the weights of magnitude $1/\sqrt{N}$ for $N$ channels that bring the channels
into phase at the isocentre, where the pulse then has its nominal amplitude:
each cube sees the transmit field
$b^+(\mathbf{r}) = \sum_c \overline{w_c}\,s^+_c(\mathbf{r})$, for the weights
$w_c$, which drive the channels. The
squares of the weights sum to 1, so the channels together carry the power of
one channel at the pulse's amplitude, and an RF shim is written in the same
normalisation: a circularly polarised shim of $N$ channels has weights of
magnitude $1/\sqrt{N}$.

When electromagnetic field maps are supplied, the virtual scanner uses transmit and receive fields and subject-induced off-resonance based on the BrainWeb head model instead
({ref}`vs-coils-from-field-maps`).

## Fourier engine

`FourierPlayer` builds the acquisition model once from the complete
playout and can then generate any requested range of readouts.
The engine is implemented in `src/pulserver/virtual/_fourier.py`,
the timeline in `src/pulserver/virtual/_timeline.py`, and the numerical
gradient integration and echo search in the native sources under
`src/cpp/fourier/`.

### Timeline

The timeline stores the cumulative gradient moment from the start of
the scan, expressed along the logical axes and without resetting at
excitations. Block rotations are included. For a block labelled
`NOROT`, the executed gradients are along the physical axes and
are transformed back into logical coordinates by the inverse of $R$.
An excitation establishes the origin relative to which $k$ is measured,
and refocusing negates the moment relative to that origin. Both
operations occur at the RF centre stored in the cache. Each file of
the chain begins without a preceding excitation.

Each RF pulse is reduced to a flip angle and the phase of its axis, from
`pypulseqpp.sim_bloch` of its samples on a uniform raster with the channels of
a pTx pulse summed, and to a profile: the angle it tips magnetization at rest
through, over the angle on resonance, at detunings $1/(16T)$ apart within
$\pm 64/T$ of its frequency, for a pulse of duration $T$, or out to the
farthest band a pass at $1/T$ apart finds it exciting, up to $\pm 1024/T$ or
the raster's Nyquist frequency, as the outer bands of a multiband pulse lie
beyond $64/T$; cut where it falls below $1/128$. Pulses of the same samples at the same amplitude share one
profile. A pulse plays under the gradient read at five points of its duration
when the gradient changes by less than $10^{-6}$ of its largest axis. A
gradient that changes but keeps one direction across the pulse's raster, as
the alternating lobes of a spectral-spatial pulse do, gives the pulse a profile
across both the field and the position along that direction: a Bloch
simulation of its samples under that gradient, over the box of fields and
positions the tissue's cubes span, at 8 points per resolution ($1/T$ in
frequency, the inverse of the span of its excitation k-space in position), at
most 256 along either, read bilinearly. A pulse under a gradient that turns
selects by frequency alone.

The echo of each readout is the sample at which the sampled pathway
is nearest to the k-space centre. The search first evaluates 64
samples distributed across the acquisition window and then refines the
search near the closest candidate. The candidate pathways are free
induction and echoes from the previous one or two intervals. If the
associated excitation interval produces less than `SHIFT_CYCLES`
of phase dispersion (half a cycle) across a voxel, the readout samples
the free induction pathway.

### Groups, stations and shifts

The voxel along each logical axis is the smallest of $1/(2k_\mathrm{max})$,
the full width at half maximum of each excitation's profile over its gradient
along that axis (on resonance across the position, for a profile in both),
and the extent of the tissue. A pulse's selector is its
gradient, its frequency and its profile, and the direction and samples of a
profile in both field and position; where the pulses play under more than
16 distinct gradients, as a ZTE scan's do, every selector selects by frequency
alone, about the pulse's frequency less the part $\mathbf{g}\cdot\mathbf{r}_0$
that follows its gradient to an off-centre prescription, $\mathbf{r}_0$ fitted
by least squares over those pulses. Under each selector, a cube's flip angle relative to the one on
resonance is rounded to a level: halving from $2^{-7}$ to $2^{-4}$, then in
steps of 0.05 from 0.1 to 2. Cubes of the same levels under every selector form
a group, and the groups that together hold less than $10^{-3}$ of the excited
density join the kept group nearest in level that the same selectors turn.
Cubes no excitation turns are dropped.

An interval between two events shifts the states by one order where the
median of its dephasing across the voxel, over the intervals at the same pair
of segment positions, reaches `SHIFT_CYCLES`. The part of an
interval's moment that changes from one repetition to the next counts where
the intervals between two consecutive pulses do not sum it to less than that.

### Event streams

A station's event stream contains the pulses selecting its tissue
groups and readout events at the echo times of the subsequent
acquisitions. blochsim represents each pulse as an ideal rotation at
the flip angle corresponding to the selector and group. `EpgEngine`
simulates the stream for each combination of tissue class, off-resonance
bin and transmit magnitude bin (an atom). The signal of a tissue
element is obtained by bilinear interpolation between the four
atoms bracketing its frequency and transmit amplitude. The transmit
magnitude bins are spaced by 0.05 of the nominal amplitude.
Off-resonance bins are used only if an interval between RF pulses
does not shift the configuration states. Their spacing is the lesser
of the frequency offset producing a phase change of 0.3 rad over
the longest excitation-to-echo interval and one thirty-second of
the inverse of the shortest such interval, constrained to 0.5–16 Hz.

The stream is played in the frame of the prescription's centre $\mathbf{r}_0$.
Off centre, the scanner advances each pulse's phase by
$2\pi\,\mathbf{m}\cdot\mathbf{r}_0$, $\mathbf{m}$ the moment of the gradients
from the start of the scan, in step with the magnetization at $\mathbf{r}_0$,
and each receiver with it. A stream whose shifts take a moment as balanced
holds that moment balanced at one place; each pulse's phase less its own
$2\pi\,\mathbf{m}\cdot\mathbf{r}_0$, and each readout's less that of the
pulse before it, puts the place at $\mathbf{r}_0$ and keeps what the readout
encodes of it. Played in the frame of the isocentre instead, these phases
appear as a cycle of the pulses' phases, and an unspoiled ZTE 25 mm off centre
keeps about a thousandth of its signal.

For a pulse schedule that is periodic every $q$ events in phase increments, timing and shifts, simulate successive periods until the deviation from the periodic state is sufficiently small. Relaxation contracts this deviation by at least
$\exp(-t/T_{1,\mathrm{max}})$, falls below $10^{-3}$ of the equilibrium
magnetization, and its readouts in later periods record what the same readout
of the last period played records. Up to 64 periods are tried, from those at
which the middle pulse of the stream recurs.

### Bases and images

The signals of a station's groups and atoms at its readouts' echoes are
spanned by the fewest leading singular vectors that leave a relative residual
of `TOLERANCE`, at most
`MAX_TERMS` of them; where the groups and
atoms are too many to simulate at once, the basis is fitted to a random sample
of them and the rest are projected onto it. The decay, $T'_2$ dephasing and
precession across the readouts are tabulated per pair of $T_2$ and $T'_2$ at
frequencies at most 0.5 Hz apart and spanned, by a randomized range finder, to
the same residual; a cube's coefficients interpolate linearly in frequency.

The pairs of temporal and readout terms are compressed to the fewest
combinations that span the weights of up to $2^{16}$ cubes of the station to
the same residual, and each combination is an image. The image grid spans the
logical axes the trajectory encodes across the cubes, at least two, with
frequencies reaching 1.25 times past the widest $k$ and at least 16 points
along each axis. Where the cubes lie on a lattice finer than that, the grid is
the lattice itself: each image holds the cubes' weights at their centres, and
each sample is weighed by the cube's spectrum, a product of sincs along its
edges, with its $k$ folded into the period the lattice's spectrum repeats over.
Elsewhere, the cubes are spread onto the grid by the adjoint of bartorch's
NUFFT and multiplied by the cube's spectrum at the grid's frequencies. The
receive sensitivities are evaluated at points at most 4 mm apart over the grid
and interpolated linearly onto it. Each image times each coil's sensitivity is
transformed to the samples by bartorch's NUFFT, its centre's phase and the
receiver phase relative to the echo's applied to each sample.

Readouts are acquired in batches that run ahead of the range asked for,
growing from $2^{18}$ samples to $2^{21}$, since a batch costs one transform of
the images whatever its samples.

## External simulators

A Bloch simulator that reads Pulseq files can integrate the Bloch
equation throughout each RF pulse rather than applying the
instantaneous-rotation approximation of the Fourier engine. To
test the IR representation (rather than only the original sequence
design), `export` writes the executed blocks from the cache.
Each block has a corresponding block in a Pulseq 1.5.1 file with its
actual duration:

- The RF pulse as the cache holds it: its samples at their times, its
  frequency and phase offsets with their ppm terms resolved at the field the
  cache was converted at, its centre and its use. The channels of a pTx pulse
  are summed, as at unit, in-phase sensitivity. A simulator reads the pulse as
  it reads the design's, and applies the offsets as it applies a design's. In
  Pulseq, a frequency offset and the same phase ramp written into the samples
  play one pulse; the file keeps the offset apart, its phase referred to the
  pulse's centre, which the file therefore records.
- The gradients along the physical axes: those the cache plays, the block's
  rotation in them, turned by $R$ except in blocks labelled `NOROT`, as the
  virtual interpreter turns them. A time-shaped gradient through the corners of all three axes
  carries each, and a step from or to zero at a gradient's first or last
  corner is a ramp 10 ns wide, since a time shape holds one value per time.
  The file therefore needs no rotation extension.
- The ADC window without its offsets. The receiver phase $\theta$ of every
  sample is returned instead, and the simulated samples are demodulated by it
  as the playout demodulates. The offsets act on the samples alone, so no
  simulator has to apply them.

The file holds the standard sections alone. The text format writes a
gradient's amplitude to six significant figures, and a turned gradient's
amplitude is written as the rotation leaves it, so the k-space of a file
exported under an oblique prescription agrees with the played trajectory to a
relative $10^{-5}$ of its extent.

## Console messages

Each request is a JSON object carrying `call` and an `id` that every reply to
it repeats:

| `call` | Fields | Replies |
| --- | --- | --- |
| `plugins` | | `plugins`: the scanner-sequence plugin names |
| `recons` | | `recons`: the reconstruction plugin names, the shipped ones and those of `--recon-plugins` |
| `coils` | | `coils`: each coil's `name` and its `transmit` and `receive` channels |
| `version` | | `image`: the digest of the image the console runs in, named by `PULSERVER_IMAGE` as `<repository>@<digest>`; `latest`: the digest the registry publishes for that repository's `latest` tag; each `null` where it is not known |
| `list`, `validate`, `generate`, `import` | `plugin`, `block` | `status` and `reply`, as `pulserver design` answers; `design` for a generated or imported design |
| `exam` | `subject`, `coil` | `localizer`: the axial, coronal and sagittal images of the subject's phantom, as base64 DICOM files |
| `scan` | `design`, `rotation` (nine elements), `centre_mm`, `sound`, `recon` | At a speed, `preparing` about twice a second until the clock starts, the wall-clock time left in s or `null` before there is an estimate; `clock` and `duration` after each span played, a span lasting at least a second; when asked, each span's `sound` before its clock, once the clock reaches the span's `start`, as base64 of 16-bit little-endian stereo samples at `rate` Hz; `dicom` and `name` for each image the reconstruction returns, `text`, then `done` with the status |
| `cancel` | | Stops the scan in progress |

The `recon` field of a `scan` request specifies the reconstruction
plugin independently of the sequence plugin used for design generation.
When it is omitted, generated designs from shipped sequences use their
paired reconstruction ({ref}`shipped-sequences`). Other designs, such as
imported chains, require an explicit reconstruction plugin; otherwise
an `error` response identifies the missing selection. If the console
uses an external reconstruction proxy, its listing contains only shipped
reconstruction plugins, but it accepts any plugin installed on that
proxy.

{meth}`Console.answer <pulserver.virtual.Console.answer>` processes
one request in the calling process and returns equivalent responses
without the `id`. This interface supports transports other than a
WebSocket, for example communication with a Web Worker running
pulserver next to a browser page.

## Test coverage

- The trajectory the cache plays is the one each file designs, for the
  fixtures and for every sequence pypulseqpp ships, at small sizes, and under
  an oblique and a reflected prescription the one `pypulseqpp.TransformFOV`
  turns the design into for the checks. A block labelled `NOROT` plays turned
  by its own rotation alone.
- The cache carries the RF centre a design records where it is away from the
  magnitude peak, and plays every RF pulse of a fat-saturated EPI and of a
  spin echo as the design draws it.
- Off resonance, every sample of the fixtures and of every shipped sequence
  accrues the phase its file's excitation, refocusing and ADC timing give it,
  so the cache plays each echo as the design times it.
- Fat precesses at its chemical shift at the magnet's field. A fat saturation
  leaves water and fat what pypulseqpp's relaxation-free Bloch simulation of
  the designed pulse leaves them, and one converted at another field misses
  the fat.
- The enrichment states the trajectory of the identity, along the logical
  axes, for every readout.
- An object posed where an axial, an oblique or a reflected prescription
  places the field of view is acquired by every shipped sequence as it is at
  the isocentre, EPI and spiral readouts, whose curvature the proxy's phase
  completes, and readouts turned by a rotation extension included; an object
  away from the offset, or turned otherwise than prescribed, is not.
- A subject held in a pose is acquired as a phantom placed in it at rest.
  Through receive coils fixed in the physical frame, a translated subject, one
  turned in the slices' plane and one tilted through them are received as the
  same subject placed there at rest, and not as one whose coils moved with it;
  a subject held still is received as one without motion.
- A series streamed through the proxy under an axial, an oblique and a
  reflected prescription is reconstructed into the image of the phantom at the
  isocentre, and the image carries the prescribed centre and the columns of
  $R$ as its read, phase and slice directions; a series short of a readout is
  refused.
- The Fourier engine's timeline samples the trajectory the cache plays, for
  the fixtures under an axial, an oblique and a reflected prescription. Each
  readout's echo is its sample nearest the centre of k-space, and each readout
  reads the pathway that passes the centre during it.
- A spoiled train shifts the states after each readout and nowhere else, and a
  flat phantom is not dephased along the axis it does not span. Each slice of
  an interleaved multislice scan is a station of its own, and a pulse played
  without a gradient selects by frequency: a fat saturation turns the fat and
  not the water.
- Of a phantom filling its slices, of an unspoiled and of a balanced steady
  state, the Fourier engine acquires the signals of a Bloch simulation of
  isochromats held as reference fixtures, to a few per cent of their norm.
- Periodic sequences are simulated until convergence; subsequent repetitions
  reuse the converged response; a cube lattice finer than the image grid is read through the cubes'
  spectrum; and a group of flip angles holding too little of the density joins
  the nearest one the same pulses turn.
- Played in spans, a gradient echo and an EPI play each block once: the
  spans' readouts are those of the whole scan, and their sound, joined across
  spans and stretches, is `Sequence.sound` of the design as the checks turn it,
  under an axial, an oblique and a reflected prescription. A scan simulated in
  one stretch is released in spans of the length asked for. A span played at a
  speed is released once the clock has passed it, and a series streamed
  readout by readout is reconstructed as the same series sent whole. A scan
  simulated twice as slowly as it plays starts its clock late enough that no
  span holds it; a stretch simulated after its time holds the clock, and the
  spans after it keep its pace.
- `pulserver scan` records the series the virtual scanner acquires of an
  imported file, sample for sample, and streams a generated design to a
  reconstruction proxy, whose image carries the prescribed centre and
  directions.
- The exported file of every fixture and every shipped sequence, read and
  integrated by pypulseqpp, has the trajectory the cache plays, under an
  axial, an oblique and a reflected prescription, and holds each RF pulse with
  the samples, offsets, centre and use of the design's.

(vs-coils-from-field-maps)=
## Coils from field maps

The field-map configuration uses electromagnetic simulations of the same coils loaded with the BrainWeb head model. mariepy, a port of MARIE 3.0, solves
the head in a quadrature birdcage, whose two linear modes are the body coil's
two channels, in the 8-channel coil and in the two arrays, and writes each
channel's circular components $B^\pm_c = \mu_0 (H_x \pm j H_y)$ over the head,
for the time dependence $e^{+j\omega t}$. With $B_0$ along $+z$, the part of a
channel's field that rotates with the magnetization is half the complex
conjugate of its $B^-_c$, and what it receives is weighted by the complex
conjugate of its $B^+_c$: $s^+_c \propto \overline{B^-_c}$ and
$s_c \propto \overline{B^+_c}$, scaled as the models' are. Outside the head
each map takes the value of the nearest voxel inside it, and between voxels it
is interpolated linearly. The maps show the dielectric effects the models do
not; they are solved in BrainWeb's head alone, so such a console examines
BrainWeb whatever the subject is called.

The maps' transmit coils come with the VOPs mariepy compresses from the same
fields, and every design is made under those of the exam's transmit coil: its
limits name the VOP file, the default shim, the drive of every channel per
hertz of a pulse's amplitude with which the channels' fields reach that
amplitude at the isocentre through the default shim,
$2\sqrt{N} / (\gamma \sum_c |B^-_c(\mathbf{0})|)$ in the maps' unit of drive, and the head and local SAR limits of IEC 60601-2-33's
normal operating mode. The IR cache then reports each subsequence's SAR against
the reference pulse in that coil ({doc}`../explanations/safety-checks`).

{class}`~pulserver.virtual.BrainWeb` includes the susceptibility-induced perturbation of $B_0$. Its head is water, of volume susceptibility $-9.05$ ppm, in air
of $0.36$ ppm (Schenck, Med Phys 23:815, 1996), and the field along $B_0$ is
the susceptibility difference convolved with the dipole kernel
$1/3 - k_z^2/|\mathbf{k}|^2$, whose $1/3$ is the Lorentz sphere's (Marques and
Bowtell, Concepts Magn Reson B 25:65, 2005). The constant and linear terms over
the head are removed, as a first-order shim removes them. The field is in ppm
of $B_0$, so a cube precesses $\gamma B_0$ times it faster, whatever
the magnet's field.

## Scan clock and sound

The virtual scanner can emulate real-time measurement and transfer.
{class}`~pulserver.virtual.Scan` uses the Fourier engine with a scan
clock equal to the sum of elapsed block durations. The engine is
constructed at scan initialization. The simulator releases groups
of whole blocks (spans) at least as long as the requested interval,
including their readouts, as returned by
{func}`~pulserver.virtual.simulate`, and their gradient sound.
For a specified playback speed, a span is released when the wall clock,
scaled by that speed, reaches the end of the span.
{func}`~pulserver.virtual.send_series` then sends each available
readout in order, at the simulated acquisition rate.

A simulation thread computes stretches ahead of release. Each stretch
has at least the requested span duration, ending at the first whole
block for which the cumulative number of acquired samples crosses
a multiple of $2^{18}$, or at the end of the scan. Thus a stretch
typically requires one Fourier transform of the images. It is
released as several spans, the final span including any short
remainder.

The clock starts sufficiently late that the estimated simulation
progress remains ahead of the acquisition clock throughout the scan.
Each stretch is due for release beginning at its scheduled time.
The simulator estimates its computation time from completed
stretches, per ADC sample for acquisition stretches (dominated by
Fourier encoding) or per unit scan duration for stretches without
ADC events, such as dummy repetitions. The latter estimate uses
the rate for acquisition stretches until a non-acquisition stretch
has been simulated. If simulation is faster than scan playback,
the clock starts after the first acquisition stretch has been
computed. For a more expensive simulation, such as a multichannel
head acquisition on a CPU, a larger fraction of the scan is
computed before starting the clock. If a stretch misses its
estimated deadline, the clock pauses until it is available and
subsequent spans retain the specified playback speed.

The sound is MATLAB Pulseq's, from `pypulseqpp.gradient_sound`: the gradients
along the physical axes, the x axis on the left channel, the y axis on the
right and half of the z axis on both, smoothed by MATLAB's Gaussian window of
$2\,\mathrm{round}(f_s/6000) + 1$ samples at the sample rate $f_s$, and scaled
so that the loudest sample of the scan is 0.95. The window reaches past the
ends of each span into the gradients on either side, so the spans' sounds,
joined, are the sound of the whole scan: that of `Sequence.sound` of the design
under the same prescription, to the single precision of the cache.
