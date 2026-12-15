# Running the virtual scanner

The virtual scanner plays a stored design on a phantom and sends the series
to a reconstruction proxy, as a scanner does
({doc}`../explanations/virtual-scanner`). It tests a sequence plugin and a
recon plugin together. A browser build of its console runs at
<https://pulserver.github.io/MaRGE/>.

## Design generation

Generate the design with a field-of-view offset, under the limits file
`system.txt` ({ref}`scanner-limits`):

```bash
printf '[Protocol]\nTE: 5000\nnx: 64\nny: 64\nfov_offset_x: 20.0\n[Protocol End]\n' \
  | pulserver design generate --plugins sequences --plugin gre2d --limits system.txt \
    --store designs --scan scan1
```

The reply is `GENERATED <id>`. Start a proxy on the same store
({doc}`running`):

```bash
pulserver proxy --store designs --port 9002 --plugins recon
```

## Acquisition

```python
from pulserver import virtual

design = "..."  # the identifier the generation replied
sequence = f"designs/scan1/{design}/sequence.seq"
phantom = virtual.Phantom(
    [
        virtual.Ellipse((0.02, 0.0, 0.0), (0.08, 0.06), t1=0.9, t2=0.07),
        virtual.Ellipse((0.02, 0.02, 0.0), (0.02, 0.015), t1=1.8, t2=0.25),
    ],
    coils=4,
)
readouts = virtual.simulate(sequence, phantom.tissue(1e-3))
received = virtual.send(
    ("127.0.0.1", 9002),
    "scan1",
    design,
    readouts,
    position_mm=(20.0, 0.0, 0.0),
    config="pics",
)
```

{meth}`~pulserver.virtual.Phantom.tissue` samples the phantom as cubes of
uniform magnetization, here 1 mm wide. Positions, semi-axes and spacing are in
m; T1, T2 and T2′ in s. The spacing sets how closely cubes follow edges, not
the image resolution; the cube count grows as $1/\Delta^2$ (or $1/\Delta^3$
for a volume).

{func}`~pulserver.virtual.simulate` returns one `(coils, samples)` array per
readout, in play order, demodulated. It runs on CUDA when blochsim and
bartorch both can (`pip install 'blochsim[cu12]' 'bartorch[cu12]'`, `cu13`
for CUDA 13), otherwise on the CPU with a warning; `device` overrides.
`motion` takes a {class}`~pulserver.virtual.RigidMotion`, at rest until its
`start` (seconds, or `"imaging"` for the first imaging excitation); `girf` a
{class}`~pulserver.virtual.Girf`. A tissue with `diffusion` loses $e^{-bD}$.

`config` names the recon plugin, here the shipped `pics`; a series naming none
is refused.

The phantom lies in the physical frame. The object above is centred on the
prescribed field of view, so it appears at the image centre. `position_mm`
becomes each acquisition's `position`. `received` holds the returned images,
DICOM datasets and texts; a text beginning `pulserver:` reports a refused or
failed series.

## Water and fat

A fat ellipse carries its chemical shift, resolved at `field_t` in T;
`off_resonance_hz` adds a global offset:

```python
water = virtual.Ellipse((0.02, 0.0, 0.0), (0.06, 0.05), t1=1.2, t2=0.08)
fat = virtual.Ellipse(
    (0.02, 0.07, 0.0), (0.04, 0.01), shift_ppm=-3.45, t1=0.35, t2=0.07
)
tissue = virtual.Phantom([water, fat], coils=4).tissue(1e-3, field_t=3.0)
readouts = virtual.simulate(sequence, tissue)
```

A chemical shift without `field_t` is refused. Generate the design under the
same `B0`, at which its ppm offsets are resolved.

## Real-time scan and sound

A {class}`~pulserver.virtual.Scan` releases each readout at its acquisition
time, with the sound of the gradients:

```python
import wave
import numpy as np

scan = virtual.Scan(sequence, tissue)
with wave.open("scan.wav", "wb") as audio:
    audio.setnchannels(2)
    audio.setsampwidth(2)
    audio.setframerate(int(virtual.SAMPLE_RATE))

    def acquired():
        for chunk in scan.chunks(speed=1.0):
            print(f"{chunk.stop:6.2f} s of {scan.duration:.2f} s")
            audio.writeframes(np.round(32767 * chunk.sound.T).astype("<i2").tobytes())
            yield from chunk.readouts

    received = virtual.send(
        ("127.0.0.1", 9002), "scan1", design, acquired(), config="pics"
    )
```

At `speed=1.0` the clock starts once the simulation will stay ahead, so the
scan lasts as long as on a scanner; `preparing` receives the wait. Without
`speed`, readouts come as fast as they are simulated.

## Oblique prescription

Add the nine `fov_rotation_ij` entries of the logical-to-physical rotation
$R$ to the protocol block ({doc}`../explanations/protocol`), and derate
`design_max_grad` and `design_max_slew` for $R$ ({ref}`scanner-limits`). Give
the acquisition and the client the same $R$, and $R$ times the offset as the
centre:

```python
import numpy as np

rotation = np.array([[0.866025, -0.5, 0.0], [0.5, 0.866025, 0.0], [0.0, 0.0, 1.0]])
centre = rotation @ (0.02, 0.0, 0.0)
phantom = virtual.Phantom(
    [virtual.Ellipse((0.0, 0.0, 0.0), (0.08, 0.06))],
    coils=4,
    rotation=rotation,
    position=centre,
)
readouts = virtual.simulate(sequence, phantom.tissue(1e-3), rotation=rotation)
received = virtual.send(
    ("127.0.0.1", 9002),
    "scan1",
    design,
    readouts,
    position_mm=1e3 * centre,
    rotation=rotation,
    config="pics",
)
```

The phantom appears at the image centre, and the images carry the columns
of $R$ as read, phase and slice directions.

## Command-line scans

`pulserver scan` imports a sequence file or generates a design, plays it on
a phantom, and writes the series to an ISMRMRD file, streams it to a proxy, or
both:

```bash
pulserver scan --seq sequence.seq --limits system.txt \
  --orientation coronal --center 10 -5 3 --mrd raw.h5 --sound scan.wav

pulserver scan --plugins sequences --plugin gre2d --protocol protocol.txt \
  --limits system.txt --store designs --recon 127.0.0.1:9002 --output images
```

The design call's reply goes to standard output, the scan clock to standard
error.

- `--limits`: the `[Limits]` block ({ref}`scanner-limits`); chemical shifts
  are resolved at its `B0`. `--protocol`: a protocol block; the plugin's
  defaults otherwise. Without `--store`, the design goes to a temporary
  directory.
- `--orientation`: the physical direction of each logical axis:

  | Orientation | Readout | Phase encoding | Slice selection |
  | --- | --- | --- | --- |
  | `axial` | +x | +y | +z |
  | `coronal` | +x | +z | −y |
  | `sagittal` | +y | +z | +x |

  `--rotation` gives another, nine elements row by row; `--center` the
  field-of-view centre in mm on the physical axes. Both replace the protocol's
  field-of-view entries.
- `--no-swap-phase-freq` turns the phase/frequency swap off (on by default):
  readout and phase directions exchange, so an axial scan reads along +y.
- `--phantom`: a JSON file of {class}`~pulserver.virtual.Ellipse` fields, in
  their units:

  ```json
  {"ellipses": [
    {"centre": [0.0, 0.0, 0.0], "semi_axes": [0.08, 0.06], "t1": 0.9, "t2": 0.07},
    {"centre": [0.02, 0.02, 0.0], "semi_axes": [0.02, 0.015], "shift_ppm": -3.45}
  ]}
  ```

  `--phantom brainweb` scans BrainWeb's normal brain
  ({class}`~pulserver.virtual.BrainWeb`), downloaded on first use, with
  diffusing grey matter, white matter and CSF; its `--spacing` is a whole
  number of mm or a whole fraction of one. The default phantom is seven water
  vials around one of fat, T1 0.3 s to 2.0 s, T2 0.04 s to 0.3 s.
- `--spacing`: tissue sampling in mm; 1 by default. `--coils` sets the
  phantom's own receive coils; `--coil` uses a scanner coil, `body`,
  `body/head48` or `head8/head32` (`transmit/receive`; 48 and 32 loops on a
  head helmet).
- `--nod DEGREES PERIOD` rotates the subject sinusoidally about physical x,
  `--drift X Y Z` translates it in mm/min, `--jumps RATE MM DEGREES` moves it
  at random `RATE` times a second; coils stay in place.
  `--girf DELAY_US TIME_CONSTANT_US` adds a delay and a first-order low pass.
  The console takes the same options.
- `--recon` streams to a proxy, which needs the design: share `--store` or
  `--push` to its intake. Images go to `images.h5` in `--output`, DICOM to
  their own files; a `pulserver:` text exits 1. `--reconstruction` names the
  recon plugin; by default a shipped `--plugin` uses its paired reconstruction
  ({ref}`shipped-sequences`), and anything else needs it.
- `--speed`: playback speed relative to a scanner, once the simulation is far
  enough ahead; as fast as simulated by default.
- `--device`: torch device, such as `cpu` or `cuda`. An unusable CUDA device
  is refused before the design call, naming the package to install.

## Console server

`pulserver console` serves a scanner console over a WebSocket: design calls,
exams on a subject, and scans played on the subject's phantom:

```bash
pulserver console --plugins sequences --limits system.txt --store designs \
  --recon 127.0.0.1:9002 --port 8765
```

`--plugins` and `--recon-plugins` repeat; the first directory holding a
plugin wins. `--recon-plugins DIR` instead of `--recon` reconstructs in the
console's process, without a proxy ({class}`~pulserver.proxy.LocalReconstruction`).
`--push` names a design intake. `--origin`, repeatable, restricts the browser
origins served; all by default.

`--fields DIR` takes the coils from mariepy field maps for BrainWeb's head:
`<coil>.npz` for `body`, `head8`, `head32` and `head48`, `<coil>_vops.npz` for
the two transmit coils. Every exam is then on BrainWeb, and every design is
made under the VOPs of its transmit coil. Maps solved at another Larmor
frequency than `B0` gives are refused.

`--spacing` and `--device` act as for `pulserver scan`.

### Docker image

The Docker image runs a console with BrainWeb and its field maps
(`--fields=/console/fields`), reconstructing in process, at scanner speed. It
serves `https://pulserver.github.io`, `http://localhost:8000` and
`http://127.0.0.1:8000` on port 8765:

```bash
docker run -d --restart unless-stopped --name pulserver \
  -p 127.0.0.1:8765:8765 ghcr.io/pulserver/pulserver
```

Options after the image name are added to the console's; single-valued ones
override, and `--plugins`, `--recon-plugins` and `--origin` add. Another
`pulserver` command runs in place of the console. Sampling at 2 mm:

```bash
docker run -d --restart unless-stopped --name pulserver \
  -p 127.0.0.1:8765:8765 ghcr.io/pulserver/pulserver \
  --spacing 2
```

It offers the {ref}`shipped-sequences` and their reconstructions.
Directories mounted at `/console/user/plugins` and `/console/user/recon` add
plugins, searched first, so a file there replaces a shipped one of the same
name. Symbolic links must resolve inside the container. Changes apply from the
next call:

```bash
docker run -d --restart unless-stopped --name pulserver \
  -p 127.0.0.1:8765:8765 \
  -v "$PWD/sequences:/console/user/plugins:ro" \
  -v "$PWD/recon:/console/user/recon:ro" \
  ghcr.io/pulserver/pulserver
```

### Console messages

A client sends JSON requests with `call` and `id`
({doc}`../developer-guide/internals/virtual-scanner`).
{meth}`Console.answer <pulserver.virtual.Console.answer>` answers one in
process, without a WebSocket.

### Subjects and coils

A subject named `brainweb`, or any subject with field maps, is BrainWeb;
others are the vials. An exam uses the coil it names, `--coil` by default. All
scans of an exam start from equilibrium on one tissue. The localizer is drawn
from the proton density, so an exam can be planned before any scan.

### MaRGE

MaRGE becomes such a console when `MARGE_PULSERVER` holds the address, here
`ws://127.0.0.1:8765`: its sequences are the plugins, its subject the phantom,
its RF coil the coil. Its browser build
([pulserver/MaRGE](https://github.com/pulserver/MaRGE), published at
<https://pulserver.github.io/MaRGE/>) connects with
`?console=ws://127.0.0.1:8765` and plays each scan's sound.

## See also

* {doc}`../explanations/virtual-scanner`: the signal model.
* {doc}`../api/virtual`: the phantom, the Fourier engine, the scan clock and the client.
* {doc}`../developer-guide/internals/virtual-scanner`: the console's messages.
