# Running the virtual scanner

The virtual scanner simulates acquisition from a phantom using a stored
design and sends the resulting MRD series to a reconstruction proxy, using the
same interfaces as a physical scanner ({doc}`../explanations/virtual-scanner`).
This workflow allows a sequence plugin and a reconstruction plugin to be
tested together without scanner hardware. The
{ref}`course <offline-reconstruction>` uses the Python interface.
A browser-based console is available at <https://pulserver.github.io/MaRGE/>.

## Command-line scans

`pulserver scan` imports a sequence file or generates a design and uses it
to simulate acquisition from a phantom. The resulting series can be saved
in an ISMRMRD file, sent to a reconstruction proxy or both:

```bash
pulserver scan --seq sequence.seq --limits system.txt \
  --orientation coronal --center 10 -5 3 --mrd raw.h5 --sound scan.wav

pulserver scan --plugins sequences --plugin gre2d --protocol protocol.txt \
  --limits system.txt --store designs --recon 127.0.0.1:9002 --output images
```

The command writes the design call's reply to standard output and reports
the scan clock on standard error.

- `--limits`: file containing the `[Limits]` block ({ref}`scanner-limits`).
  Chemical shifts are evaluated at its magnetic field strength `B0`.
  `--protocol` specifies a protocol block; the plugin defaults apply if
  omitted. If `--store` is omitted, the design is stored in a temporary
  directory.
- `--orientation`: the physical direction of each logical axis:

  | Orientation | Readout | Phase encoding | Slice selection |
  | --- | --- | --- | --- |
  | `axial` | +x | +y | +z |
  | `coronal` | +x | +z | −y |
  | `sagittal` | +y | +z | +x |

  For arbitrary orientations, set `--rotation` to the nine elements of the
  rotation matrix in row-major order. Set `--center` to the field-of-view
  centre in mm along the physical axes. These options override the protocol's
  field-of-view entries.
- The phase/frequency swap is enabled by default, corresponding to the
  orientations in the table. `--no-swap-phase-freq` exchanges the readout and
  phase-encoding axes and recomputes the slice axis to preserve a right-handed
  frame. For example, an axial scan then has its readout along +y.
- `--phantom`: JSON file specifying {class}`~pulserver.virtual.Ellipse`
  parameters in their documented units:

  ```json
  {"ellipses": [
    {"centre": [0.0, 0.0, 0.0], "semi_axes": [0.08, 0.06], "t1": 0.9, "t2": 0.07},
    {"centre": [0.02, 0.02, 0.0], "semi_axes": [0.02, 0.015], "shift_ppm": -3.45}
  ]}
  ```

  Set `--phantom brainweb` to simulate BrainWeb's normal brain
  ({class}`~pulserver.virtual.BrainWeb`), downloaded on first use. Its
  tissue model includes diffusion in grey matter, white matter and CSF.
  For this phantom, `--spacing` must be an integer number of mm or the
  reciprocal of an integer in mm. The default phantom comprises seven water
  vials surrounding a fat vial, with T1 from 0.3 s to 2.0 s and T2 from
  0.04 s to 0.3 s.
- `--spacing`: tissue sampling interval in mm; 1 by default. `--coils`
  specifies the phantom's receive coils. Alternatively, `--coil` selects
  a scanner coil configuration: `body`, `body/head48` or `head8/head32`
  (`transmit/receive`; the head arrays have 48 and 32 loops).
- `--nod DEGREES PERIOD` specifies sinusoidal rotation about the physical
  x axis, with amplitude in degrees and period in s. `--drift X Y Z`
  specifies translational velocity along the physical axes in mm/min.
  `--jumps RATE MM DEGREES` specifies random rigid-motion events with mean
  rate `RATE` per s and per-axis translation and rotation-vector component
  standard deviations `MM` (mm) and `DEGREES` (degrees). The coils remain stationary. `--girf DELAY_US TIME_CONSTANT_US`
  applies a gradient delay and first-order low-pass response.
  The console supports the same options.
- `--recon`: stream acquisitions to a reconstruction proxy. Provide the
  proxy with the design through a shared `--store` or by setting `--push`
  to its design intake. Images are written to `images.h5` in `--output`
  and DICOM images to individual files. A text error beginning with
  `pulserver:` causes the command to exit with status 1. Use
  `--reconstruction` to select the reconstruction plugin. Shipped sequence
  plugins have a default reconstruction plugin ({ref}`shipped-sequences`);
  for other sequences, this option is required.
- `--speed`: simulated acquisition rate relative to real time, applied once
  sufficient data have been simulated; by default acquisition proceeds at
  the simulation rate.
- `--device`: PyTorch device, such as `cpu` or `cuda`. If the requested
  CUDA device is unavailable, the command fails before sequence design and
  identifies the required package.

## Console server

`pulserver console` exposes the virtual scanner through a WebSocket. A
connected console can perform design calls, create exams and simulate
acquisitions from the subject's phantom:

```bash
pulserver console --plugins sequences --limits system.txt --store designs \
  --recon 127.0.0.1:9002 --port 8765
```

`--plugins` and `--recon-plugins` may be specified multiple times. The
first directory containing the requested plugin takes precedence. Specify
`--recon-plugins DIR` instead of `--recon` to run reconstruction in the console
process without a separate proxy
({class}`~pulserver.proxy.LocalReconstruction`). `--push` specifies a design
intake. Repeat `--origin` to specify the allowed browser origins; by default
all origins are accepted.

Set `--fields DIR` to use mariepy coil field maps for BrainWeb's head:
`<coil>.npz` for `body`, `head8`, `head32` and `head48`, and
`<coil>_vops.npz` for the two transmit coils. With these field maps, all exams
use BrainWeb and sequence design uses the VOPs of the selected transmit coil.
The console rejects maps computed at a Larmor frequency inconsistent with
the specified `B0`.

`--spacing` and `--device` act as for `pulserver scan`.

### Docker image

The Docker image runs the virtual scanner console with BrainWeb and its
field maps (`--fields=/console/fields`). By default acquisition proceeds in
real time and reconstruction runs in the console process. The WebSocket
listens on port 8765 and accepts connections from
`https://pulserver.github.io`, `http://localhost:8000` and
`http://127.0.0.1:8000`:

```bash
docker run -d --restart unless-stopped --name pulserver \
  -p 127.0.0.1:8765:8765 ghcr.io/pulserver/pulserver
```

Arguments after the image name are appended to the console command.
Single-valued options override the image defaults, whereas `--plugins`,
`--recon-plugins` and `--origin` extend the default lists. To invoke another
`pulserver` command, specify it instead of the console options. For example,
to set the tissue sampling interval to 2 mm:

```bash
docker run -d --restart unless-stopped --name pulserver \
  -p 127.0.0.1:8765:8765 ghcr.io/pulserver/pulserver \
  --spacing 2
```

The image includes the {ref}`shipped-sequences` and their reconstruction
plugins. Mount custom sequence and reconstruction plugin directories at
`/console/user/plugins` and `/console/user/recon`. These directories take
precedence over shipped plugins of the same name. Symbolic links must
resolve to paths inside the container. Updated plugin files take effect at
the next call:

```bash
docker run -d --restart unless-stopped --name pulserver \
  -p 127.0.0.1:8765:8765 \
  -v "$PWD/sequences:/console/user/plugins:ro" \
  -v "$PWD/recon:/console/user/recon:ro" \
  ghcr.io/pulserver/pulserver
```

### Console messages

Clients send JSON requests containing `call` and `id`
({doc}`../technical-reference/virtual-scanner`). Use
{meth}`Console.answer <pulserver.virtual.Console.answer>` to process a request
directly in Python, without a WebSocket connection.

### Subjects and coils

A subject named `brainweb`, or any subject with field maps, uses the BrainWeb
phantom. Other subjects use the vial phantom. The exam specifies its coil
configuration, defaulting to `--coil`. Every scan in an exam starts at
equilibrium and uses the same underlying phantom tissue model. The localizer
is generated from proton density, allowing prescription before acquisition.

### MaRGE

To connect MaRGE to the virtual scanner, set `MARGE_PULSERVER` to the
WebSocket address (for example, `ws://127.0.0.1:8765`). Its available sequences,
subject and RF coil are determined by the configured plugins, phantom and
coil configuration.

The browser build ([pulserver/MaRGE](https://github.com/pulserver/MaRGE),
published at <https://pulserver.github.io/MaRGE/>) connects using the query
parameter `?console=ws://127.0.0.1:8765` and reproduces the simulated scan sound.

## See also

* {doc}`../explanations/virtual-scanner`: the signal model.
* {doc}`../api/virtual`: the phantom, the Fourier engine, the scan clock and the client.
* {doc}`../technical-reference/virtual-scanner`: the console's messages.
