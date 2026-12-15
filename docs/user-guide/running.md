# Command-line services

pulserver runs two services. The design calls answer the scanner's
interpreter: they resolve protocols and store the designs the scanner plays.
The reconstruction proxy receives each series from the scanner's
reconstruction client, reads its design and returns the images.

On two computers, either share the design store or let the design calls push
each design to the proxy's intake. A reconstruction server on a third computer
can take series the proxy forwards. See {doc}`../explanations/architecture`.

## Design calls

```bash
pulserver design list     --plugins DIR --plugin NAME [--values FILE] [--limits FILE --rf-definitions] [--socket PATH]
pulserver design validate --plugins DIR --plugin NAME --limits FILE [--rf-layout] [--grad-layout] [--tr-padding] [--exam DIR] [--socket PATH] < VALUES
pulserver design generate --plugins DIR --plugin NAME --limits FILE --store DIR --scan NAME [--exam DIR] [--push URL] [--socket PATH] < VALUES
pulserver design import   --limits FILE --store DIR --scan NAME [--push URL] [--socket PATH] < IMPORT
pulserver design push     --store DIR --scan NAME --to URL ID...
pulserver design prune    --store DIR [--max-age-days D] [--max-bytes B]
```

Each call reads its arguments and standard input and replies on standard
output. `--plugins` is a directory of sequence plugin files, `<plugin>.py`,
repeatable; the first directory holding the plugin wins, and the shipped
plugins are searched last ({ref}`shipped-sequences`). `--limits` names the scanner
limits ({doc}`scanner-limits`). `--store` is the design
store, created when missing. `--scan` names the scan the design is stored for:
one directory name, not starting with `.`.

| Call | Reply |
| --- | --- |
| `list` | `PROTOCOL` and the plugin's listing at the options in `--values` ({ref}`plugin-options`); with `--rf-definitions`, the `[RfDefinitions]` block |
| `validate` | `VALID <seconds>` or `INVALID`, an `INFO` line and the resolved value block; then, if asked, `[RfLayout]`, `[GradLayout]` and `[Padding]`; and `[Display]` when the evaluation states display figures |
| `generate` | `GENERATED <id>` |
| `import` | `IMPORTED <id>` |
| `push` | `PUSHED <count>`: designs sent, not counting those the intake holds |
| `prune` | `PRUNED <count>`: scans removed |

A failed call replies `ERROR <message>` and exits 1. A plugin that ends its
process ends the call with no reply and a nonzero status. The blocks are
described in {doc}`../explanations/protocol`.

- `--rf-layout`: the RF layout of the request ({ref}`stating-the-rf-layout`),
  relative to the peaks listed under the same limits. A peak-B1 limit
  lengthens pulses, so list the definitions under the same limits.
- `--rf-definitions`: evaluates the default protocol, saturation bands placed,
  under `--limits`. Without it, `list` depends only on the plugin file, its
  options and the installed packages, so its reply can be cached at
  installation.
- `--grad-layout`: the gradient layout of the request
  ({ref}`stating-the-gradient-layout`), for gradient heating.
- `--tr-padding`: `allowed` where a longer TR only lengthens the closing
  delay, `none` otherwise ({ref}`padding-block`).
- `--exam`: the exam cache directory, passed to hooks that take `exam`
  ({ref}`exam-cache`). Its files become part of the design's identity.

`generate` designs in the logical frame, checks in the physical frame,
converts at the prescribed offset and stores. A request that resolves to a
stored design returns its identifier without designing again.

### Import block

`import` stores a Pulseq file from any tool. The block names the first file of
a `NextSequence` chain and, optionally, the prescription and averages:

```text
[Import]
file: /data/sequence.seq
fov_offset_x: 0.0
fov_offset_y: 20.0
fov_offset_z: 0.0
nex: 2
[Import End]
```

Offsets are in mm along the logical readout, phase and slice axes, zero when
left out. The rotation takes the `fov_rotation_ij` lines
({doc}`../explanations/protocol`). `nex` plays the last file of the chain that
many times, counted in `AVG`; blocks under `ONCE` 1 play before the first
average only, under `ONCE` 2 after the last only
({meth}`pypulseqpp.Sequence.expand_repeats`). With `nex` above 1, a file that
writes `AVG` itself, or has no block played every time, is refused. The chain
is checked and converted as `generate` does.

### In-process calls

{func}`~pulserver.host.answer_design_call` answers a design call in the calling process:

```python
from pulserver.host import DesignStore, answer_design_call

limits = {"max_grad": 40.0, "grad_unit": "mT/m", "max_slew": 150.0,
          "slew_unit": "T/m/s", "B0": 3.0}
block = "[Protocol]\nTE: 5000\nnx: 96\n[Protocol End]\n"
status, reply = answer_design_call("validate", plugins="sequences", plugin="gre2d",
                     limits=limits, block=block)
status, reply = answer_design_call("generate", plugins="sequences", plugin="gre2d",
                     limits=limits, block=block,
                     store=DesignStore("designs", "scan"))
```

An edited plugin file is imported again.

### Design store

The store holds `<store>/<scan>/<id>/`
({doc}`../developer-guide/internals/layout`). A new design for a scan replaces
the previous one. `prune` removes whole scans, least recently used first:
those older than `--max-age-days`, then others until the store is under
`--max-bytes`. Scans used within the last day are kept. Prune a store of
pushed designs the same way.

### Design push

With `--push URL` (or `PULSERVER_DESIGN_PUSH`), `generate` and `import` send
the design to the proxy's intake, `http://<host>:<intake-port>`, before
replying; `push` sends stored designs. The intake stores a design only if
every file matches the SHA-256 in its manifest, and skips one it holds.

A design that cannot be pushed replies
`ERROR design <id> is stored but not pushed: <reason>` and exits 1, so the
interpreter gets no identifier the intake lacks. Repeating the call pushes it
without designing again.

(warm-design-server)=
### Warm design server

```bash
pulserver design serve --plugins DIR --socket PATH
```

The server imports the engines and the plugins once, and answers each call in
its own process: a plugin that ends its process fails only its call, with
`ERROR the design call ended with exit status N`. Calls run concurrently. It
keeps replies, lowered slew rates and designed pulses until it stops
({doc}`../developer-guide/internals/design-calls`).

`list`, `validate`, `generate` and `import` are forwarded when `--socket` (or
`PULSERVER_DESIGN_SOCKET`) names a running server; the reply is the same
either way. The server stops on `SIGINT` or `SIGTERM`. The socket is not
authenticated: its file permissions decide who may call.

The server logs one line per call to standard error. A request whose JSON
carries `log`, a file path, appends the call's full output there.

## Reconstruction proxy

```bash
pulserver proxy --store DIR --port N --plugins DIR [--host ADDR] [--intake-port N] [--queue DIR] [--exams DIR] [--slots N] [--gpu-slots 1] [--spares 1] [--recon-timeout S] [--dicom] [--dicom-receiver HOST:PORT --dicom-receiver-title AE [--dicom-title AE] [--viewer-port N]] [--save-data DIR] [--idle-timeout S] [--logfile FILE] [--log-level LEVEL]
pulserver proxy --store DIR --port N --forward HOST:PORT [--forward-config NAME] [--host ADDR] [--intake-port N] [--recon-timeout S] [--dicom] [--dicom-receiver HOST:PORT --dicom-receiver-title AE [--dicom-title AE] [--viewer-port N]] [--save-data DIR] [--idle-timeout S] [--logfile FILE] [--log-level LEVEL]
```

| Option | Meaning |
| --- | --- |
| `--store` | Design store to read. Also holds a motion-corrected scan's `motion.buf`, `motion.csv` (pitch, roll, yaw in degrees; translation in mm) and `motion.png` |
| `--port` | TCP port for the reconstruction client |
| `--host` | Listen address; loopback by default, `0.0.0.0` for all |
| `--intake-port` | TCP port of the design intake; none by default |
| `--plugins` | Recon plugin directory, repeatable, searched before the shipped ones; required without `--forward` |
| `--queue` | Directory for series waiting for a slot; a temporary one by default |
| `--exams` | Directory of exam caches, `exam-<ExamID>` each; private temporary location by default. An existing one keeps its permissions, so design calls running as another user can read the maps |
| `--slots` | Series reconstructed at once; from memory and GPUs by default |
| `--gpu-slots` | Series per GPU when `--slots` is unset; 1 by default |
| `--spares` | Workers started ahead; 1 by default |
| `--recon-timeout` | Seconds a reconstruction may run after its series ends; unlimited by default |
| `--forward` | `HOST:PORT` of the MRD server that reconstructs every series |
| `--forward-config` | Config name sent to `--forward`; the series' plugin by default |
| `--dicom` | Return images as DICOM |
| `--dicom-receiver` | `HOST:PORT` of a DICOM store that receives images whose client has gone (C-STORE); needs `pulserver[dicom]` |
| `--dicom-receiver-title` | AE title of the receiver; required with it |
| `--viewer-port` | Port on the receiver's host of a viewer also sent each stored image as an `AVR1` message ({ref}`viewer-message`) |
| `--dicom-title` | AE title the proxy calls as; `PULSERVER` by default |
| `--save-data` | Directory each enriched series is kept in |
| `--idle-timeout` | Seconds without a client before closing, never during a reconstruction; unlimited by default |
| `--logfile` | Log file, including the output of workers and plugins; standard error by default |
| `--log-level` | `DEBUG`, `INFO` (default), `WARNING` or `ERROR` |

See {doc}`../explanations/reconstruction-session` and, for the client's
messages, {doc}`../developer-guide/internals/reconstruction-client`.

### Series routing

The MRD header names the scan in `pulserver_scan` and the design in
`pulserver_design`; a series naming no stored design is refused. The client's
config names the recon plugin, by name or file path, directly or under
`parameters.config`. A series naming none is refused unless the proxy forwards
with `--forward-config`.

A series that finds no free slot or memory is queued on disk; the client stays
connected.

Images for a dropped client are kept for a day and sent to the next series
with the same `measurementID`. With `--dicom-receiver`, all its images are
stored there once reconstructed. Name the scanner's image database as the
receiver when the client may exit before a slow reconstruction ends.

### Saved series

With `--save-data`, each series is written to `<save-data>/mrd_<timestamp>.h5`,
enriched and marked `pulserver_enriched`. It is named `.h5.part` until the
stream ends. `pulserver replay` reconstructs it to the same image
({ref}`series-replay`).

### Proxy lifetime

`--idle-timeout` counts from the last client leaving. Without it, the proxy
runs until `SIGINT` or `SIGTERM`, then finishes its running series.

### Exam directory

Series of one exam may be reconstructed by different proxies. A calibration
series stores its results under `--exams`; a later series reads them there: a
hook assigns `context.b0_map`, `context.b1_map` or
`context.coil_sensitivities`, and a later hook reads them
({class}`~pulserver.recon.ReconContext`). The directory is removed once the
last proxy on that exam moves on.

### Forwarding

With `--forward`, the proxy runs no workers: it enriches each series and sends
it to the MRD server at `HOST:PORT` with a config file message naming the
plugin, or the `--forward-config` name (for example a Gadgetron or FIRE
pipeline). The client's config text is not forwarded. The reply is relayed
once the client's stream has ended.

### Sequence description and design intake

Each series carries ISMRMRD waveforms describing the sequence chain for
simulation. `--intake-port` starts the HTTP design intake that stores pushed
designs in `--store`. Formats: {doc}`../developer-guide/internals/design-calls`.

### Network exposure

The MRD stream and the design intake are neither authenticated nor encrypted,
and the header carries patient data. Run them on the network between the
scanner and the reconstruction computer, with `--host` naming that interface;
the scanner cannot reach the loopback default.

## Reconstruction server

```bash
pulserver recon --plugins DIR --port N [--host ADDR] [--queue DIR] [--slots N] [--gpu-slots 1] [--spares 1] [--recon-timeout S] [--save-data DIR] [--idle-timeout S] [--logfile FILE] [--log-level LEVEL]
```

The reconstruction server receives series from a forwarding proxy and runs the
plugin its config names. It does not enrich: series arrive enriched. Options
are the proxy's. Its stream is not authenticated or encrypted. It stops on
`SIGINT` or `SIGTERM` after its running series.

(series-replay)=
## Series replay

```bash
pulserver replay SERIES --plugin FILE (--store DIR | --design SEQ) [--config TEXT] [--dicom] [--dicom-dictionary FILE] [--output DIR]
```

`pulserver replay` reconstructs one saved series in the calling process,
enriched as the proxy does ({ref}`offline-reconstruction`). The design is the
one the header names in `--store`, or the chain whose first file is
`--design`, which its manifest must record under the design the header names.

Images go to `images.h5` in `--output`, DICOM to their own file names.
`--dicom` writes every image as DICOM; `--dicom-dictionary` names the private
dictionary ({ref}`dicom-attributes`). Plugin exceptions are not caught, so the
traceback names the failing line.

## Playout validation

```bash
pulserver validate SEQ [--vendor ge] [--played FILE] [--dead-time-us N] [--rf-wait-us N] [--tolerance MT] [--rf-tolerance PCT] [--limits FILE] [--cache-ext EXT]
```

| Option | Meaning |
| --- | --- |
| `SEQ` | Sequence file to check |
| `--vendor` | Machine the recording came from; without it, the check is against the sequence's own IR cache |
| `--played` | Recording to check; without it, requested from the vendor's tooling if installed |
| `--dead-time-us` | Lead of the recording on every channel, in µs; 0 by default |
| `--rf-wait-us` | Further lead of the transmit channels, in µs; 0 by default |
| `--tolerance` | Largest gradient difference counted as agreement, in mT/m; from the slew rate and raster of `--limits` by default |
| `--rf-tolerance` | Largest transmit difference, percent of peak; 1 by default |
| `--limits` | `[Limits]` block for a sequence with no cache yet |
| `--cache-ext` | Cache extension, dot included; `.pseg` by default |

Exit status: 0 agree, 1 differ, 2 could not compare. The output gives the
largest difference per gradient axis against its peak.

Against a vendor recording, the check shows the machine plays what was
written. Against the IR cache, it shows only that the conversion preserved the
sequence. The output states which ran.

Gradients are compared in mT/m. Transmit channels are compared in phase and in
magnitude shape, since the recording carries no peak B1; the fitted scale is
printed. The two leads are stated, not fitted.

## Plugin logs

Plugins log with `logging.getLogger(__name__)`. Under a warm server a call's
output goes to the request's `log` file or the server's standard error; under
the proxy, to `--logfile`, stamped with time, process ID, level and logger.

(site-packages)=
## Site packages

Install a local wheel into the site library:

```bash
pulserver site --root /path/to/site/lib install ./my_qsm-1.2-py3-none-any.whl
```

`PULSERVER_SITE_PACKAGES` names the library; `pulserver site path` prints it.
It takes precedence over the managed packages for plugins, reconstruction
workers and replay. Restart the services after a change.

Check a plugin's requirements on each computer that runs it:

```bash
pulserver site check --plugin /path/to/recon50.py
```

Requirement declarations, wheel checks and provenance:
{doc}`../developer-guide/internals/site-packages`.

## See also

* {doc}`../explanations/architecture`: the services and the design store.
* {doc}`../explanations/reconstruction-session`: the proxy, workers and forwarding.
* {doc}`../developer-guide/internals/design-calls`: limits, slew-rate search, server caches and the design intake.
* {doc}`../api/host` and {doc}`../api/proxy`: the API.
