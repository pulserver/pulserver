# Command-line services

Pulserver provides two services for scanner integration. The design calls
resolve protocols and create stored designs on request from the interpreter.
The reconstruction proxy receives each raw-data series from the scanner's
reconstruction client, loads the corresponding design and returns the images.

When sequence design and reconstruction run on separate computers, use a
shared design store or configure the design calls to send designs to the
proxy's design intake. The proxy can also forward series to a reconstruction
server on a third computer. See {doc}`../explanations/architecture`.

## Design calls

```bash
pulserver design list     --plugins DIR --plugin NAME [--values FILE] [--limits FILE --rf-definitions] [--socket PATH]
pulserver design validate --plugins DIR --plugin NAME --limits FILE [--rf-layout] [--grad-layout] [--tr-padding] [--exam DIR] [--socket PATH] < VALUES
pulserver design generate --plugins DIR --plugin NAME --limits FILE --store DIR --scan NAME [--exam DIR] [--push URL] [--socket PATH] < VALUES
pulserver design import   --limits FILE --store DIR --scan NAME [--push URL] [--socket PATH] < IMPORT
pulserver design push     --store DIR --scan NAME --to URL ID...
pulserver design prune    --store DIR [--max-age-days D] [--max-bytes B]
```

Each call receives arguments and standard input and writes its reply to
standard output.

- `--plugins` specifies a directory of sequence plugin files, named
  `<plugin>.py`. The option may be repeated. The first directory containing the
  requested plugin takes precedence; the shipped plugins are searched last
  ({ref}`shipped-sequences`).
- `--limits` specifies the scanner limits file ({doc}`scanner-limits`).
- `--store` specifies the design store. The directory is created if needed.
- `--scan` identifies the scan whose design is stored. The value is a single
  directory name that does not begin with `.`.

| Call | Reply |
| --- | --- |
| `list` | `PROTOCOL` and the plugin's protocol listing for the options in `--values` ({ref}`plugin-options`); the `[RfDefinitions]` block if `--rf-definitions` is set |
| `validate` | `VALID <seconds>` or `INVALID`, an `INFO` line and the resolved value block; optional `[RfLayout]`, `[GradLayout]` and `[Padding]` blocks on request; `[Display]` when the evaluation provides display figures |
| `generate` | `GENERATED <id>` |
| `import` | `IMPORTED <id>` |
| `push` | `PUSHED <count>`: number of designs sent, excluding designs already stored by the intake |
| `prune` | `PRUNED <count>`: scans removed |

A failed call returns `ERROR <message>` and exits with status 1. If a plugin
terminates its process, the call exits with a nonzero status and no reply.
See {doc}`../explanations/protocol` for the protocol blocks.

- `--rf-layout`: report the RF layout of the requested protocol
  ({ref}`stating-the-rf-layout`). The amplitudes are relative to the peak
  amplitudes in the RF definitions. A peak-B1 limit can lengthen the pulses;
  obtain the RF definitions under the same scanner limits.
- `--rf-definitions`: evaluate the default protocol, with all explicit
  saturation bands offered by the plugin, under `--limits`. Without this
  option, `list` depends only on the plugin file, its options and the installed
  packages, so its reply can be cached at installation.
- `--grad-layout`: report the gradient layout of the requested protocol for
  the scanner's gradient heating calculation
  ({ref}`stating-the-gradient-layout`).
- `--tr-padding`: report `allowed` if a longer TR extends only the terminal
  delay and `none` otherwise ({ref}`padding-block`).
- `--exam`: specify the exam cache directory. It is passed to hooks that
  accept `exam` ({ref}`exam-cache`). Its files are part of the design's
  identity.

`generate` designs a sequence in the logical frame, checks it in the
physical frame, applies the prescribed field-of-view offset during conversion
and stores the resulting design. If the requested protocol resolves to an
existing design, the call returns the stored identifier without regenerating
the sequence.

### Import block

`import` stores a design from Pulseq files produced by any sequence design
tool. Specify the first file of the `NextSequence` chain in the import block.
The prescription and number of averages are optional:

```text
[Import]
file: /data/sequence.seq
fov_offset_x: 0.0
fov_offset_y: 20.0
fov_offset_z: 0.0
nex: 2
[Import End]
```

Offsets are in mm along the logical readout, phase and slice axes, with a
default of zero. Specify the prescription rotation through the
`fov_rotation_ij` entries ({doc}`../explanations/protocol`).

The `nex` value specifies the number of repetitions of the last file in the
chain, indexed by the `AVG` label. Blocks labelled `ONCE` 1 run only before the
first average; blocks labelled `ONCE` 2 run only after the last average
({meth}`pypulseqpp.Sequence.expand_repeats`). If `nex` exceeds 1, the call
rejects files that set `AVG` explicitly or contain no blocks common to all
averages. The checks and conversion are the same as for `generate`.

### In-process calls

Use {func}`~pulserver.host.answer_design_call` to execute a design call in the current Python process:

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

The plugin is reimported when its file changes.

### Design store

The directory structure of the design store is `<store>/<scan>/<id>/`
({doc}`../technical-reference/layout`). Storing a new design for a scan
replaces its previous design.

The `prune` command removes entire scan directories in ascending order of
last use. It first removes scans older than `--max-age-days` and then
removes additional scans until the store is within `--max-bytes`. Scans
used within the last day are retained. The same command applies to
design stores populated through a design intake.

### Design push

Configure `--push URL` (or `PULSERVER_DESIGN_PUSH`) to send generated or
imported designs to the proxy's design intake at
`http://<host>:<intake-port>` before the call returns. Use the separate
`push` command to send existing stored designs. The intake verifies each
file against the SHA-256 in the manifest and skips designs already stored.

If transmission fails, the call returns
`ERROR design <id> is stored but not pushed: <reason>` and exits with
status 1. This prevents the interpreter from receiving a design identifier
that the reconstruction proxy cannot resolve. Repeating the call
retransmits the stored design without regenerating it.

(warm-design-server)=
### Warm design server

```bash
pulserver design serve --plugins DIR --socket PATH
```

The warm server imports the engines and plugins once and executes each call
in its own process. If a plugin terminates its process, only that call
fails, with `ERROR the design call ended with exit status N`. Calls can run
concurrently. The server caches replies, reduced slew rates and designed
pulses for its lifetime ({doc}`../technical-reference/design-calls`).

Set `--socket` (or `PULSERVER_DESIGN_SOCKET`) to forward `list`, `validate`,
`generate` and `import` to a running warm server. The reply is
identical to a call executed directly. Stop the server with `SIGINT` or `SIGTERM`. The socket does not
implement authentication; access is controlled by its file permissions.

The server logs one line per call to standard error. Setting `log` to a file
path in the JSON request also appends the call's full output to that file.

## Reconstruction proxy

```bash
pulserver proxy --store DIR --port N --plugins DIR [--host ADDR] [--intake-port N] [--queue DIR] [--exams DIR] [--slots N] [--gpu-slots 1] [--spares 1] [--recon-timeout S] [--dicom] [--dicom-receiver HOST:PORT --dicom-receiver-title AE [--dicom-title AE] [--viewer-port N]] [--save-data DIR] [--idle-timeout S] [--logfile FILE] [--log-level LEVEL]
pulserver proxy --store DIR --port N --forward HOST:PORT [--forward-config NAME] [--host ADDR] [--intake-port N] [--recon-timeout S] [--dicom] [--dicom-receiver HOST:PORT --dicom-receiver-title AE [--dicom-title AE] [--viewer-port N]] [--save-data DIR] [--idle-timeout S] [--logfile FILE] [--log-level LEVEL]
```

| Option | Meaning |
| --- | --- |
| `--store` | Design store. For a motion-corrected scan, also contains `motion.buf`, `motion.csv` (pitch, roll, yaw in degrees; translation in mm) and `motion.png` |
| `--port` | TCP port for the reconstruction client |
| `--host` | Listen address; loopback by default, `0.0.0.0` for all |
| `--intake-port` | TCP port of the design intake; none by default |
| `--plugins` | Reconstruction plugin directory. May be repeated; searched before the shipped plugins. Required without `--forward` |
| `--queue` | Queue directory for series awaiting a reconstruction slot; temporary by default |
| `--exams` | Root directory for exam caches, one `exam-<ExamID>` directory per exam; private temporary location by default. Permissions of an existing root are preserved, permitting shared access by design calls from another user when configured |
| `--slots` | Maximum concurrent reconstructions; determined from memory and GPUs by default |
| `--gpu-slots` | Series per GPU when `--slots` is unset; 1 by default |
| `--spares` | Number of spare workers started in advance; 1 by default |
| `--recon-timeout` | Maximum reconstruction time after the series ends, in s; unlimited by default |
| `--forward` | `HOST:PORT` of the MRD server that reconstructs every series |
| `--forward-config` | Configuration name sent to the forwarding destination; defaults to the series' plugin |
| `--dicom` | Return images as DICOM |
| `--dicom-receiver` | `HOST:PORT` of a DICOM C-STORE receiver for images reconstructed after the client disconnects; needs `pulserver[dicom]` |
| `--dicom-receiver-title` | AE title of the receiver; required with `--dicom-receiver` |
| `--viewer-port` | Viewer port on the receiver's host; each stored image is also sent to this port as an `AVR1` message ({ref}`viewer-message`) |
| `--dicom-title` | Calling AE title of the proxy; `PULSERVER` by default |
| `--save-data` | Output directory for enriched series |
| `--idle-timeout` | Idle timeout in s without a connected client; does not apply during reconstruction. Unlimited by default |
| `--logfile` | Log file, including the output of workers and plugins; standard error by default |
| `--log-level` | `DEBUG`, `INFO` (default), `WARNING` or `ERROR` |

See {doc}`../explanations/reconstruction-session` and, for the client's
messages, {doc}`../technical-reference/reconstruction-client`.

### Series routing

The MRD header identifies the scan in `pulserver_scan` and the design in
`pulserver_design`. The proxy rejects a series without a corresponding
stored design. The client's configuration specifies the reconstruction
plugin by name or file path, directly or under `parameters.config`. If no
plugin is specified, the proxy rejects the series unless a forwarding
destination with `--forward-config` is configured.

If a reconstruction slot or sufficient memory is unavailable, the proxy
queues the series on disk and keeps the client connection open.

When a client disconnects, its images are retained for 24 hours and sent
when a subsequent series with the same `measurementID` connects. With
`--dicom-receiver`, the proxy sends all images of the disconnected series
to the configured receiver after reconstruction. Use the scanner's image
database as this receiver when the client may disconnect before a long
reconstruction completes.

### Saved series

Set `--save-data` to save each enriched series to
`<save-data>/mrd_<timestamp>.h5`, marked with `pulserver_enriched`. The file
has the extension `.h5.part` until the stream ends. To reproduce the
reconstruction from the saved series, use `pulserver replay`
({ref}`series-replay`).

### Proxy lifetime

`--idle-timeout` measures the time since the last client disconnected.
Without it, the proxy runs until `SIGINT` or `SIGTERM` and completes any
running series before exiting.

### Exam directory

Different reconstruction proxies can process series of the same exam
using a common `--exams` directory. A plugin hook stores results from a
calibration series by assigning `context.b0_map`, `context.b1_map` or
`context.coil_sensitivities`. Subsequent hooks retrieve these results from
the same exam cache ({class}`~pulserver.recon.ReconContext`). The exam cache
directory is removed when the exam is no longer active on any proxy,
either after the last proxy changes exams or after the idle expiry period.

### Forwarding

With `--forward`, the proxy enriches each series and sends it to the MRD
server at `HOST:PORT` instead of starting local reconstruction workers. It
sends a configuration file message containing the plugin name or the
`--forward-config` name (for example, a Gadgetron or FIRE pipeline).
The client's configuration text is not forwarded. The proxy relays the
server's reply after the client's stream ends.

### Sequence description and design intake

Each series includes ISMRMRD waveform messages describing the sequence chain
for simulation. Set `--intake-port` to start the HTTP design intake, which
writes received designs to `--store`. See
{doc}`../technical-reference/design-calls` for the message formats.

### Network exposure

The MRD stream and design intake implement neither authentication nor
encryption. The MRD header may contain patient data. Run these services on
the network connecting the scanner and reconstruction computer. Set
`--host` to the address of that interface; the default loopback address is
not accessible from the scanner.

## Reconstruction server

```bash
pulserver recon --plugins DIR --port N [--host ADDR] [--queue DIR] [--slots N] [--gpu-slots 1] [--spares 1] [--recon-timeout S] [--save-data DIR] [--idle-timeout S] [--logfile FILE] [--log-level LEVEL]
```

The reconstruction server receives enriched series from a forwarding
proxy and executes the reconstruction plugin specified in the configuration.
It requires no design store and performs no additional MRD enrichment. The
command-line options have the same meaning as for the proxy. The stream
does not implement authentication or encryption. On `SIGINT` or `SIGTERM`,
the server completes its running series before exiting.

(series-replay)=
## Series replay

```bash
pulserver replay SERIES --plugin FILE (--store DIR | --design SEQ) [--config TEXT] [--dicom] [--dicom-dictionary FILE] [--output DIR]
```

`pulserver replay` reconstructs one saved series in the current process
using the proxy's MRD enrichment procedure ({ref}`offline-reconstruction`).
Specify either a design store (`--store`) containing the design referenced
in the header, or the first sequence file of that design (`--design`).
In the latter case, the manifest must associate the file with the design
identifier in the header.

Images are written to `images.h5` in `--output`; DICOM images are written
to individual files. Set `--dicom` to write every image as DICOM.
`--dicom-dictionary` specifies the private dictionary
({ref}`dicom-attributes`). Plugin exceptions propagate directly, allowing
the traceback to identify the failing line.

## Playout validation

```bash
pulserver validate SEQ [--vendor ge] [--played FILE] [--dead-time-us N] [--rf-wait-us N] [--tolerance MT] [--rf-tolerance PCT] [--limits FILE] [--cache-ext EXT]
```

| Option | Meaning |
| --- | --- |
| `SEQ` | Sequence file to check |
| `--vendor` | Scanner vendor of the playout recording; if omitted, the comparison uses the sequence's own IR cache |
| `--played` | Playout recording to compare; if omitted, requested from installed vendor tooling |
| `--dead-time-us` | Time lead of the recording on all channels, in µs; 0 by default |
| `--rf-wait-us` | Additional time lead of the transmit channels, in µs; 0 by default |
| `--tolerance` | Maximum acceptable gradient difference in mT/m; defaults to a tolerance derived from the slew rate and raster in `--limits` |
| `--rf-tolerance` | Maximum acceptable RF difference as a percentage of the peak; 1 by default |
| `--limits` | `[Limits]` block for a sequence with no cache yet |
| `--cache-ext` | Cache extension, dot included; `.pseg` by default |

Exit status: 0 for agreement within tolerance, 1 for disagreement and
2 if the comparison could not be completed. The output reports the maximum
difference on each gradient axis relative to its peak.

A comparison with a vendor recording evaluates the agreement between
recorded playout and the sequence. A comparison with the IR cache tests only
whether the conversion preserves the sequence. The output identifies the
reference used.

Gradient amplitudes are compared in mT/m. Transmit channels are compared
in phase and waveform magnitude after amplitude scaling because the recording
does not provide peak B1. The fitted scale is reported. The recording time
leads are specified explicitly and are not fitted.

## Plugin logs

Plugins obtain a logger with `logging.getLogger(__name__)`. Under a warm
server, the call's output is written to the request's `log` file or the
server's standard error. Under the proxy, `--logfile` specifies the log
destination. Log entries include the timestamp, process ID, severity and
logger name.

(site-packages)=
## Site packages

Install a local wheel into the site library:

```bash
pulserver site --root /path/to/site/lib install ./my_qsm-1.2-py3-none-any.whl
```

`PULSERVER_SITE_PACKAGES` specifies the site library. To print its path,
run `pulserver site path`. This library takes precedence over the managed
packages for plugins, reconstruction workers and replay. Restart the
services after changing the library.

Check a plugin's requirements on each computer that runs it:

```bash
pulserver site check --plugin /path/to/recon50.py
```

Requirement declarations, wheel checks and provenance:
{doc}`../technical-reference/site-packages`.

## See also

* {doc}`../explanations/architecture`: the services and the design store.
* {doc}`../explanations/reconstruction-session`: the proxy, workers and forwarding.
* {doc}`../technical-reference/design-calls`: limits, slew-rate search, server caches and the design intake.
* {doc}`../api/host` and {doc}`../api/proxy`: the API.
