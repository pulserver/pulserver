# Design calls and reconstruction services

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
plugins are searched last ({ref}`shipped-sequences`). `--store` is the design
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

(scanner-limits)=
### Scanner limits

`--limits` names a file holding a `[Limits]` block, one `name: value` per line:

```text
[Limits]
max_grad: 40.0
grad_unit: mT/m
max_slew: 150.0
slew_unit: T/m/s
B0: 3.0
design_max_grad: 23.094
design_max_slew: 86.603
[Limits End]
```

Unprefixed lines are `pypulseqpp.Opts` arguments; `B0`, in T, is required.
The checks hold the design to them as sent, so include the RF and ADC dead
times, RF ringdown time and ADC sample divisor (left out, the dead times are
zero and the divisor four). `max_b1` is the transmit chain's peak B1, in µT or
`b1_unit`; left out, pulses are not limited. `max_grad` and `max_slew` are the
per-physical-axis coil limits.

| Limit | Meaning |
| --- | --- |
| `design_max_grad` | Gradient amplitude per logical axis, in `grad_unit`: the coil limit scaled by the share the rotation leaves each logical axis |
| `design_max_slew` | Slew rate per logical axis, in `slew_unit`, scaled the same way |
| `design_max_grad_any_rotation`, `design_max_slew_any_rotation` | The same for any rotation, used when `pmc_enable` is 1 and the sequence sets `EnablePmc` |
| `pmc_enable` | `1` when the scan follows the poses its reconstruction publishes |
| `design_rf_dead_time` | Least delay of an RF pulse in its block, in s |
| `design_rf_ringdown_time` | Least time from the end of an RF pulse to the end of its block, in s |
| `design_adc_dead_time` | Least delay of a readout in its block, and least time after it, in s |
| `design_max_b1` | Peak B1 pulses are designed to, in µT, below `max_b1`; pulses are lengthened to fit |
| `design_module_<role>_max_grad`, `design_module_<role>_max_b1` | Gradient amplitude and peak B1 (µT) for the modules of one role (class name or `role`) |
| `design_b1_by_role` | Floor of the peak-B1 search as a fraction of `max_b1`, splitting `design_max_b1` across roles; `0` or absent keeps it scan-wide |
| `plan_b1_roles` | `1` to plan the module roles afresh; otherwise the plugin variant's last plan is used |
| `design_period_<name>_us` | Length in µs asked for the `[Padding]` period `<name>`; read with `design_period` |

A design past `pns_limit` (or, following poses, past `max_slew` summed over
the axes) is designed again at a lower slew rate; one past a gradient
amplitude limit is refused ({ref}`slew-rate-search`). Each file records its
`DesignMaxSlew`, `DesignMaxGrad` and `DesignMaxB1`.

IR conversion options:

| Option | Meaning |
| --- | --- |
| `ir_vendor` | `PULSEG_VENDOR_*` code of the cache; 0 is vendor-neutral |
| `ir_label_column_map` | Three Pulseq label state indices, space-separated, for the ADC label columns |
| `ir_cache_ext` | Cache file extension; `.pseg` by default |
| `ir_vendor_file` | Vendor file for grouping and storage ({func}`~pulserver.ir.read_vendor`); unreadable refuses the call |
| `ir_wave_max_samples` | Waveform memory per gradient axis, in samples |
| `ir_wave_raster_us` | Playout gradient raster, in µs; given with `ir_wave_max_samples` |
| `ir_wave_load_us_per_sample` | Load time per sample per axis, in µs; 0 (default) leaves loading unchecked |
| `ir_wave_headroom` | Fraction of the playout time loading may take; 0.5 by default |
| `ir_wave_slots` | Slots per segment position for streaming; 2 by default |

Without the `ir_wave_` options every waveform is held at once on the gradient
raster ({class}`~pulserver.ir.WaveBudget`). Streamed waves that cannot load in
time are refused, naming the TR at which they would; a *Minimum* TR is designed
again at that TR.

Check limits ({doc}`../explanations/safety-checks`). A check whose limits are
left out does not run; a scanner always sends its nerve model and forbidden
bands, its acoustic transfer function where it has one, and VOPs for pTx.

| Limit | Meaning |
| --- | --- |
| `pns_chronaxie`, `pns_rheobase`, `pns_alpha` | Chronaxie model: chronaxie in s, rheobase in T/m/s, `alpha` 1 by default; rheobase and alpha one value or three (x y z) |
| `pns_<axis>_<field>` | SAFE model, axes `x`, `y`, `z`, fields `a1`–`a3`, `tau1`–`tau3` in ms, `stim_limit` in T/m/s, `g_scale` |
| `pns_limit` | Largest PNS response as a fraction of threshold; 1 by default |
| `forbidden_band_<n>` | Physical axis (`x`, `y`, `z` or `all`), lowest and highest frequency in Hz, optionally the readout amplitude in mT/m above which it is locked; without one, held to 8 mT/m (`RESONANCE_FLOOR`) |
| `vop_file` | `.mat` or `.npz` of VOPs and head SAR matrices; its `safety_factor` scales local SAR, `global_safety_factor` (default 1) global SAR |
| `vop_head_limit`, `vop_local_limit` | Head and local SAR limits in W/kg in the current operating mode |
| `vop_drive_per_hz` | Channel drive per Hz of RF amplitude, one value or one per channel; equal when left out |
| `vop_default_shim` | Magnitude and phase (rad) per channel for a pulse without RF shim; equal weights of unit norm when left out |
| `vop_coil` | Transmit configuration; must match the VOP file's `transmit` |
| `acoustic_file` | HDF5 acoustic transfer function; peak and A-weighted levels held to IEC 60601-2-33 |
| `acoustic_interval_us` | Sampling interval of `acoustic_file`'s bins, in µs |
| `segment_gap_us`, `segment_tail_us`, `segment_min_wait_us`, `segment_raster_us` | Sequencer timing in µs ({class}`~pulserver.ir.SequencerTiming`): gap after each segment, play-past of an active segment, shortest wait, wait raster. `segment_gap_us` is given with any of them |
| `segment_quiet_margin_us`, `segment_rf_tail_us`, `segment_adc_tail_us`, `segment_trigger_tail_us` | Silence kept when a segment ends early (negative or absent: never); busy time after an RF pulse, a readout and a digital output (0 by default) |

Under sequencer timing a design plays the time its file states or is refused;
the manifest records `played_time_s`. Unreadable limits are refused. The
contents of the VOP, vendor and acoustic files are part of the design's
identity.

### In-process calls

{func}`~pulserver.host.call` answers a design call in the calling process:

```python
from pulserver.host import DesignStore, call

limits = {"max_grad": 40.0, "grad_unit": "mT/m", "max_slew": 150.0,
          "slew_unit": "T/m/s", "B0": 3.0}
block = "[Protocol]\nTE: 5000\nnx: 96\n[Protocol End]\n"
status, reply = call("validate", plugins="sequences", plugin="gre2d",
                     limits=limits, block=block)
status, reply = call("generate", plugins="sequences", plugin="gre2d",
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

### Warm design server

```bash
pulserver design serve --plugins DIR --socket PATH
```

The server imports the engines and the plugins once, and answers each call in
a forked child: a plugin that ends its process fails only its call, with
`ERROR the design call ended with exit status N`. Calls run concurrently. It
keeps replies, lowered slew rates and designed pulses until it stops
({doc}`../developer-guide/internals/design-calls`).

`list`, `validate`, `generate` and `import` are forwarded when `--socket` (or
`PULSERVER_DESIGN_SOCKET`) names a running server; the reply is the same
either way. The server stops on `SIGINT` or `SIGTERM`. The socket is not
authenticated: its file permissions decide who may call.

The server logs one line per call to standard error. A request whose JSON
carries `log`, a file path, appends the call's full output there.
`PULSERVER_MODULE_COSTS` set to anything but `0` logs the load of each module
role.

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
| `--viewer-port` | Port on the receiver's host of a viewer also sent each stored image as an `AVR1` message (four bytes `AVR1`, three -1 and the file length as big-endian int32, then the file) |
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
printed. The two leads are stated, not fitted, so that an alignment cannot hide
a disagreement. Nothing is left beside the sequence.

## See also

* {doc}`../explanations/architecture`: the services and the design store.
* {doc}`../explanations/reconstruction-session`: the proxy, workers and forwarding.
* {doc}`../developer-guide/internals/design-calls`: limits, slew-rate search, server caches and the design intake.
* {doc}`../api/host` and {doc}`../api/proxy`: the API.
