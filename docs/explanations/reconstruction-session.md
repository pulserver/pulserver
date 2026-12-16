# Reconstruction session

```{admonition} TL;DR
:class: tldr

- Each series corresponds to one connection between the reconstruction client and the proxy.
- The proxy performs MRD enrichment against the stored design and routes the enriched series to a reconstruction worker.
- The concurrency limit depends on the available memory and GPUs. A series for which no worker slot is available is generally queued on disk.
```

A reconstruction session begins when the scanner's reconstruction client establishes a connection to the reconstruction proxy. The client transmits the reconstruction configuration and the MRD header, followed by the acquisitions as they become available. Each series has a separate connection and is scheduled independently, even when several series belong to the same examination. In the current GE scanner integration, reconstruction is performed on the scanner's dedicated reconstruction computer (VRE).

## Streaming protocol

The reconstruction client and proxy communicate using the Gadgetron MRD streaming protocol. The client sends a `CONFIG` message identifying the reconstruction plugin, a `HEADER` message identifying the stored design, and the `ACQUISITION` and optional `WAVEFORM` messages. The configuration can specify the reconstruction independently of the sequence that produced the data.

A valid stream ends with a `CLOSE` message or an acquisition with the `LAST_IN_MEASUREMENT` flag. The proxy uses this termination condition as well as correspondence with the design's readout table to distinguish a completed acquisition from an interrupted one. If the connection terminates without either indication of completion, the reconstruction output is discarded even if all the readouts have arrived.

The proxy returns `IMAGE` or `DICOM_WITHNAME` messages and any `TEXT` messages from the reconstruction, followed by `CLOSE`. If the series is rejected, the proxy reports the reason in a `TEXT` message prefixed with `pulserver:` before closing the connection.

```{figure} ../_static/session.svg
:figclass: only-light

MRD enrichment and reconstruction of an incoming series. The forwarding path illustrates the framework's integration interface, not a supported external reconstruction deployment for the current scanner integration.
```

```{figure} ../_static/session-dark.svg
:figclass: only-dark

MRD enrichment and reconstruction of an incoming series. The forwarding path illustrates the framework's integration interface, not a supported external reconstruction deployment for the current scanner integration.
```

## MRD enrichment and reconstruction

The prepared design must be present in the design store. The proxy uses the design identifier in the MRD header to retrieve the readout table. Each acquisition is matched to its readout in the execution order. The number of acquisitions and, when supplied, their scan counters must be consistent with that order. Duplicate headers, missing readouts and premature end-of-measurement flags cause the series to be rejected.

MRD enrichment supplies the header and acquisition metadata from the stored design. The sequence description is transmitted to the reconstruction as MRD waveforms before the acquisitions. The resulting stream is processed by the selected reconstruction plugin. A reconstruction executes as a separate worker process, isolating a reconstruction failure from other series. If specified, a reconstruction timeout limits the time allowed after the incoming stream has ended.

Data can be reconstructed as they arrive; individual images need not depend on every acquisition in the series. In contrast, the proxy withholds the reconstruction output until the incoming series has completed successfully. Images are delivered in MRD or, on request, DICOM format. When the client disconnects after completing the acquisition, its images can be retained for later retrieval or sent to a configured DICOM receiver.

## Workers and slots

A worker process reconstructs a single series and terminates. A pool of spare worker processes allows a process to be assigned without waiting for its startup. A reconstruction slot limits the number of concurrent workers; the default number of slots depends on host memory and the available GPUs. When either resource is insufficient to start another reconstruction, the enriched series is normally recorded to a disk queue, then replayed to a worker when sufficient resources become available. The client remains connected throughout. A series whose buffers alone exceed host memory cannot be reconstructed on that host.

Reconstructions of different series within the same examination can exchange data, such as calibration results, through the shared exam cache. In prospective motion correction, the reconstruction also publishes estimated poses to the scan during acquisition. This feedback requires concurrent acquisition and reconstruction, so such series are not deferred to the disk queue.

```{note}
The {doc}`reconstruction service internals <../developer-guide/internals/reconstruction-proxy>`
describe the proxy and its integration interfaces. The framework implements
an enriched-stream forwarding interface, but deployment on an arbitrary
external reconstruction computer is not currently supported by the scanner
integration. See {doc}`reconstruction` for the plugin interface and
{doc}`../user-guide/running` for command-line configuration.
```

```{tip}
{doc}`../generated/gallery/01-course/06_reconstruction_plugin` runs a series through the reconstruction proxy.
```
