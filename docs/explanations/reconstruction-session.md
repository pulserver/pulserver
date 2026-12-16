# Reconstruction session

```{admonition} TL;DR
:class: tldr

- Each series corresponds to one connection between the reconstruction client and the proxy.
- The proxy performs MRD enrichment against the stored design and routes the enriched series to a local reconstruction worker or a remote reconstruction server.
- The concurrency limit depends on the available memory and GPUs. A series for which no worker slot is available is generally queued on disk.
```

A reconstruction session begins when the scanner's reconstruction client establishes a connection to the reconstruction proxy. The client transmits the reconstruction configuration and the MRD header, followed by the acquisitions as they become available. Each series has a separate connection and is scheduled independently, even when several series belong to the same examination.

## Streaming protocol

The reconstruction client and proxy communicate using the Gadgetron MRD streaming protocol. The client sends a `CONFIG` message identifying the reconstruction plugin, a `HEADER` message identifying the stored design, and the `ACQUISITION` and optional `WAVEFORM` messages. The configuration can specify the reconstruction independently of the sequence that produced the data.

A valid stream ends with a `CLOSE` message or an acquisition with the `LAST_IN_MEASUREMENT` flag. The proxy uses this termination condition as well as correspondence with the design's readout table to distinguish a completed acquisition from an interrupted one. If the connection terminates without either indication of completion, the reconstruction output is discarded even if all the readouts have arrived.

The proxy returns `IMAGE` or `DICOM_WITHNAME` messages and any `TEXT` messages from the reconstruction, followed by `CLOSE`. If the series is rejected, the proxy reports the reason in a `TEXT` message prefixed with `pulserver:` before closing the connection.

```{figure} ../_static/session.svg
:figclass: only-light

MRD enrichment and routing of an incoming series to a local reconstruction worker or a remote reconstruction server.
```

```{figure} ../_static/session-dark.svg
:figclass: only-dark

MRD enrichment and routing of an incoming series to a local reconstruction worker or a remote reconstruction server.
```

## MRD enrichment and reconstruction

The design must be present in the design store, either because the design calls generated it there or because the files were transferred to the design intake. The proxy uses the design identifier in the MRD header to retrieve the readout table. Each acquisition is matched to its readout in the execution order. The number of acquisitions and, when supplied, their scan counters must be consistent with that order. Duplicate headers, missing readouts and premature end-of-measurement flags cause the series to be rejected.

MRD enrichment supplies the header and acquisition metadata from the stored design. The sequence description is transmitted to the reconstruction as MRD waveforms before the acquisitions. The resulting stream is processed by the selected reconstruction plugin. A local reconstruction executes as a separate worker process, isolating a reconstruction failure from other series. If specified, a reconstruction timeout limits the time allowed after the incoming stream has ended.

Data can be reconstructed as they arrive; individual images need not depend on every acquisition in the series. In contrast, the proxy withholds the reconstruction output until the incoming series has completed successfully. Images are delivered in MRD or, on request, DICOM format. When the client disconnects after completing the acquisition, its images can be retained for later retrieval or sent to a configured DICOM receiver.

## Workers and slots

A worker process reconstructs a single series and terminates. A pool of spare worker processes allows a process to be assigned without waiting for its startup. A reconstruction slot limits the number of concurrent workers; the default number of slots depends on host memory and the available GPUs. When either resource is insufficient to start another reconstruction, the enriched series is normally recorded to a disk queue, then replayed to a worker when sufficient resources become available. The client remains connected throughout. A series whose buffers alone exceed host memory cannot be reconstructed on that host.

Reconstructions of different series within the same examination can exchange data, such as calibration results, through the shared exam cache. In prospective motion correction, the reconstruction also publishes estimated poses to the scan during acquisition. This feedback requires concurrent acquisition and reconstruction, so such series are not deferred to the disk queue.

## Remote reconstruction

The reconstruction need not execute on the computer that hosts the proxy. The proxy can forward enriched MRD data to a separate reconstruction server, which manages its own workers and slots. The remote server returns the reconstruction output to the proxy for delivery to the original client. This separates acquisition-specific processing (including design lookup and MRD enrichment) from the computational resources used for reconstruction.

```{note}
{class}`~pulserver.proxy.ReconProxy` serves the reconstruction client, {class}`~pulserver.proxy.DesignIntake` receives transferred designs and {class}`~pulserver.proxy.ReconServer` receives forwarded series. See {doc}`architecture`, {doc}`raw-data` and {doc}`reconstruction` for the design store, MRD enrichment and reconstruction model, {doc}`../api/proxy` for the proxy API and {doc}`../user-guide/running` for its command-line configuration.
```

```{tip}
{doc}`../generated/gallery/01-course/06_reconstruction_plugin` runs a series through the reconstruction proxy.
```
