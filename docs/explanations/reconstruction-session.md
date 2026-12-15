# Reconstruction session

For every series the scanner's reconstruction client opens a connection, sends a configuration naming the reconstruction, the MRD header and the readouts as they are acquired, and waits for images. The same exchange serves a product reconstruction; pulserver's proxy answers it. This page describes the messages of a series, how the proxy decides whether to serve it, and how reconstructions are scheduled.

## Messages

A series is one connection in Gadgetron's MRD streaming protocol. The client sends `CONFIG`, `HEADER`, the `ACQUISITION` messages, optional `WAVEFORM` messages, then `CLOSE`. The proxy replies with `IMAGE` or `DICOM_WITHNAME` messages and `TEXT`, then `CLOSE`. A refusal is one `TEXT` message beginning `pulserver:`, which the console shows. A stream that ends without `CLOSE` is an unfinished scan, such as one stopped after its last readout, and gets nothing back.

The configuration names the reconstruction plugin by name or file path, so any plugin can reconstruct any design. The header names the stored design ({doc}`architecture`).

```{figure} ../_static/session.svg
:figclass: only-light

A series is enriched, then reconstructed in a worker or forwarded.
```

```{figure} ../_static/session-dark.svg
:figclass: only-dark

A series is enriched, then reconstructed in a worker or forwarded.
```

## Serving a series

The proxy has three jobs:

1. It checks that it can serve the series. The header must name a design in the store or pushed to its intake, the configuration must name a plugin, and the stream must be well formed: one header, readouts that match the design, and a last readout. Otherwise it refuses with a message.
2. It enriches the stream from the design ({doc}`raw-data`).
3. It runs the plugin ({doc}`reconstruction`) in a worker process, so that a failing reconstruction ends one series and nothing else. A series past the reconstruction timeout is stopped and reported.

Images return as MRD images or, on request, as DICOM. Images whose client has gone are held until it returns, or sent to a DICOM receiver.

## Workers and slots

A worker reconstructs one series and exits, and a fresh spare worker replaces it. Reconstructions are heavy, so the number running at once, the **slots**, follows the memory and the GPUs available. A series that finds no free slot, or arrives while memory is short, waits on disk while the client stays connected, and runs when a series finishes. The series of one exam share an exam cache. A series corrected for motion publishes its poses to the running scan.

Worked example. A proxy has two slots. Three series arrive: the first two start in workers, the third is written to the disk queue and its client stays connected. When the first worker exits, its slot frees, the third series is read back and reconstructed, and its images return on its own connection.

## Forwarding

Where the proxy and the reconstruction run on different computers, the proxy enriches each series and forwards it to an MRD server, such as a {class}`~pulserver.proxy.ReconServer`, on another computer. The forwarded series returns the image a local worker returns.

```{note}
{class}`~pulserver.proxy.ReconProxy` serves the series, {class}`~pulserver.proxy.DesignIntake` receives pushed designs and {class}`~pulserver.proxy.ReconServer` takes forwarded series; {doc}`../api/proxy` lists the objects. {doc}`../user-guide/running` states the proxy's options.
```

```{tip}
{doc}`../generated/gallery/01-course/06_reconstruction_plugin` runs one series through the proxy.
```
