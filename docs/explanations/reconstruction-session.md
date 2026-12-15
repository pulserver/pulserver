# Reconstruction session

```{admonition} TL;DR
:class: tldr

- Each series is one connection: configuration, MRD header and readouts in, images out.
- The proxy checks the series, enriches it and runs the plugin in a worker process.
- The number of concurrent reconstructions (slots) follows memory and GPUs; a series without a slot waits on disk.
```

For every series the scanner's reconstruction client opens a connection, sends a configuration naming the reconstruction, the MRD header and the readouts as they are acquired, and waits for images. The same exchange serves a product reconstruction; pulserver's proxy answers it. A calibration scan and a gradient echo are two series and so two connections, each served, scheduled and answered on its own.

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

Worked example. The proxy has one slot. The calibration series arrives first and starts in a worker. The gradient echo arrives while it runs, is written to the disk queue and its client stays connected. When the calibration worker exits, its slot frees, the gradient echo is read back and reconstructed, and its images return on its own connection.

## Forwarding

Where the proxy and the reconstruction run on different computers, the proxy enriches each series and forwards it to an MRD server, such as a {class}`~pulserver.proxy.ReconServer`, on another computer. The forwarded series returns the image a local worker returns.

## The proxy on the command line

```bash
pulserver proxy --store designs --port 9002 --plugins recon --slots 1 --queue queue
```

- `--store` is the design store the design calls write; `--plugins` the directory of reconstruction plugin files the configuration may name.
- `--slots` bounds the series reconstructed at once; memory and the GPUs bound it further.
- `--queue` is the directory where a series waits on disk for a slot, its client connected.

## Wrapping up

The calibration scan and the gradient echo are two connections, each enriched, scheduled into a worker and answered on its own. A worker holds a whole series, yet a reconstruction cannot wait for the series to end: the slices of the gradient echo are ready long before its last readout ({doc}`reconstruction`).

```{note}
{class}`~pulserver.proxy.ReconProxy` serves the series, {class}`~pulserver.proxy.DesignIntake` receives pushed designs and {class}`~pulserver.proxy.ReconServer` takes forwarded series; {doc}`../api/proxy` lists the objects. {doc}`../user-guide/running` states the proxy's options.
```

```{tip}
{doc}`../generated/gallery/01-course/06_reconstruction_plugin` runs one series through the proxy.
```
