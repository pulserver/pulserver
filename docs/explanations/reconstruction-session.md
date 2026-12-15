# Reconstruction session

```{admonition} TL;DR
:class: tldr

- The proxy speaks Gadgetron's MRD streaming protocol: one series per connection, images back on the same one.
- The client's config names the recon plugin, so any plugin can reconstruct a design.
- Each series runs in its own worker, queued on disk when slots or memory run out, or is forwarded to a reconstruction server.
```

The scanner's reconstruction client opens one connection per series, sends a
config, the MRD header and the acquisitions, and reads images back. The proxy
refuses a series it cannot serve, enriches it ({doc}`raw-data`) and runs the
recon plugin. Lessons 6 to 8 of the {doc}`Course <../examples/course>` use it.

## Background

For every series the scanner's reconstruction client opens a connection,
sends a configuration naming the reconstruction, the MRD header and the
readouts as they are acquired, and waits for images. The same exchange serves
a product reconstruction; pulserver's proxy answers it.

The proxy has three jobs. It checks that it can serve the series: the header
must name a stored design and the configuration a recon plugin. It enriches the
stream from the design ({doc}`raw-data`). And it runs the plugin, in a worker
process so that a failing reconstruction ends one series and nothing else.
Reconstructions are heavy, so the number running at once follows the memory and
GPUs available; a series that finds no free slot waits on disk while the
client stays connected. On a site where the proxy and the reconstruction run
on different computers, the proxy forwards the enriched series to an MRD server
instead of running a worker.

## Capabilities

:::{container} capabilities

- **Accepts one series per connection, returns its images, then closes.**

  Code: {class}`~pulserver.proxy.ReconProxy`. Tests: *a series returns images then closes*; *a connection that sends nothing is not a failed series* (`test_proxy.py`).
- **Runs the plugin the config names, by name or file path.**

  Code: {class}`~pulserver.proxy.ReconProxy`. Tests: *the proxy resolves a plugin file path to its stem*; *a series opening with its header names no reconstruction and is refused* (`test_proxy.py`).
- **Reads each design from the store or its own intake.**

  Code: `DesignCache`, {class}`~pulserver.proxy.DesignIntake`. Tests: *a design pushed to the intake is reconstructed from its store*; *a series naming no stored design is refused* (`test_proxy.py`).
- **Refuses a malformed stream with a message the console shows.**

  Code: {class}`~pulserver.proxy.ReconProxy`. Tests: *a series carrying no header or two is refused*; *a series that ends before its last readout is refused* (`test_proxy.py`).
- **Returns nothing of a stream that ends without `CLOSE`.**

  Code: {class}`~pulserver.proxy.ReconProxy`. Test: *a scan stopped after its last readout exports nothing* (`test_proxy.py`).
- **Reconstructs each series in a fresh worker process.**

  Code: {class}`~pulserver.proxy.ReconProxy`. Tests: *the spare worker is replaced after each series*; *the proxy process does not import the reconstruction engine* (`test_proxy.py`).
- **Bounds concurrent series by slots and memory; queues the rest on disk.**

  Code: `--slots`, `--gpu-slots`, `--queue`. Tests: *a series with every slot busy is held on disk until one frees*; *a series arriving while memory is short is held on disk until a series finishes* (`test_proxy.py`).
- **Stops a reconstruction past its timeout and tells the client.**

  Code: `--recon-timeout`. Test: *a reconstruction past the recon timeout is stopped and reported* (`test_proxy.py`).
- **Returns MRD images or DICOM.**

  Code: `--dicom`. Tests: *images come back as dicom when asked*; *forwarded images come back as dicom when asked* (`test_proxy.py`).
- **Forwards each enriched series to a reconstruction server.**

  Code: `--forward`, {class}`~pulserver.proxy.ReconServer`. Tests: *a forwarded series returns the image a local worker returns*; *a forwarded series names its reconstruction in a config file message* (`test_proxy.py`).
- **Shares an exam cache between the series of one exam.**

  Code: `--exams`. Tests: *the series of one exam share its exam cache*; *a closed proxy leaves the exam root for the proxies still running* (`test_proxy.py`).
- **Publishes the poses of a motion-corrected series to the running scan.**

  Code: `pulserver.proxy._motion`. Tests: *a motion corrected series publishes its poses to the scan*; *a series not corrected for motion writes no pose file* (`test_proxy.py`).
- **Keeps each series enriched for an offline rerun that gives the same image.**

  Code: `--save-data`. Tests: *a kept series runs offline and gives the image the proxy returned*; *a kept series given its design is not enriched twice* (`test_proxy.py`).
- **Holds images for a dropped client, or sends them to a DICOM receiver.**

  Code: `--idle-timeout`, `--dicom-receiver`. Tests: *images whose client has gone reach it when it returns*; *the images of a series whose client has gone reach the dicom receiver* (`test_proxy.py`).

:::

## Division of responsibility

- **The client** sends the series and shows the images.
- **The recon plugin** turns the series into images ({doc}`reconstruction`).

## Method

```{figure} ../_static/session.svg
:figclass: only-light

A series enriched, then reconstructed in a worker or forwarded.
```

```{figure} ../_static/session-dark.svg
:figclass: only-dark

A series enriched, then reconstructed in a worker or forwarded.
```

### Messages

A series is `CONFIG`, `HEADER`, `ACQUISITION`s and optional `WAVEFORM`s,
then `CLOSE`; the reply is `IMAGE`, `DICOM_WITHNAME` and `TEXT`, then `CLOSE`.
A refusal is one `TEXT` beginning `pulserver:`. A stream without `CLOSE` is an
unfinished scan and gets nothing back.

### Workers and slots

A worker reconstructs one series and exits. Slots follow memory and GPUs. A
series that finds none is queued on disk; the client stays connected
({doc}`../developer-guide/internals/reconstruction-proxy`).

### Forwarding

With `--forward`, the proxy enriches each series and sends it to an MRD
server, such as a {class}`~pulserver.proxy.ReconServer`, on another computer.

## Examples

- {doc}`../generated/gallery/01-course/06_reconstruction_plugin`: one series through the proxy.
- {doc}`../user-guide/running`: the proxy's options.
- {doc}`../api/proxy`: {class}`~pulserver.proxy.ReconProxy` and {class}`~pulserver.proxy.ReconServer`.
