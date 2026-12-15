# Architecture

```{admonition} TL;DR
:class: tldr

- Two services: design calls on the scanner host, the reconstruction proxy on the reconstruction computer.
- Each design is stored once, under the SHA-256 of what it depends on, and never modified.
- The interpreter presents, plays and streams; pypulseqpp designs; the recon plugin's engine reconstructs.
```

The design calls answer each protocol edit, then design, check and store the
sequence. The proxy receives each series, completes it from the stored design
and runs the recon plugin. Lesson 1 of the {doc}`Course <../examples/course>`
runs one acquisition through both on the virtual scanner.

## Background

An MR scan passes through three stages that run on different computers. The
operator edits a **protocol** on the console: the parameters a product
sequence exposes, such as TE, TR, matrix and flip angle. When the scan starts,
the sequence is **designed**: every RF pulse, gradient and readout is
computed. The scanner **plays** it, and the digitized signals, the raw data,
are **reconstructed** into images.

pulserver sits between the stages. The design runs on the scanner host, where
the interpreter asks pulserver to answer each edit and to design, check and
convert the scan into the form the scanner plays. The reconstruction runs on
the reconstruction computer, which receives the raw data as an ISMRMRD (MRD)
stream. The raw data carry no description of the sequence that produced them;
the stored design does.

Two requirements follow. The scan that is played must be the scan that was
checked, so a design is written once, under an identifier derived from
everything it depends on, and never modified. And the reconstruction must find
that design from the data alone, so the identifier travels in the MRD header
and the proxy reads the design back from the store, or from the host that
pushed it.

## Capabilities

:::{container} capabilities

- **Answers design calls, one process per call or through a warm server.**

  Code: `pulserver design`, {doc}`pulserver.host <../api/host>`. Tests: *a forwarded call replies as the call answered in its own process*; *a crashing plugin fails only its call* (`test_design_server.py`).
- **A warm server reuses earlier replies, slew rates and pulses.**

  Code: `pulserver.host._memo`. Tests: *a kept validation is replied without evaluating again*; *generate starts at the slew rate another call validated* (`test_design_memo.py`).
- **Identifies a design by the SHA-256 of everything it depends on.**

  Code: `design_identity`. Tests: *one resolved protocol is one design*; *an edited plugin is another design of the same protocol* (`test_design_service.py`).
- **Identifies an imported chain by its files, prescription and packages.**

  Code: `pulserver design import`. Tests: *importing the same files at the same prescription is one design*; *an import under another package version or package file is another design* (`test_design_service.py`).
- **Gives each design a short identifier that the MRD header carries.**

  Code: {func}`~pulserver.host.design_id`. Tests: *a design identifier is three integers a float32 holds exactly*; *a design identifier holding another identity is refused* (`test_design_service.py`).
- **Writes a design whole, once, and never modifies it.**

  Code: {doc}`pulserver.host <../api/host>`. Tests: *a design being written is invisible until it is whole*; *two processes designing one protocol at once store it once* (`test_design_service.py`).
- **Keeps one design per scan and prunes whole scans, least recently used first.**

  Code: {class}`~pulserver.host.DesignStore`, {func}`~pulserver.host.prune`. Tests: *a design committed to a scan replaces the scan's previous design*; *pruning removes the scans unused for longest first* (`test_design_service.py`).
- **Pushes each design to a remote proxy, which verifies every file.**

  Code: {class}`~pulserver.proxy.DesignIntake`. Tests: *a generation pushes the design it replies*; *the intake refuses a tampered bundle with the reason* (`test_design_push.py`).
- **Reads each design once on the reconstruction side and keeps the most recent.**

  Code: `DesignCache`. Tests: *the least recently read design is read again when next named*; *a series naming no stored design is refused* (`test_proxy.py`).
- **Logs each call and reconstruction, with the output of spawned processes.**

  Code: {doc}`pulserver.host <../api/host>`. Tests: *a call naming a log file appends its outcome there* (`test_design_server.py`); *a logfile collects log output warnings and spawned children* (`test_logs.py`).

:::

## Division of responsibility

- **The interpreter** shows the protocol, plays the IR cache and streams raw data.
- **pypulseqpp** designs the sequence; any Pulseq tool can supply an imported chain.
- **The reconstruction engine** is what the recon plugin imports, usually bartorch.

## Method

```{figure} ../_static/architecture.svg
:figclass: only-light

The two services and their design store.
```

```{figure} ../_static/architecture-dark.svg
:figclass: only-dark

The two services and their design store.
```

### Acquisition flow

1. Protocol edit: the plugin evaluates it; the call replies with the achieved values and scan time ({doc}`protocol`).
2. Scan preparation: the call designs, checks ({doc}`safety-checks`), converts ({doc}`scanner-representation`), stores, and replies with the identifier.
3. Acquisition: the client streams MRD; the header names the design and the recon plugin.
4. Reconstruction: the proxy completes the stream from the design ({doc}`raw-data`) and runs the recon plugin ({doc}`reconstruction`).

### Design identity

Only the store persists. Any change to the plugin, a package version or the
VOP file makes a new design, so an identifier always names the design that was
checked and played.

### Design store

A design is a directory of Pulseq files, IR cache, resolved protocol and
manifest, held by a scan; a new design replaces the scan's previous one. The
proxy reads the Pulseq files, not the cache
({doc}`../developer-guide/internals/layout`).

## Examples

- {doc}`../generated/gallery/01-course/01_protocol_to_image`: one acquisition
  through both services on the virtual scanner.
- {doc}`../user-guide/running`: running the services.
- {doc}`../api/host`: the design calls and the store.
