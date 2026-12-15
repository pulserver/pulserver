# Scan pipeline and design store

```{admonition} TL;DR
:class: tldr

- A scan passes three stages: design, playout on the scanner, reconstruction.
- pulserver runs them in two services, the design host and the reconstruction proxy, joined by a design store.
- Each design is stored once under the digest of what it depends on, and the raw data name it.
```

An MR scan passes through three stages on different computers: the sequence is designed, the scanner plays it, and the digitized signals are reconstructed into images. pulserver runs a Pulseq sequence through these stages on a clinical scanner as if it were a product sequence: it answers the console while the operator edits the protocol, checks and converts the design into what the scanner plays, and completes and reconstructs the raw data.

A typical exam is a calibration scan followed by a 2D spoiled gradient echo, `gre2d`, of 2 interleaved slices and a 64 x 64 matrix, with $T_E$ set to *Minimum* and the slices prescribed 45° oblique. The stages of such an exam run in two services, joined by a design store.

## Stages of a scan

The operator edits a **protocol** at the console: the parameters a product sequence exposes, such as echo time $T_E$, repetition time $T_R$, matrix and flip angle. When the scan starts, the sequence is **designed**: every RF pulse, gradient and readout is computed from the protocol. The scanner then **plays** the sequence, and the digitized signals, the **raw data**, are **reconstructed** into images.

Design and playout run on the scanner host. Reconstruction runs on a separate computer that receives the raw data as an ISMRMRD (MRD) stream. The raw data do not describe the sequence that produced them; the design does.

```{figure} ../_static/architecture.svg
:figclass: only-light

The design calls on the scanner host, the reconstruction proxy and the design store between them.
```

```{figure} ../_static/architecture-dark.svg
:figclass: only-dark

The design calls on the scanner host, the reconstruction proxy and the design store between them.
```

## Services

The **design calls** answer the scanner interpreter. At every protocol edit a call evaluates the sequence plugin and replies with the achieved values and the scan time. At scan preparation a call designs the sequence, checks it ({doc}`safety-checks`), converts it into the IR cache the scanner plays ({doc}`scanner-representation`) and stores the result.

The **reconstruction proxy** receives each series from the scanner's reconstruction client. It reads the design the series names, completes the stream with what the design knows ({doc}`raw-data`), and runs the reconstruction plugin ({doc}`reconstruction`).

The interpreter presents the protocol, plays the IR cache and streams the raw data. pypulseqpp designs the sequence, and any Pulseq tool can supply an imported chain. The reconstruction engine is what the reconstruction plugin imports, usually bartorch.

## Design identity

Two requirements shape the store. The scan that is played must be the scan that was checked, and the reconstruction must find that scan from the data alone.

A design is therefore written whole, once, and never modified. Its **identity** is the SHA-256 digest of everything the design depends on: the resolved protocol, the plugin source, the package versions and the VOP file for SAR checks. An edit to any of these gives another digest, so one resolved protocol is one design, and an edited plugin is another design of the same protocol.

The MRD header carries the first 18 hexadecimal digits of the digest as three 24-bit integers, which a float32 holds exactly. The proxy reads the design back from the store by this identifier, or from the host that pushed it.

## Design store

A design is a directory of Pulseq files, the IR cache, the resolved protocol and a manifest. A scan holds one design: committing a new design replaces the previous one, and pruning removes whole scans, least recently used first. The proxy reads the Pulseq files, not the cache. A design being written is invisible until it is whole.

Worked example. The gradient echo is resolved, designed and stored under the digest of its protocol, plugin source, package versions and VOP file. A second edit that resolves to the same protocol gives the same digest and so the same stored design. Changing one package version changes the digest, so the same protocol is designed and stored again, and the series header names whichever design was played.

## Design identifiers in code

```python
from pulserver.host import design_id

identity = "0123456789abcdef" * 4   # SHA-256 of what the design depends on
design_id(identity)                 # '0123456789abcdef01'
```

- `identity` is the hexadecimal SHA-256 digest of the resolved protocol, the plugin source, the package versions and the VOP file; the design calls compute it.
- {func}`~pulserver.host.design_id` keeps its first 18 digits, the identifier the MRD header carries as three 24-bit integers.
- The proxy looks the design up by that identifier in the {class}`~pulserver.host.DesignStore`.

## Wrapping up

Every design of the exam is stored once under the digest of what it depends on, and the raw data name it. An identity only names a design once its protocol is fixed, yet the operator's request is not: *Minimum* has no number until the gradient echo has been designed, and a typed value may be one the readout cannot reach. Resolving the request is the first problem ({doc}`protocol`).

```{note}
{func}`~pulserver.host.design_id` gives the identifier, {class}`~pulserver.host.DesignStore` the store and {class}`~pulserver.proxy.DesignIntake` the push of a design to a remote proxy.
```

```{tip}
{doc}`../generated/gallery/01-course/01_protocol_to_image` runs one acquisition through both services on the virtual scanner.
```
