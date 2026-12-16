# Scan pipeline and design store

```{admonition} TL;DR
:class: tldr

- Sequence design, scanner execution and reconstruction are separate stages of an acquisition.
- The design store associates the prepared Pulseq sequences and their IR cache with a scan and design identifier.
- The reconstruction proxy retrieves the stored design to enrich the acquired MRD stream before reconstruction.
```

The pulserver framework integrates Pulseq sequences and their reconstructions
with a clinical scanner's acquisition workflow, including interactive protocol
editing and scan preparation. Sequence design runs on the scanner host;
scanner execution is handled by the vendor-specific interpreter, and the
reconstruction can run on a separate computer. The design store provides the
information shared by these stages.

## Stages of a scan

During protocol editing, the interpreter invokes the design calls to evaluate
the requested protocol under the scanner limits. The reply contains the
resolved protocol, the estimated scan time and, optionally, the RF and
gradient layouts ({doc}`protocol`). At scan preparation, the sequence plugin
generates the Pulseq sequence chain using pypulseqpp. A sequence chain produced by
another Pulseq tool can also be imported. The design calls perform the
{doc}`safety-checks`, convert the sequence chain into the
{doc}`IR cache <scanner-representation>` and store the result.

The interpreter plays the IR cache on the scanner and the reconstruction
client sends the digitized signals as an MRD stream. The reconstruction proxy
retrieves the sequence chain and uses its acquisition labels and trajectory for
{doc}`MRD enrichment <raw-data>`. The enriched data are processed by a
{doc}`reconstruction plugin <reconstruction>`, which typically uses bartorch for
numerical reconstruction.

```{figure} ../_static/architecture.svg
:figclass: only-light

Acquisition workflow. The design host and reconstruction proxy access the same
stored design.
```

```{figure} ../_static/architecture-dark.svg
:figclass: only-dark

Acquisition workflow. The design host and reconstruction proxy access the same
stored design.
```

## Design identity

The identity of a design is a SHA-256 digest calculated from the inputs to
sequence generation and conversion. For a generated design, these include the
resolved protocol and prescription, scanner limits, plugin source and declared
dependencies, and the versions and Python source files of the installed
pulserver and pypulseqpp packages.
The contents of any VOP, vendor configuration and acoustic files specified in
the scanner limits also enter the digest. For an imported chain, the identity
includes its sequence files, prescription, averages and the software used to
check and convert it.

A stored design can therefore be reused when the inputs represented in its
identity are unchanged. A change to the plugin or scanner limits, for example,
results in a different identity even if the resolved protocol is identical.

The design identifier consists of the first 18 hexadecimal digits of the
identity. It can be represented by three 24-bit integers, each exactly
representable in a 32-bit floating-point scanner parameter. The MRD header
identifies the scan and its design separately through the `pulserver_scan` and
`pulserver_design` string parameters.

## Design store

The design store contains one directory per scan, with the prepared design
inside it. A design includes the Pulseq sequence chain, its IR cache and a
manifest recording its provenance. Generated designs also include the resolved protocol. The design is made available only after all its
files have been written; the reconstruction proxy reads the stored Pulseq
files rather than the IR cache.

Storing a new design replaces the scan's previous design. Store pruning
removes whole scan directories in order of least recent use, subject to the
configured retention limits and protection of recently used scans. A design
can also be transferred to a remote proxy through its design intake.

```{note}
The API reference covers {func}`~pulserver.host.design_id`,
{class}`~pulserver.host.DesignStore` and {class}`~pulserver.proxy.DesignIntake`.
```

```{tip}
{doc}`../generated/gallery/01-course/01_protocol_to_image` demonstrates the
acquisition workflow on the virtual scanner.
```
