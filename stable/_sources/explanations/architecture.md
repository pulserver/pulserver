# Scan pipeline and design store

```{admonition} TL;DR
:class: tldr

- Sequence design, scanner execution and reconstruction are separate stages of an acquisition.
- The design store associates the prepared Pulseq sequences and their IR cache with a scan and design identifier.
- The reconstruction proxy retrieves the stored Pulseq sequence files to enrich the acquired MRD stream before reconstruction.
```

The pulserver framework integrates [Pulseq](https://pulseq.github.io/) sequences (Layton et al., 2017) and their reconstructions
with a clinical scanner's acquisition workflow, including interactive protocol
editing and scan preparation. In the current GE scanner integration, sequence
design runs on the scanner host, the vendor-specific interpreter executes the
sequence on the scanner, and reconstruction runs on the scanner's dedicated
reconstruction computer (VRE). The design store provides the information
shared by these stages.

## Stages of a scan

During protocol editing, the interpreter invokes the design calls to evaluate
the requested protocol under the scanner limits. The reply contains the
resolved protocol, the estimated scan time and, optionally, the RF and
gradient layouts ({doc}`protocol`). At scan preparation, the sequence plugin
generates the Pulseq sequence chain. A sequence chain produced with a separate
Pulseq design tool can also be imported. The design calls perform the
{doc}`safety-checks`, convert the sequence chain into the
{doc}`IR cache <scanner-representation>` and store the result.

The interpreter plays the IR cache on the scanner and the reconstruction
client sends the digitized signals as an MRD stream. The reconstruction proxy
retrieves the sequence chain and uses its acquisition labels and trajectory for
{doc}`MRD enrichment <raw-data>`. The enriched data are processed by a
{doc}`reconstruction plugin <reconstruction>`, which defines the numerical
reconstruction procedure.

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

## Stored designs and design identity

Pulserver retains the prepared design for each scan. This includes the Pulseq
sequence chain, the IR cache, the resolved protocol where available, and a
manifest recording the design inputs and provenance. The interpreter uses the
IR cache for scanner execution, whereas the reconstruction proxy reads the
Pulseq sequence chain.

The stored design serves two purposes. It allows a previously prepared design
to be reused when the inputs to sequence generation and conversion remain
unchanged. It also makes the Pulseq sequence files available to the reconstruction proxy
for MRD enrichment.

Each design is identified by a SHA-256 digest derived from its inputs,
including the resolved protocol and prescription, scanner limits, sequence
plugin and relevant software dependencies. The scanner inputs include the
contents of relevant VOP, vendor configuration and acoustic files. The
identity of an imported design
also depends on its constituent Pulseq files. Consequently, identical protocol
parameters do not necessarily correspond to identical designs if the underlying
software or scanner configuration differs.

The design identifier consists of the first 18 hexadecimal digits of the
identity, which can be represented exactly by three 24-bit values in the
scanner's floating-point parameters. The scan and design identifiers are
included in the MRD header (`pulserver_scan` and `pulserver_design`,
respectively), establishing the correspondence between the acquired data
and the stored pulse sequence.

Design storage, reuse and management are handled automatically by Pulserver.
A new design replaces the previous design for that scan once its files are
complete; the store is pruned according to the configured retention policy.
These operations do not require intervention from the sequence or
reconstruction plugin developer.

```{note}
The {doc}`design store and interfaces <../technical-reference/layout>`
page describes the files exchanged between the design host, interpreter and
reconstruction services.
```

```{tip}
{doc}`../generated/gallery/01-course/01_protocol_to_image` demonstrates the
protocol and reconstruction workflow using recorded MRD data.
```

## References

Layton KJ et al. (2017). Pulseq: A rapid and hardware-independent pulse sequence prototyping framework. *Magn Reson Med*, 77:1544–1552. [doi:10.1002/mrm.26235](https://doi.org/10.1002/mrm.26235).
