# Pulserver

Pulserver is a Python framework for developing and executing
[Pulseq](https://pulseq.github.io/) acquisitions with integrated image
reconstruction. The current scanner integration is for GE MR scanners.

## Main features

- **Interactive sequence design.** Expose sequence parameters on the scanner
  console and provide feedback on achievable timing and scan duration during
  protocol prescription.
- **Automatic sequence preparation.** Generate, verify and convert Pulseq
  sequences for execution on the scanner.
- **Integrated reconstruction.** Enrich acquired raw data with sequence metadata
  and process them using reconstruction plugins.

The independent [virtual scanner](https://pulserver.github.io/pulserver-virtual-scanner/latest/) exercises the same design and reconstruction workflows on a digital phantom.

```{figure} _static/architecture.svg
:figclass: only-light

Acquisition and reconstruction workflow.
```

```{figure} _static/architecture-dark.svg
:figclass: only-dark

Acquisition and reconstruction workflow.
```

## Getting started

The {doc}`Course <examples/course>` introduces sequence and reconstruction
plugin development, starting with a protocol and reconstruction of recorded MRD data.

## Documentation

| Section | Contents |
| --- | --- |
| {doc}`user-guide/index` | Installation, configuration and operation. |
| {doc}`examples/course` | Learn to develop acquisition and reconstruction plugins. |
| {doc}`examples/tours` | Standalone examples of advanced applications and workflows. |
| {doc}`explanations/index` | Scientific concepts, data representations and computational principles. |
| {doc}`api/index` | Detailed programming interfaces. |
| {doc}`technical-reference/index` | Internal formats, algorithms and interoperability specifications. |
| {doc}`developer-guide/index` | Development and contribution to Pulserver itself. |

## Citation and source code

The [GitHub repository](https://github.com/pulserver/pulserver) provides the
source code, licensing information and [recommended citation](https://github.com/pulserver/pulserver#citation).

```{toctree}
:hidden:
:maxdepth: 2

user-guide/index
examples/index
explanations/index
api/index
technical-reference/index
developer-guide/index
misc/index
```
