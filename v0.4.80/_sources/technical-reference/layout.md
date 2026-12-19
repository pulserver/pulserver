# Design store and interfaces

This page specifies the design store layout and the data exchanged between the
design service, reconstruction proxy and scanner interpreter. The identity of a
design is described in {doc}`../explanations/architecture`.

## Design store

```text
designs/
  29258/                  one scan, with a client-assigned name
    3f9c0a1b2c3d4e5f60/   the scan's design
      sequence.seq        first file of the NextSequence chain, binary Pulseq
      sequence_main.seq   the remaining files, when there are prescans
      sequence.pseg       IR cache
      resolved.protocol
      manifest.json       identity and identifier, limits, package versions,
                          creation time, plugin and source, scan time,
                          field-of-view offset, SHA-256 of every file
    motion.buf            the poses of a scan corrected for motion, created
                          when its reconstruction starts
    motion.csv, .png      the poses published to it, as a table and a plot
```

The reconstruction proxy uses the identifiers in the MRD header to locate the
design in `<store>/<scan>/<id>/`. For design reuse and the design of record, see
{doc}`../explanations/architecture`.

## Interfaces

| Representation | Written by | Read by |
| --- | --- | --- |
| Protocol block (`[Protocol]` … `[Protocol End]`) | Design calls and interpreter | Both; the grammar is in {doc}`pulserver.protocol <../api/protocol>` and `pulseg_protocol.h` |
| Pulseq files, binary form | pypulseqpp, in a design call | The IR conversion and the reconstruction proxy |
| IR cache (`.pseg`) | {func}`pulserver.ir.convert` | The interpreter, through the C library in `src/c/` |
| MRD stream | Reconstruction client; the proxy, when forwarding | The proxy and its workers |

Pulserver implements orchestration in Python and IR conversion in C++
(`src/cpp/ir/`). The interpreter links against the C89 library (`src/c/`) for
compatibility with vendor toolchains ({ref}`c89-reader`).
