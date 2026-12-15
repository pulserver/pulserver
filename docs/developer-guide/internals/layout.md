# Design store and interfaces

The files a design call leaves on disk, and the representations the two
services and the interpreter exchange. The identity of a design is described in
{doc}`../../explanations/architecture`.

## Design store

```text
designs/
  29258/                  one scan, named by whatever plays it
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

A design is reused while its scan holds it; a design call that resolves to
another design stores it in place of the scan's previous one. The
reconstruction client names the scan and the design in the MRD header, and the
proxy reads the design from `<store>/<scan>/<id>/`.

The proxy reads the Pulseq files, not the cache: the cache is derived for
playout, and the Pulseq files are the design of record.

## Interfaces

| Representation | Written by | Read by |
| --- | --- | --- |
| Protocol block (`[Protocol]` … `[Protocol End]`) | Design calls and interpreter | Both; the grammar is in {mod}`pulserver.protocol` and `pulseg_protocol.h` |
| Pulseq files, binary form | pypulseqpp, in a design call | The IR conversion and the reconstruction proxy |
| IR cache (`.pseg`) | {func}`pulserver.ir.convert` | The interpreter, through the C library in `src/c/` |
| MRD stream | Reconstruction client; the proxy, when forwarding | The proxy and its workers |

Orchestration is Python, the IR passes are C++ (`src/cpp/ir/`) and the library
the interpreter links is C89 (`src/c/`), for the vendor toolchains
({ref}`c89-reader`).
