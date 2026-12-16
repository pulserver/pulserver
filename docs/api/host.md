# Design calls API

The design calls a scanner interpreter makes, the design store, the text
blocks the calls exchange and the playout model a cache is converted for.

```{eval-rst}
.. currentmodule:: pulserver.host
```

An interpreter host process lists, validates, generates and imports through
the `pulserver design` command, or `python -m pulserver.host`, answered in its
own process or in a warm server's; the calls, their replies and the store are
described in {doc}`../user-guide/running`, and the identity of a design in
{doc}`../explanations/architecture`.

## Calls

| Object | Description |
| --- | --- |
| {obj}`~pulserver.host.answer_design_call` | Answer one design call in the calling process: its exit status and reply. |

## Designs

| Object | Description |
| --- | --- |
| {obj}`~pulserver.host.DesignStore` | The designs of one scan, each in `<root>/<scan>/<id>/` and immutable once written. |
| {obj}`~pulserver.host.prune` | Remove scan directories of a store root, least recently used first. |
| {obj}`~pulserver.host.design_id` | Identifier of a design: the first 18 hexadecimal digits of its identity. |

## Wire blocks

```{eval-rst}
.. currentmodule:: pulserver.protocol
```

The text an interpreter exchanges with the design calls; a plugin needs none
of these functions. A listing carries every entry with its schema, as the `list` design call replies
it; a value block carries values only, as the `validate` and `generate` calls
read and reply them. These functions are the only place where keys and values
become text and text becomes them. The parsers return the key members for the
names they read, and a value block parsed against a listing returns each
string list as one of the listing's options.

The RF blocks follow a reply when the call asks for them: `[RfDefinitions]`
after the listing and `[RfLayout]` after the value block of a valid
validation, and so do the `[GradLayout]` and `[Padding]` blocks, after them. Their readers
ignore every other block, and the readers of the listing and the value block
ignore these.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.protocol.format_listing` | Format a protocol with its schema. |
| {obj}`~pulserver.protocol.parse_listing` | Read a protocol with its schema from a listing block. |
| {obj}`~pulserver.protocol.format_values` | Format a value block. |
| {obj}`~pulserver.protocol.parse_values` | Read a value block against the listing it was edited from. |
| {obj}`~pulserver.protocol.format_validation` | Format a `VALIDATE` reply. |
| {obj}`~pulserver.protocol.parse_validation` | Read a `VALIDATE` reply. |

## Playout model

```{eval-rst}
.. currentmodule:: pulserver.ir
```

How a vendor's sequencer plays a cache: the timing, waveform memory and
number format an interpreter states, and the playout it is checked against.
A plugin needs none of these.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.ir.plan_waves` | Where a playout holds a cache's waves in its waveform memory, all at once or a ring of slots per position, and whether it loads them in time: the layout the cache carries, or one for another budget. |
| {obj}`~pulserver.ir.SequencerTiming` | How a playout's sequencer plays segments: the time between them, an active segment's tail, the shortest wait a pure delay plays and its raster, and how early it ends a segment inside the silence the segment ends on. |
| {obj}`~pulserver.ir.WaveBudget` | The waveform memory, gradient raster, load rate and slots per position a playout affords the waves, which a cache is converted for. |
| {obj}`~pulserver.ir.Grouping` | The rule by which a repetition's blocks are grouped into virtual segments: where a boundary may fall, where it must, and which runs are split. |
| {obj}`~pulserver.ir.VendorProfile` | What a cache holds its numbers as, for the machine that reads it: a sequencer that plays integers is given integers, already scaled, so it converts nothing while it plays. |
| {obj}`~pulserver.ir.read_vendor` | The profile and grouping a vendor file states, refusing a file that states anything else or leaves a field out. |
| {obj}`~pulserver.ir.playout` | Both stages of a segmented playout of a cache, the scan or its receive-gain prescan, recorded: what each position prepares, the registers of each block, what each wave reads from waveform memory and, on request, the waveforms each block plays. |
