# Design calls

Interfaces for design calls from the scanner interpreter, persistent design
storage, protocol communication and the scanner-specific execution model
used in IR conversion.

```{eval-rst}
.. currentmodule:: pulserver.host
```

An interpreter host process submits `list`, `validate`, `generate` and
`import` requests through the `pulserver design` command or
`python -m pulserver.host`. Design calls execute in the calling process or
in a warm server's child process. For command syntax, replies and storage, see
{doc}`../user-guide/running`; for design identity, see
{doc}`../explanations/architecture`.

## Calls

| Object | Description |
| --- | --- |
| {obj}`~pulserver.host.answer_design_call` | Execute one design call in the calling process and return its exit status and reply. |

## Designs

| Object | Description |
| --- | --- |
| {obj}`~pulserver.host.DesignStore` | Immutable designs for a scan, stored in `<root>/<scan>/<id>/`. |
| {obj}`~pulserver.host.prune` | Remove scan directories from a design store, least recently used first. |
| {obj}`~pulserver.host.design_id` | Identifier of a design: the first 18 hexadecimal digits of its identity. |

## Wire blocks

```{eval-rst}
.. currentmodule:: pulserver.protocol
```

These functions serialize and parse the text blocks exchanged between the
interpreter and Pulserver. They are not required for plugin development.
The `list` reply contains a listing with the protocol entries and their
schemas. The `validate` and `generate` calls accept value blocks, which
contain only parameter values. A `validate` reply includes the resolved values.
The corresponding parsers return enum
members for recognised parameter keys. When a listing is supplied, the
value-block parser maps string-list values to the options defined in the
listing.

When requested and supplied by the plugin's evaluation, RF data appear
in an `[RfDefinitions]` block after the listing or an `[RfLayout]` block
after the resolved values of a successful `validate` call. The optional gradient and padding data follow as
`[GradLayout]` and `[Padding]` blocks. Each parser operates on its own block
and ignores unrelated blocks.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.protocol.Parameter` | Current value and schema of a protocol entry. |
| {obj}`~pulserver.protocol.Kind` | Type of a protocol entry on the wire. |
| {obj}`~pulserver.protocol.InputMode` | Presentation mode of a numeric console entry. |
| {obj}`~pulserver.protocol.Validation` | Protocol validation outcome with values, duration, status and optional layouts. |
| {obj}`~pulserver.protocol.Display` | Read-only console estimates: echo spacing, pixel bandwidth and frame time. |
| {obj}`~pulserver.protocol.format_listing` | Format a protocol with its schema. |
| {obj}`~pulserver.protocol.parse_listing` | Read a protocol with its schema from a listing block. |
| {obj}`~pulserver.protocol.format_values` | Format a value block. |
| {obj}`~pulserver.protocol.parse_values` | Parse a value block using its corresponding protocol listing. |
| {obj}`~pulserver.protocol.format_validation` | Format a `VALIDATE` reply. |
| {obj}`~pulserver.protocol.parse_validation` | Read a `VALIDATE` reply. |

## Playout model

```{eval-rst}
.. currentmodule:: pulserver.ir
```

Interfaces for the vendor-specific sequencer timing, waveform memory,
numerical representation and simulated execution of the IR cache. These
interfaces are not required for plugin development.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.ir.plan_waves` | Return the waveform-memory allocation associated with a cache or calculate it for another budget, including resident or ring-buffer storage and waveform loading deadlines. |
| {obj}`~pulserver.ir.SequencerTiming` | Sequencer timing parameters: inter-segment interval, active-segment tail, minimum duration and raster of pure delays, and early termination within a segment's trailing silence. |
| {obj}`~pulserver.ir.WaveBudget` | Available waveform memory, gradient raster, waveform loading rate and number of slots per position used for cache conversion. |
| {obj}`~pulserver.ir.Grouping` | Constraints on permissible and mandatory virtual-segment boundaries within a repetition, and on the identification of distinct virtual segments. |
| {obj}`~pulserver.ir.VendorProfile` | Numerical representation of cache data for the target sequencer, including pre-scaled integer values for sequencers that use integer representations. |
| {obj}`~pulserver.ir.read_vendor` | Read the profile and grouping from a vendor file; reject unknown or missing fields. |
| {obj}`~pulserver.ir.playout` | Record both stages of segmented execution of a scan or its receive-gain prescan: preparation at each position, block registers, waveform-memory accesses and, optionally, the executed block waveforms. |
