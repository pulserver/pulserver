# Protocol API

The entries of a scanner protocol, and the text blocks that carry them between
the design calls and the scanner interpreter.

```{eval-rst}
.. currentmodule:: pulserver.protocol
```

A protocol entry has a kind, a current value and the schema the scanner UI
presents it with: a range and increment for a numeric entry, and options for a
dropdown. Times are integer microseconds, the unit of the scanner's time
parameters. A preset is a negative value that the UI shows as a word and
that a scanner sequence maps to a design choice, such as the shortest echo
time. The grammar of the blocks is the one `pulseg_protocol_parse` reads on the
interpreter side.

## Entries

| Object | Description |
| --- | --- |
| {obj}`~pulserver.protocol.TEPreset` | Echo-time presets. |
| {obj}`~pulserver.protocol.TRPreset` | Repetition-time presets. |

## Parameter names

The names of the interpreter's parameter table, grouped by the value type the
table declares, and the options of its string-list parameters. A scanner
sequence names its entries with them. Each name is a member of a `StrEnum`, so
a key is a `str` that equals and hashes as its wire name; the keys of a
protocol stay members until a wire block formats them.

| Object | Description |
| --- | --- |
| {obj}`~pulserver.protocol.UIParam` | Collects the keys of every UI control, and returns the keys of the user entries and of the six explicit saturation bands, `exsat1` to `exsat6`. |
| {obj}`~pulserver.protocol.ConfigKey` | Keys the sequence declares to the interpreter rather than shows. |
| {obj}`~pulserver.protocol.UserKey` | Keys of the float user entries, `user0_value` to `user45_value`. |
| {obj}`~pulserver.protocol.UserNameKey` | Keys of the descriptions naming the user entries, `user0_name` to `user45_name`. |
| {obj}`~pulserver.protocol.SequenceType` | Options of `sequence_type`. |
| {obj}`~pulserver.protocol.ImagingMode` | Options of `imaging_mode`. |
| {obj}`~pulserver.protocol.PreparationType` | Options of `preparation_type`. |
| {obj}`~pulserver.protocol.TriggerType` | Options of `trigger_type`: Pulseq trigger channel names. |
| {obj}`~pulserver.protocol.Excitation` | Options of `excitation`: the excitations pypulseqpp's sequences take. |

## Prescription

The field-of-view offset and orientation the interpreter fills from the
scanner's prescription. The entries close every listing and are not bound to a
design argument; the host applies the offset when it builds the IR, and checks
the design in the physical frame the orientation gives.

| Object | Description |
| --- | --- |

## Wire blocks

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
