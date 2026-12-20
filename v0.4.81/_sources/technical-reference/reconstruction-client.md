# Reconstruction client messages

The scanner-side reconstruction client streams one series per TCP
connection to the reconstruction proxy
({doc}`../user-guide/running`) using Gadgetron MRD streaming messages.
The client receives reconstructed images from the proxy and returns them
to the scanner console.

The proxy derives the encoding counters, flags, encoding spaces and
trajectory from the associated design during MRD enrichment
({doc}`../explanations/raw-data`). The client transmits the measured data,
design identifier and reconstruction plugin name.

## Messages

A series is sent in this order:

| Message | Identifier | Content |
| --- | --- | --- |
| `CONFIG_FILE` or `CONFIG_TEXT` | 1 or 2 | The reconstruction plugin: a config file message holding its name, or a config text holding a bare name or the path of its `<plugin>.py` file, or either under `parameters.config` of a JSON, YAML or XML text |
| `HEADER` | 3 | The MRD XML header, once |
| `ACQUISITION` | 1008 | One per readout of the sequence chain, in play order |
| `WAVEFORM` | 1026 | Optional, anywhere after the header: physiological waveforms, passed to the reconstruction unchanged |
| `CLOSE` | 4 | The end of the series |

A stored design does not specify a reconstruction plugin. A series without a
plugin name in its configuration, or without a configuration message, is
rejected unless the proxy forwards it with `--forward-config`. For a path
ending in `.py`, the proxy extracts the plugin name from the file stem and
searches its own `--plugins` directories; the path's directory is ignored.

After sending the series, the client reads messages until the proxy's
`CLOSE`: images (`IMAGE`, 1022), DICOM datasets (`DICOM_WITHNAME`, 1018)
and text messages (`TEXT`, 5), in reconstruction output order. Results
are withheld until the series has ended successfully, either with the
client's `CLOSE` or the final acquisition flagged
`LAST_IN_MEASUREMENT`, even if the reconstruction finishes on receipt of
the last readout. A text message beginning `pulserver:` reports a series
failure. The proxy responds immediately to a rejected series with this
message and a `CLOSE`; it then discards incoming messages until the client
closes the connection. This allows the client to complete transmission
and receive the diagnostic.

For an acquisition stopped by the scanner, the client closes the write
side of the TCP connection without sending a `CLOSE` and reads the
response. The series is rejected and all reconstruction outputs withheld,
even if the full expected number of readouts was transmitted.

## Header

| Element | Requirement | Use |
| --- | --- | --- |
| `pulserver_scan`, a `userParameterString` | Required | The scan the design is stored for: the `--scan` of the design call, one directory name of the design store |
| `pulserver_design`, a `userParameterString` | Required | The identifier of the design the interpreter plays, from the `GENERATED` or `IMPORTED` reply: 18 hexadecimal digits, which are three 24-bit integers of six digits each |
| `experimentalConditions.H1resonanceFrequency_Hz` | Required by the MRD schema | DICOM `ImagingFrequency` |
| `acquisitionSystemInformation.receiverChannels` | Optional | The coil count of a reconstruction buffer laid out before its first acquisition |
| `ExamID`, a `userParameterString`, or else `studyInformation.studyInstanceUID`, or else `studyInformation.studyID` | Optional | The exam; the series of one exam share its exam cache, and a series without one is an exam of its own |
| `fov_offset_mm`, a `userParameterString` | Optional | Field-of-view centre position, specified by three space-separated coordinates in mm along the logical readout, phase and slice axes. The proxy applies a receive-phase correction for the difference between this offset and the offset used in IR conversion. Default: the converted offset |
| `subjectInformation`, `studyInformation`, `measurementInformation`, `acquisitionSystemInformation` | Optional | Copied into the DICOM datasets; `relativeTablePosition` is not |
| `measurementInformation.measurementID` | A non-negative integer when `systemVendor` names GE | The DICOM series number on a GE system: of the first series the reconstruction returns, and `100 × measurementID + k` of the `k`-th after it |
| `dicom:<attribute>`, a `userParameterString` | Optional | A DICOM attribute of every image ({ref}`dicom-attributes`) |
| `encoding` | Optional | Replaced with one encoding space per subsequence plus a separate encoding space for navigator readouts when present. The reconstruction space uses the sequence-defined matrix size and field of view, with a slice dimension of one for 2D stacks. For Cartesian data, the encoded readout dimension and field of view include the full echo and oversampling. The encoding limits are the minimum and maximum counters reached, using the sequence-defined k-space centre line and partition as the centre. Matrix size and FOV values not specified by the sequence are retained from the client's encoding space at the same index |
| `sequenceParameters` | Optional | Replaced with TR, TE, TI and flip angles defined by the main sequence (the last file of the chain). For parameters absent from that sequence, the proxy considers the whole chain, using pypulseqpp's `test_report_dict` for otherwise unspecified TR and TE and the distinct values from `rf_flip_angles` for otherwise unspecified flip angles |

The proxy rejects a header before reading acquisitions if it does not
conform to the ISMRMRD schema or if the design identifier does not resolve
to a stored design for the scan.

(viewer-message)=
### Viewer message

With `--viewer-port`, the proxy sends each image stored at `--dicom-receiver`
to the viewer on the receiver's host as an `AVR1` message: the four bytes
`AVR1`, three -1 and the file length as a big-endian int32, then the file.

(dicom-attributes)=
### DICOM attributes

The client can supply DICOM attributes without a dedicated MRD header
element through `userParameterString` entries named `dicom:<attribute>`.
The DICOM builder reads them with the rest of the header and uses them as
defaults for every image of the series. Entries whose values refer to
image-specific quantities are resolved separately for each image. Image
meta attributes take precedence over both mechanisms. Supported attribute
names are:

| Form | Example | Resolved by |
| --- | --- | --- |
| A keyword of the DICOM standard | `dicom:ImagedNucleus` = `23Na` | pydicom's dictionary |
| An explicit tag and value representation | `dicom:(0011,1011)FL` = `{location}` | Itself; a private group's creator is one more entry, `dicom:(0011,0010)LO` |
| A keyword of a private dictionary | `dicom:PulseSequenceLabel` = `pulserver` | The file `dicom:dictionary` names, in MATLAB's format, one `(gggg,eeee) VR Keyword VM` line per attribute |

A value separates multiple values with `\` and may name, in braces, a quantity
of the image it is written into; `{{` and `}}` are literal braces:

| Name | Value |
| --- | --- |
| `slice_location` | The image centre along the plane normal, in mm: the `SliceLocation` written by default |
| `location` | The image centre's coordinate on the patient axis the normal lies closest to, in mm, positive towards right, anterior or superior; an oblique plane is located on that axis too |
| `location_letter` | The side `location` lies on: `R` or `L`, `A` or `P`, `S` or `I` |
| `instance_number`, `series_number` | The image's `InstanceNumber` and `SeriesNumber` |
| `instance_number+N`, `instance_number-N`, `series_number+N`, `series_number-N` | Either number plus or minus the integer `N`, as in `{instance_number+1000}` |

An attribute that cannot be resolved to a DICOM tag because the dictionary
is unavailable is logged and omitted. `pulserver replay --dicom-dictionary`
can specify a replacement dictionary when replaying a series.

## Acquisitions

The proxy matches acquisition messages to readouts in execution order.
The client must send precisely the readouts of the sequence chain,
including dummy-scan, noise-scan and navigator readouts.

| Field | Client | Proxy |
| --- | --- | --- |
| `number_of_samples` | The sample count of the readout's ADC event | Checked |
| `active_channels`, data | Samples demodulated using each ADC event's frequency and phase offsets | Applies the phase corresponding to the field-of-view displacement along the gradient trajectory and the phase for reconstruction-grid centring (below). ADC phase modulation stored in the Pulseq file is not applied |
| `scan_counter` | 0 on every acquisition, or increasing by one from any start | Checked |
| `flags` | None, or `LAST_IN_MEASUREMENT` on the last acquisition | Replaced |
| `idx`, `sample_time_us`, `encoding_space_ref` | Any value | Replaced |
| `center_sample` | Any value | Replaced, except on a readout whose k-space location does not change |
| `trajectory_dimensions`, `traj` | Any value | Replaced on a readout whose k-space location changes, in 1/m along the sequence's gradient axes |
| `position` | The prescribed field-of-view centre, in mm from isocentre | Moved along `slice_dir` to the centre of the readout's slice, for a stack of 2D slices whose sequence defines `SlicePositions`, and by half a voxel along each axis of even matrix size (below); an image takes it from its reference acquisition |
| `measurement_uid`, `read_dir`, `phase_dir`, `slice_dir`, `patient_table_position`, `acquisition_time_stamp`, `physiology_time_stamp`, `user_int`, `user_float` | The scanner's values, as MRD defines them | Passed on unchanged; an image takes them from its reference acquisition |

The target reconstruction grid is centred on the prescribed field of view.
The voxel centres on an axis of `n` voxels lie at
`(i - (n - 1) / 2)` voxel widths relative to the prescribed centre.
An FFT places the centre at index `n // 2`, which is half a voxel beyond
the prescribed centre for an even matrix size. To account for this, the
proxy translates each acquisition's `position` by `FOV / (2 n)` along
each even-sized axis of its encoding space's matrix and applies the
corresponding field-of-view shift as a phase modulation of the acquired
samples. In MRD, `position` locates voxel `n // 2`, which then lies
half a voxel beyond the prescribed centre. The image content is shifted
consistently with this geometry.

The proxy rejects a series and stops reconstruction if any of the following
conditions holds: an acquisition has an incorrect sample count; scan
counters skip or repeat a value; an acquisition other than the last is
flagged `LAST_IN_MEASUREMENT`; the number of acquisitions differs from
the number of executed readouts; or the stream ends without a `CLOSE`
or a final acquisition flagged `LAST_IN_MEASUREMENT`.

## See also

* {doc}`../user-guide/running`: starting the proxy.
* {doc}`../explanations/raw-data`: MRD enrichment.
* {doc}`../explanations/reconstruction-session`: the messages, workers and forwarding.
* {doc}`../explanations/architecture`: the design store and the identifier of a design.
* {class}`~pulserver.proxy.ReconProxy`: the proxy.
