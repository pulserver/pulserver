# Test coverage of the explained behaviour

This page links the behaviour described in the explanations to the implementing code and the tests that verify it. `tests/test_docs.py` checks that every cited test exists.

## Scan pipeline and design store

:::{container} capabilities

- **Execution of design calls in independent processes or through a warm server.**

  Code: `pulserver design`, {doc}`pulserver.host <../api/host>`. Tests: *a forwarded call replies as the call answered in its own process*; *a crashing plugin fails only its call* (`test_design_server.py`).
- **Warm-server caching of design replies, slew rates and RF pulses.**

  Code: `pulserver.host._memo`. Tests: *a kept validation is replied without evaluating again*; *generate starts at the slew rate another call validated* (`test_design_memo.py`).
- **SHA-256 identification of a generated design from its dependencies.**

  Code: `design_identity`. Tests: *one resolved protocol is one design*; *an edited plugin is another design of the same protocol* (`test_design_service.py`).
- **Identification of imported designs from their sequence files, prescription and packages.**

  Code: `pulserver design import`. Tests: *importing the same files at the same prescription is one design*; *an import under another package version or package file is another design* (`test_design_service.py`).
- **Design identifier encoded in the MRD header.**

  Code: {func}`~pulserver.host.design_id`. Tests: *a design identifier is three integers a float32 holds exactly*; *a design identifier holding another identity is refused* (`test_design_service.py`).
- **Atomic storage of immutable designs.**

  Code: {doc}`pulserver.host <../api/host>`. Tests: *a design being written is invisible until it is whole*; *two processes designing one protocol at once store it once* (`test_design_service.py`).
- **One stored design per scan; pruning of entire scans in least-recently-used order.**

  Code: {class}`~pulserver.host.DesignStore`, {func}`~pulserver.host.prune`. Tests: *a design committed to a scan replaces the scan's previous design*; *pruning removes the scans unused for longest first* (`test_design_service.py`).
- **Transmission of designs to a remote proxy with verification of every received file.**

  Code: {class}`~pulserver.proxy.DesignIntake`. Tests: *a generation pushes the design it replies*; *the intake refuses a tampered bundle with the reason* (`test_design_push.py`).
- **Caching of recently used designs by the reconstruction proxy.**

  Code: `DesignCache`. Tests: *the least recently read design is read again when next named*; *a series naming no stored design is refused* (`test_proxy.py`).
- **Logging of design calls, reconstruction and spawned process output.**

  Code: {doc}`pulserver.host <../api/host>`. Tests: *a call naming a log file appends its outcome there* (`test_design_server.py`); *a logfile collects log output warnings and spawned children* (`test_logs.py`).

:::

## Protocol resolution

:::{container} capabilities

- **Protocol listing with time values in integer microseconds and presets as negative codes.**

  Code: `pulserver design list`, {doc}`pulserver.protocol <../api/protocol>`. Tests: *every listed line matches the interpreter grammar* (`test_wire.py`); *a time is listed in integer microseconds* (`test_resolution.py`).
- **Initialization of omitted protocol entries to their default values.**

  Code: {meth}`~pulserver.design.SequencePlugin.validate`. Test: *an entry's default is the protocol's initial value* (`test_resolution.py`).
- **Return of the resolved protocol.**

  Code: {meth}`~pulserver.design.SequencePlugin.evaluate`, {class}`~pulserver.design.Evaluation`. Tests: *a minimum request resolves to the designed value* (`test_resolution.py`); *a valid reply carries the protocol duration and note of the evaluation* (`test_sequence_plugin.py`).
- **Rejection of an infeasible protocol with the sequence function's error message.**

  Code: {meth}`~pulserver.design.SequencePlugin.validate`. Tests: *an infeasible protocol is invalid with the design error as info*; *a request for an undeclared entry is invalid and names it* (`test_resolution.py`).
- **Idempotence of protocol resolution.**

  Code: {class}`~pulserver.design.Protocol`. Tests: *resolving a resolved protocol changes nothing*; *a resolved protocol survives cv storage* (`test_resolution.py`).
- **Centralized conversion between wire units and SI sequence-function arguments.**

  Code: {meth}`~pulserver.design.Protocol.from_wire`, {meth}`~pulserver.design.Protocol.to_wire`. Tests: *a protocol holds the values in the units of the application arguments*; *a protocol converts back to the wire values it was made from* (`test_protocol.py`).
- **Preservation of the field-of-view offset and rotation throughout protocol resolution.**

  Code: {doc}`pulserver.protocol <../api/protocol>`. Tests: *the prescription travels through resolution unchanged*; *a sequence plugin may not bind a prescription entry* (`test_resolution.py`).
- **Signal averaging repeats the main sequence but not its prescans.**

  Code: {class}`~pulserver.design.SequencePlugin`. Tests: *a plugin lists averages only when it declares them*; *the averages repeat the main sequence and not its prescans* (`test_sequence_plugin.py`).
- **RF layout of one TR returned on request.**

  Code: {class}`~pulserver.design.RfLayout`. Tests: *a gre layout is one excitation and lists one definition whatever the matrix*; *a validated amplitude times the listed peak is the peak the instance plays* (`test_rf_layout.py`).
- **Gradient layout for the heating calculation returned on request.**

  Code: {class}`~pulserver.design.GradLayout`, `heaviest_repetitions`. Tests: *the gradient layout is sent only when asked*; *the gradient layout round trips its corner points copies and periods* (`test_grad_layout.py`).
- **TR padding availability returned on request.**

  Code: `format_tr_padding`, `pulserver.host._padding`. Tests: *the padding block is sent only when asked*; *a shipped plugin pads its tr only where a closing delay absorbs it* (`test_tr_padding.py`).
- **Specification of prescan periods that the scanner can extend.**

  Code: `DesignPeriod`, `design_period`. Tests: *the padding block states the periods a scanner may lengthen* (`test_tr_padding.py`); *a field pair period asked back lengthens the pair and the scan and not the tr* (`test_zoo_evaluation.py`).
- **Evaluation of shipped plugins using a limited number of repetitions, independent of prescription size.**

  Code: `src/pulserver/_zoo/sequences/`. Tests: *a zoo evaluation designs a few trs however large the prescription*; *an evaluation states the values and the scan time of the design* (`test_zoo_evaluation.py`).
- **Agreement between shipped plugin evaluations and their generated designs.**

  Code: `src/pulserver/_zoo/_evaluation.py`, `src/pulserver/_zoo/_fse.py`. Tests: *an evaluation states what its design plays within the tolerance*; *a proxy marked off states what its design plays within the tolerance* (`test_zoo_proxy_accuracy.py`).

:::


## Safety checks

:::{container} capabilities

- **Checks of all files in a `NextSequence` chain; no design is stored on a violation.**

  Code: {func}`~pulserver.ir.check_limits`, called by the design calls. Tests: *a design beyond the scanner limits is refused and stores nothing*; *an import beyond the scanner limits is refused* (`test_design_service.py`).
- **Application of the prescription rotation, excluding blocks labelled `NOROT`.**

  Code: `check(rotation=...)`. Tests: *a gradient within the limit on each logical axis can exceed it on a physical one*; *a block labelled NOROT is checked as it plays unrotated* (`test_ir_checks.py`).
- **Sequence design under per-logical-axis limits and checks against per-physical-axis limits.**

  Code: `design_max_grad`, `design_max_slew` in the call's limits. Test: *an oblique design is held under the design limits and checked against the scanner's* (`test_design_service.py`).
- **Use and recording of gradient amplitude and peak B1 design limits reduced by the scanner for heating or SAR.**

  Code: `design_max_grad`, `design_max_b1`; the `DesignMaxGrad` and `DesignMaxB1` definitions. Tests: *a request is validated and designed under a lowered design peak b1*; *every file records the gradient amplitude and peak b1 it was designed under* (`test_design_service.py`).
- **Sequence redesign at a lower slew rate after a PNS limit violation.**

  Code: `pulserver.host._slew`, {attr}`~pulserver.design.SequencePlugin.strict_limits`, the `DesignMaxSlew` and `StrictLimits` definitions. Tests: *a design past the nerve limit is designed again at a lower slew rate*; *a nerve response set by a gradient below the slew rates tried is lowered to it*; *a request whose representative sequence turned past the amplitude limit is invalid*; *a strict plugin is refused as designed and says so in its files* (`test_slew_derate.py`).
- **Design constraints and checks for arbitrary rotations during prospective motion correction.**

  Code: `design_max_grad_any_rotation`, `design_max_slew_any_rotation`, `pmc_enable`; `CheckLimits.follows_poses`. Tests: *a navigated scan at a site following poses is designed for every rotation*; *a sequence setting EnablePmc unannounced is refused where poses could turn it* (`test_any_rotation.py`).
- **Resampling of RF and arbitrary gradient waveforms onto scanner rasters, with rejection of incompatible timing.**

  Code: `off_raster_problems` and `_resample` in `src/pulserver/ir/_source.py`. Tests: *a file raster converts only as an integer multiple of the scanner's* (`test_ir.py`); *an rf pulse given at time points keeps its corners on the system raster* (`test_ir_rasters.py`).
- **Timing checks for gradient continuity, dead times and ringdown.**

  Code: `pypulseqpp.check_timing`. Test: *a dead time the file does not leave is a timing problem* (`test_ir.py`).
- **Gradient amplitude and slew-rate checks on physical axes.**

  Code: `pypulseqpp.safety.check_max_grad`, `check_max_slew`. Test: *limits without check limits check timing and gradients only* (`test_limits.py`).
- **Rejection of RF pulses exceeding the peak B1 limit `max_b1`.**

  Code: `_peak_b1` in {func}`~pulserver.ir.check_limits`. Test: *an RF pulse peaking above the coil's B1 limit is refused* (`test_ir_checks.py`).
- **Rejection of readouts separated by less than `adc_gap_us`, and of blocks containing both RF and ADC events.**

  Code: `CheckLimits(adc_gap=...)`. Tests: *readouts closer than the receiver restarts are refused*; *a block playing an RF pulse and an ADC is refused* (`test_ir_checks.py`).
- **Rejection of arbitrary gradient waveforms exceeding the waveform memory capacity.**

  Code: `CheckLimits(wave_memory=...)`. Test: *an arbitrary gradient longer than the waveform memory is refused* (`test_ir_checks.py`).
- **PNS estimation and checks using the scanner's nerve model (chronaxie or SAFE).**

  Code: `CheckLimits(pns=..., pns_limit=...)`, `pypulseqpp.safety.check_pns`. Test: *PNS is refused from the fraction of threshold the limits allow* (`test_ir_checks.py`).
- **Rejection of gradient trains exceeding the amplitude limits in forbidden mechanical-resonance bands.**

  Code: `CheckLimits(bands=...)`, `pypulseqpp.safety.check_mech_resonance`; thresholds in {doc}`../technical-reference/ir-cache`. Tests: *a gradient train in a forbidden band is refused on the axis it plays*; *a band stating no amplitude is held to 8 mt per m* (`test_ir_checks.py`).
- **Sound pressure checks for the loudest repetition: 140 dB peak and 99 dB(A) average (IEC 60601-2-33).**

  Code: `CheckLimits(acoustic=...)`, `spl_levels`, `SplLevels`. Tests: *a repetition too loud on the physical axis it plays on is refused*; *the levels the cache carries are those the check holds to its limits* (`test_ir_checks.py`).
- **Storage of SAR ratios computed from the pTx VOPs in the IR cache for the vendor's SAR routine.**

  Code: `sar_ratios`, `SarRatio`. Tests: *a repetition's SAR is measured against the same repetition of reference pulses*; *the checks apply no SAR limit* (`test_ir_checks.py`).
- **Rejection of VOP files with a mismatched transmit configuration.**

  Code: `CheckLimits(vop_coil=...)`. Tests: *the VOP file must name the transmit configuration the scanner reports* (`test_ir_checks.py`); *a design is made under the VOPs of the exam's transmit coil* (`test_console.py`).
- **Storage of the request for SAR burst limits in the IR cache.**

  Code: `EnableSarBurstMode` definition. Test: *a scan asking for SAR burst limits says so in its cache* (`test_ir_repetition.py`).
- **Inclusion of the scanner limits and VOP file contents in the design identity.**

  Code: `design_identity`. Test: *a design is one of the VOP file contents its SAR ratios came from* (`test_design_service.py`).

:::


## PulSeg representation

:::{container} capabilities

- **Conversion of a text or binary Pulseq chain into an IR cache.**

  Code: {func}`~pulserver.ir.convert`. Tests: *a converted cache reads back as the sequence it came from*; *the scanner plays every block as its file designs it* (`test_ir.py`).
- **Segmentation within the repetition reported by pypulseqpp.**

  Code: `src/cpp/ir/structure.cpp`. Tests: *the ir segments the repetition pypulseqpp finds*; *a hyper tr declared as pypulseqpp writes it is the repeating unit* (`test_ir_repetition.py`).
- **Placement of segment boundaries near zero gradient amplitude between readouts and subsequent RF pulses.**

  Code: {class}`~pulserver.ir.Grouping`. Tests: *the default grouping is what a conversion does unasked*; *a grouping moves the boundaries and not the gradient* (`test_ir_grouping.py`).
- **Conversion of sections delimited by `PACK_START` and `PACK_END` into single segment instances.**

  Code: `src/cpp/ir/structure.cpp`, `pypulseqpp.Sequence.pack_sections`. Tests: *a packed section keeps the join before each excitation inside one segment*; *contiguous packed sections are cut exactly where one ends and the next starts* (`test_ir_segments.py`).
- **Preservation of sequence timing under the sequencer constraints or rejection of the conversion.**

  Code: {class}`~pulserver.ir.SequencerTiming`, {func}`~pulserver.ir.convert`. Tests: *a long delay is a wait of its own that gives the gap back exactly*; *back to back segments are refused naming the segment and what ends it* (`test_played_time.py`).
- **Conversion under the grouping and numeric formats specified by the vendor file.**

  Code: {func}`~pulserver.ir.read_vendor`, `ir_vendor_file`. Tests: *a design is converted under the vendor file its limits name*; *an unreadable vendor file is refused and stores nothing* (`test_design_service.py`).
- **Distinct segment variants for repetitions with different pulses, timing or gradient shapes.**

  Code: `src/cpp/ir/`. Tests: *repetitions that play different pulses each play their own*; *repetitions whose gradients differ in timing each play their own* (`test_ir_segments.py`).
- **Waveform streaming through memory and extension of a requested *Minimum* TR to accommodate loading.**

  Code: {class}`~pulserver.ir.WaveBudget`, `generate` in `pulserver.host._service`. Tests: *waves that do not fit at once stream through a ring of slots per position*; *an instance that cannot load while the one before it plays is refused* (`test_ir_waves.py`).
- **Assignment of triggers, digital outputs and the `NOROT` exemption to each block from labels.**

  Code: `src/cpp/ir/`. Tests: *the scan waits for a cardiac trigger without driving an output*; *the scan pulses each output and leaves norot blocks unrotated* (`test_ir_playout.py`).
- **Application of the field-of-view offset solely through RF and ADC frequency and phase offsets.**

  Code: `prescribe`. Tests: *a prescribed offset moves every readout of a file by one frequency*; *a prescribed slice offset moves every excitation by one frequency* (`test_ir.py`).
- **Storage of each subsequence's sound pressure levels and SAR ratios in the IR cache.**

  Code: {func}`~pulserver.ir.convert`. Tests: *each file of a chain carries its sound pressure levels into the cache*; *each file of a chain carries its sar ratios into the cache* (`test_ir.py`).
- **C89 IR cache reader linked by the interpreter.**

  Code: `src/c/`, {func}`~pulserver.ir.played_blocks`. Tests: *a vendor cache written here loads in the scanner reader*; *a reader built for another vendor refuses the cache* (`test_ir.py`).

:::


## MRD enrichment

:::{container} capabilities

- **Encoding counters derived from the active Pulseq labels at each readout.**

  Code: {class}`~pulserver.proxy.SequenceTable`. Tests: *counters are the labels each readout sees* (`test_enrich.py`); *labels are the values in force at each readout* (`test_mrd_sequence.py`).
- **MRD first-in, last-in and navigator acquisition flags.**

  Code: {class}`~pulserver.proxy.SequenceTable`. Tests: *a slice closes once per echo*; *only the last readout of a chain ends the measurement* (`test_enrich.py`).
- **Encoding spaces describing the full-echo readout, individual slices in 2D acquisitions and separate navigators.**

  Code: {doc}`pulserver.proxy <../api/proxy>`. Tests: *the header describes each encoding space*; *the encoded readout is the full echo with its oversampling* (`test_enrich.py`).
- **Encoding limits centred on the sequence's k-space centre.**

  Code: {doc}`pulserver.proxy <../api/proxy>`. Tests: *the limits centre is the centre line the sequence defines*; *the limits centre is the middle of the lines when the sequence defines none* (`test_enrich.py`).
- **Echo sample index of each readout derived from the design's k-space centre.**

  Code: {class}`~pulserver.proxy.SequenceTable`. Tests: *the echo index is the design centre sample*; *reversed lines meet the echo at the mirrored sample* (`test_mrd_sequence.py`).
- **Explicit trajectories only for non-Cartesian and ramp-sampled readouts.**

  Code: `Sequence.adc_kspace` (pypulseqpp). Tests: *a non cartesian readout carries its absolute k*; *a ramp sampled cartesian readout carries its k as one axis* (`test_enrich.py`).
- **Incremental k-space integration over runs of readouts, with bounded memory rather than allocation for the full scan.**

  Code: {class}`~pulserver.proxy.SequenceTable`. Tests: *k integrated a run at a time is k integrated from the first block*; *a spin echo train keeps the k its refocusing pulses reverse* (`test_mrd_sequence.py`).
- **Residual field-of-view phase correction beyond the scanner's frequency and phase offsets.**

  Code: {doc}`pulserver.proxy <../api/proxy>`. Tests: *a curving readout carries the phase its receiver cannot apply*; *a steady readout needs no curve* (`test_enrich.py`).
- **Reconstruction grid centred on the field of view.**

  Code: `SequenceTable.grid_offset_m`. Tests: *the reconstruction grid is centred half a voxel from an fft one* (`test_enrich.py`); *a point off the centre reconstructs where it was acquired* (`test_proxy.py`).
- **MRD header entries for TR, TE, TI and flip angles, obtained from sequence definitions or derived from the sequence when omitted.**

  Code: {doc}`pulserver.mrd <../api/mrd>`. Tests: *te and tr a sequence does not define are the ones pypulseqpp measures*; *the header lists every flip angle the sequence plays* (`test_mrd_sequence.py`, `test_enrich.py`).
- **Rejection of acquisition streams that do not match the design.**

  Code: {doc}`pulserver.proxy <../api/proxy>`. Tests: *a gap in the scan counters stops the series unreconstructed* (`test_proxy.py`); *an acquisition shorter than its row is refused* (`test_enrich.py`).

:::


## Reconstruction session

:::{container} capabilities

- **One series per connection; image transmission before closure.**

  Code: {class}`~pulserver.proxy.ReconProxy`. Tests: *a series returns images then closes*; *a connection that sends nothing is not a failed series* (`test_proxy.py`).
- **Selection of the reconstruction plugin from the configuration name or file path.**

  Code: {class}`~pulserver.proxy.ReconProxy`. Tests: *the proxy resolves a plugin file path to its stem*; *a series opening with its header names no reconstruction and is refused* (`test_proxy.py`).
- **Lookup of designs in the design store, including designs received through the proxy's intake.**

  Code: `DesignCache`, {class}`~pulserver.proxy.DesignIntake`. Tests: *a design pushed to the intake is reconstructed from its store*; *a series naming no stored design is refused* (`test_proxy.py`).
- **Rejection of malformed streams with an error message for display on the console.**

  Code: {class}`~pulserver.proxy.ReconProxy`. Tests: *a series carrying no header or two is refused*; *a series that ends before its last readout is refused* (`test_proxy.py`).
- **No images returned if a stream ends without `CLOSE`.**

  Code: {class}`~pulserver.proxy.ReconProxy`. Test: *a scan stopped after its last readout exports nothing* (`test_proxy.py`).
- **Separate worker process for each reconstructed series.**

  Code: {class}`~pulserver.proxy.ReconProxy`. Tests: *the spare worker is replaced after each series*; *the proxy process does not import the reconstruction engine* (`test_proxy.py`).
- **Concurrency limited by reconstruction slots and memory; additional series queued on disk.**

  Code: `--slots`, `--gpu-slots`, `--queue`. Tests: *a series with every slot busy is held on disk until one frees*; *a series arriving while memory is short is held on disk until a series finishes* (`test_proxy.py`).
- **Reconstruction timeout enforcement and notification of the client.**

  Code: `--recon-timeout`. Test: *a reconstruction past the recon timeout is stopped and reported* (`test_proxy.py`).
- **Image output in MRD or DICOM format.**

  Code: `--dicom`. Tests: *images come back as dicom when asked*; *forwarded images come back as dicom when asked* (`test_proxy.py`).
- **Forwarding of enriched series to a reconstruction server.**

  Code: `--forward`, {class}`~pulserver.proxy.ReconServer`. Tests: *a forwarded series returns the image a local worker returns*; *a forwarded series names its reconstruction in a config file message* (`test_proxy.py`).
- **Shared exam cache for series of a single exam.**

  Code: `--exams`. Tests: *the series of one exam share its exam cache*; *a closed proxy leaves the exam root for the proxies still running* (`test_proxy.py`).
- **Publication of estimated motion-correction poses to the scan during acquisition.**

  Code: `pulserver.proxy._motion`. Tests: *a motion corrected series publishes its poses to the scan*; *a series not corrected for motion writes no pose file* (`test_proxy.py`).
- **Storage of enriched series for reproducible offline reconstruction.**

  Code: `--save-data`. Tests: *a kept series runs offline and gives the image the proxy returned*; *a kept series given its design is not enriched twice* (`test_proxy.py`).
- **Retention of images after client disconnection or transmission to a DICOM receiver.**

  Code: `--idle-timeout`, `--dicom-receiver`. Tests: *images whose client has gone reach it when it returns*; *the images of a series whose client has gone reach the dicom receiver* (`test_proxy.py`).

:::


## Reconstruction units and calibration context

:::{container} capabilities

- **Execution of plugin gadgets on each readout before buffering.**

  Code: {class}`~pulserver.recon.Gadget`. Tests: *gadgets run before a readout is buffered* (`test_units.py`); *the completed echo is symmetric about the sample at its echo* (`test_gadgets.py`).
- **Grouping of readouts into reconstruction units by branch, encoding space and image counters.**

  Code: {class}`~pulserver.recon.ReconPlugin`. Tests: *an image counter separates units unless it is an axis of the unit*; *interleaved slices each close at their own flag with their own readouts* (`test_units.py`).
- **Reconstruction unit closure once its closing flag is received at every position along the unit axes.**

  Code: `triggers` of {class}`~pulserver.recon.ReconPlugin`. Test: *a unit waits for its flag at every position along its axes* (`test_units.py`).
- **Placement of each readout in k-space according to its encoding counters; calibration readouts in `ref`.**

  Code: {class}`~pulserver.recon.ReconBuffer`. Tests: *each acquisition lands where its own counters say*; *a partial fourier scan keeps its lines where the centre puts them* (`test_buffers.py`).
- **Buffering of open reconstruction units rather than the entire series.**

  Code: {class}`~pulserver.recon.ReconData`. Test: *the bytes held stay those of one frame over a hundred frames* (`test_units.py`).
- **Reconstruction of closed units in a worker thread during acquisition, with output in closure order.**

  Code: `recon_in_worker` of {class}`~pulserver.recon.ReconPlugin`. Tests: *units reconstructed in a worker give the outputs of the stream in its order*; *an exception raised by a unit in the worker reaches the stream* (`test_units.py`).
- **Image geometry derived from the acquisition nearest the k-space centre.**

  Code: {class}`~pulserver.recon.ReconResult`. Tests: *the position and physiology are those of the acquisition nearest the k space centre*; *the ratios between the images of a series survive to the mrd images and the dicom pixels* (`test_images.py`).
- **Prewhitening of incoming readouts using noise acquisitions from the series or the exam's noise covariance.**

  Code: {class}`~pulserver.recon.Prewhiten`. Test: *noise readouts whiten the imaging readouts* (`test_prewhiten.py`).
- **Coil compression on readout arrival (one basis per stream) or unit closure (one basis per slice).**

  Code: {class}`~pulserver.recon.CompressChannels`, {class}`~pulserver.recon.CoilCompression`. Tests: *virtual channels are uncorrelated and carry the leading eigenvalues*; *compressed data and maps reconstruct the uncompressed image* (`test_coil_compression.py`).
- **Coil sensitivity maps from the reconstruction unit, series or exam, resampled onto the unit's grid.**

  Code: {func}`~pulserver.recon.coil_maps`, `CoilSensitivities`. Tests: *a later unit without calibration readouts is given the maps of its slice*; *maps that differ in a field are refused naming it with both values* (`test_calibration.py`).
- **Shared exam cache across series of a single exam.**

  Code: {class}`~pulserver.recon.ExamCache`. Test: *a value one cache stores is read by the next on its directory* (`test_app.py`).
- **Shipped `pics` plugin with prewhitening, coil compression, partial Fourier and asymmetric echo support.**

  Code: `src/pulserver/_zoo/recon/pics.py`. Tests: *every other phase encode and the centre reconstruct to the image of all lines*; *a partial fourier image is closer to the full one than the solve of its lines alone* (`test_pics.py`).
- **Fermi filtering, gradient nonlinearity correction and N4 receive-field correction in the shipped reconstructions.**

  Code: {class}`~pulserver.recon.Corrections`, `fermi_filtered`, `gradient_unwarped`, `IntensityCorrection`. Tests: *each correction is made unless the header turns it off*; *the corrections run in order fermi then unwarp then n4 and each says so* (`test_pics.py`).
- **Reuse of calibration data computed once per series.**

  Code: {meth}`~pulserver.recon.ReconContext.memoized`. Tests: *a value is computed once for its key and reused after* (`test_memo.py`); *the maps density and eigenvalue of a slice are computed once for all its repetitions* (`test_pics_noncart.py`).
- **Volumetric reconstruction of non-Cartesian stacks.**

  Code: `PicsNoncartRecon` in `src/pulserver/recon/handlers/pics_noncart.py`. Tests: *a stack of segments is one solve its partitions the kz encodes of its shots*; *the image of a stack of blades is the object it samples partition by partition* (`test_pics_noncart.py`).
- **Host-resident data with GPU-accelerated encoding.**

  Code: `pics_image` in `src/pulserver/recon/handlers/pics.py`. Test: *the solve on host k space is bartorchs pics with the image on the host* (`test_pics.py`).
- **Offline execution of an unmodified reconstruction plugin on a saved series.**

  Code: `python -m pulserver.recon`. Test: *plugin runs unchanged offline* (`test_app.py`).

:::


## Virtual scanner model

:::{container} capabilities

- **IR execution through the same C library used by the interpreter.**

  Code: {func}`~pulserver.ir.playout`. Tests: *the played trajectory is the one each file designs turned as it is checked*; *the prescription turns a block after its own rotation unless it is labelled norot* (`test_virtual.py`).
- **Acquisition simulation along the executed trajectory.**

  Code: {func}`~pulserver.virtual.simulate`. Tests: *the enrichment states the trajectory the scanner plays*; *a virtual scan reconstructs the phantom where it is prescribed* (`test_virtual.py`).
- **Extended-phase-graph simulation for each tissue class, with NUFFT encoding.**

  Code: `FourierPlayer`. Tests: *the fourier engine acquires what a bloch simulation does of a phantom filling its slices*; *the fourier engine acquires what a bloch simulation does of an unspoiled steady state* (`test_virtual_fourier.py`).
- **Bloch simulation of individual RF pulse waveforms.**

  Code: `FourierPlayer`. Tests: *a pulse played without a gradient selects by frequency*; *a spectral spatial pulse selects by frequency and by position along its slab* (`test_virtual_fourier.py`).
- **Placement of the phantom at the prescribed position, with end-to-end testing of field-of-view offsets.**

  Code: {class}`~pulserver.virtual.Phantom`. Tests: *an object posed as prescribed is acquired as at the isocentre* (`test_virtual.py`).
- **Chemical shift and off-resonance modelling at the specified magnetic field strength.**

  Code: `Tissue`. Tests: *fat precesses at its chemical shift at the field of the magnet*; *off resonance accrues from the excitation and refocuses at the echo* (`test_virtual.py`).
- **Receive sensitivity models from the body coil, BART head arrays or simulated field maps.**

  Code: {obj}`~pulserver.virtual.COILS`. Tests: *the body coil is one channel of unit sensitivity each way*; *receive sensitivities have a root sum of squares of one at the isocentre* (`test_virtual_coils.py`).
- **BrainWeb head acquisition simulation with field-dependent in vivo relaxation parameters.**

  Code: {class}`~pulserver.virtual.Phantom`. Tests: *brain t1 follows rooney s fits and csf s holds at 4 3 s*; *brain t2 matches cox and gowland at the fields they measured* (`test_virtual_brainweb.py`).
- **Simulation of diffusion, rigid motion and gradient impulse response.**

  Code: {class}`~pulserver.virtual.RigidMotion`, {class}`~pulserver.virtual.Girf`. Tests: *a diffusing tissue loses exp minus b d of its echo to the lobes*; *a subject held in a pose acquires what a phantom placed in it does* (`test_virtual_fourier.py`).
- **Real-time scan playback with gradient sound.**

  Code: {class}`~pulserver.virtual.Scan`. Tests: *a scan played at a speed yields each span once its clock passes it*; *the spans of a scan sound as its design sounds* (`test_virtual_clock.py`).
- **Virtual scanner console using the same design calls as a physical scanner.**

  Code: `pulserver.virtual` console. Tests: *a console makes only the design calls*; *a scan streams its clock and returns the reconstruction as dicom* (`test_console.py`).
- **Export of the IR cache to Pulseq 1.5.1 for use with external Bloch simulators.**

  Code: `pulserver.virtual` export. Test: *every shipped sequence exports the trajectory its cache plays* (`test_virtual_export.py`).

:::
