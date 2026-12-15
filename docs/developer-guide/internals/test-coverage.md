# Test coverage of the explained behaviour

The behaviour each explanation page describes, with the code that implements it and the tests that hold it. `tests/test_docs.py` checks that every cited test exists.

## Scan pipeline and design store

:::{container} capabilities

- **Answers design calls, one process per call or through a warm server.**

  Code: `pulserver design`, {doc}`pulserver.host <../../api/host>`. Tests: *a forwarded call replies as the call answered in its own process*; *a crashing plugin fails only its call* (`test_design_server.py`).
- **A warm server reuses earlier replies, slew rates and pulses.**

  Code: `pulserver.host._memo`. Tests: *a kept validation is replied without evaluating again*; *generate starts at the slew rate another call validated* (`test_design_memo.py`).
- **Identifies a design by the SHA-256 of everything it depends on.**

  Code: `design_identity`. Tests: *one resolved protocol is one design*; *an edited plugin is another design of the same protocol* (`test_design_service.py`).
- **Identifies an imported chain by its files, prescription and packages.**

  Code: `pulserver design import`. Tests: *importing the same files at the same prescription is one design*; *an import under another package version or package file is another design* (`test_design_service.py`).
- **Gives each design a short identifier that the MRD header carries.**

  Code: {func}`~pulserver.host.design_id`. Tests: *a design identifier is three integers a float32 holds exactly*; *a design identifier holding another identity is refused* (`test_design_service.py`).
- **Writes a design whole, once, and never modifies it.**

  Code: {doc}`pulserver.host <../../api/host>`. Tests: *a design being written is invisible until it is whole*; *two processes designing one protocol at once store it once* (`test_design_service.py`).
- **Keeps one design per scan and prunes whole scans, least recently used first.**

  Code: {class}`~pulserver.host.DesignStore`, {func}`~pulserver.host.prune`. Tests: *a design committed to a scan replaces the scan's previous design*; *pruning removes the scans unused for longest first* (`test_design_service.py`).
- **Pushes each design to a remote proxy, which verifies every file.**

  Code: {class}`~pulserver.proxy.DesignIntake`. Tests: *a generation pushes the design it replies*; *the intake refuses a tampered bundle with the reason* (`test_design_push.py`).
- **Reads each design once on the reconstruction side and keeps the most recent.**

  Code: `DesignCache`. Tests: *the least recently read design is read again when next named*; *a series naming no stored design is refused* (`test_proxy.py`).
- **Logs each call and reconstruction, with the output of spawned processes.**

  Code: {doc}`pulserver.host <../../api/host>`. Tests: *a call naming a log file appends its outcome there* (`test_design_server.py`); *a logfile collects log output warnings and spawned children* (`test_logs.py`).

:::

## Protocol resolution

:::{container} capabilities

- **Lists the protocol a plugin declares: times in integer microseconds, presets as negative codes.**

  Code: `pulserver design list`, {doc}`pulserver.protocol <../api/protocol>`. Tests: *every listed line matches the interpreter grammar* (`test_wire.py`); *a time is listed in integer microseconds* (`test_resolution.py`).
- **Fills omitted entries with their initial values.**

  Code: {meth}`~pulserver.design.SequencePlugin.validate`. Test: *an entry's default is the protocol's initial value in place of the app's* (`test_resolution.py`).
- **Replies with the values the design achieves.**

  Code: {meth}`~pulserver.design.SequencePlugin.evaluate`, {class}`~pulserver.design.Evaluation`. Tests: *a minimum request resolves to the designed value* (`test_resolution.py`); *a valid reply carries the protocol duration and note of the evaluation* (`test_sequence_plugin.py`).
- **Refuses an infeasible request with the sequence function's message.**

  Code: {meth}`~pulserver.design.SequencePlugin.validate`. Tests: *an infeasible protocol is invalid with the design error as info*; *a request for an undeclared entry is invalid and names it* (`test_resolution.py`).
- **Resolves a resolved protocol to itself.**

  Code: {class}`~pulserver.design.Protocol`. Tests: *resolving a resolved protocol changes nothing*; *a resolved protocol survives cv storage* (`test_resolution.py`).
- **Converts between wire units and SI arguments in one place.**

  Code: {meth}`~pulserver.design.Protocol.from_wire`, {meth}`~pulserver.design.Protocol.to_wire`. Tests: *a protocol holds the values in the units of the application arguments*; *a protocol converts back to the wire values it was made from* (`test_protocol.py`).
- **Passes the prescription (offset and rotation) through unchanged.**

  Code: {doc}`pulserver.protocol <../api/protocol>`. Tests: *the prescription travels through resolution unchanged*; *a sequence plugin may not bind a prescription entry* (`test_resolution.py`).
- **Averages repeat the main sequence, not its prescans.**

  Code: {class}`~pulserver.design.SequencePlugin`. Tests: *a plugin lists averages only when it declares them*; *the averages repeat the main sequence and not its prescans* (`test_sequence_plugin.py`).
- **Replies, when asked, with the RF layout of one TR.**

  Code: {class}`~pulserver.design.RfLayout`. Tests: *a gre layout is one excitation and lists one definition whatever the matrix*; *a validated amplitude times the listed peak is the peak the instance plays* (`test_rf_layout.py`).
- **Replies, when asked, with the gradient layout for heating.**

  Code: {class}`~pulserver.design.GradLayout`, `heaviest_repetitions`. Tests: *the gradient layout is sent only when asked*; *the gradient layout round trips its corner points copies and periods* (`test_grad_layout.py`).
- **Replies, when asked, whether the TR may be padded.**

  Code: `format_tr_padding`, `pulserver.host._padding`. Tests: *the padding block is sent only when asked*; *a shipped plugin pads its tr only where a closing delay absorbs it* (`test_tr_padding.py`).
- **States the prescan periods a scanner may lengthen.**

  Code: `DesignPeriod`, `design_period`. Tests: *the padding block states the periods a scanner may lengthen* (`test_tr_padding.py`); *a field pair period asked back lengthens the pair and the scan and not the tr* (`test_zoo_evaluation.py`).
- **Shipped evaluations design a few TRs, however large the prescription.**

  Code: `src/pulserver/_zoo/sequences/`. Tests: *a zoo evaluation designs a few trs however large the prescription*; *an evaluation states the values and the scan time of the design* (`test_zoo_evaluation.py`).
- **Shipped evaluations match their designs.**

  Code: `src/pulserver/_zoo/_evaluation.py`, `src/pulserver/_zoo/_fse.py`. Tests: *an evaluation states what its design plays within the tolerance*; *a proxy marked off states what its design plays within the tolerance* (`test_zoo_proxy_accuracy.py`).

:::


## Safety checks

:::{container} capabilities

- **Checks every file of a `NextSequence` chain and stores nothing on a violation.**

  Code: {func}`~pulserver.ir.check_limits`, called by the design calls. Tests: *a design beyond the scanner limits is refused and stores nothing*; *an import beyond the scanner limits is refused* (`test_design_service.py`).
- **Rotates each block to the prescription, except `NOROT` blocks.**

  Code: `check(rotation=...)`. Tests: *a gradient within the limit on each logical axis can exceed it on a physical one*; *a block labelled NOROT is checked as it plays unrotated* (`test_ir_checks.py`).
- **Designs under per-logical-axis limits; checks against per-physical-axis limits.**

  Code: `design_max_grad`, `design_max_slew` in the call's limits. Test: *an oblique design is held under the design limits and checked against the scanner's* (`test_design_service.py`).
- **Designs under the gradient amplitude and peak B1 the scanner lowers for heating or SAR, and records both.**

  Code: `design_max_grad`, `design_max_b1`; the `DesignMaxGrad` and `DesignMaxB1` definitions. Tests: *a request is validated and designed under a lowered design peak b1*; *every file records the gradient amplitude and peak b1 it was designed under* (`test_design_service.py`).
- **Designs a scan past the nerve limit again at a lower slew rate.**

  Code: `pulserver.host._slew`, {attr}`~pulserver.design.SequencePlugin.strict_limits`, the `DesignMaxSlew` and `StrictLimits` definitions. Tests: *a design past the nerve limit is designed again at a lower slew rate*; *a strict plugin is refused as designed and says so in its files* (`test_slew_derate.py`).
- **Designs and checks a scan that follows motion-correction poses for every rotation.**

  Code: `design_max_grad_any_rotation`, `design_max_slew_any_rotation`, `pmc_enable`; `CheckLimits.follows_poses`. Tests: *a navigated scan at a site following poses is designed for every rotation*; *a sequence setting EnablePmc unannounced is refused where poses could turn it* (`test_any_rotation.py`).
- **Resamples RF and arbitrary gradients onto the scanner's rasters; refuses times off them.**

  Code: `off_raster_problems` and `_resample` in `src/pulserver/ir/_source.py`. Tests: *a file raster converts only as an integer multiple of the scanner's* (`test_ir.py`); *an rf pulse given at time points keeps its corners on the system raster* (`test_ir_rasters.py`).
- **Checks timing: gradient continuity, dead times and ringdown.**

  Code: `pypulseqpp.check_timing`. Test: *a dead time the file does not leave is a timing problem* (`test_ir.py`).
- **Checks gradient amplitude and slew rate on the physical axes.**

  Code: `pypulseqpp.safety.check_max_grad`, `check_max_slew`. Test: *limits without check limits check timing and gradients only* (`test_limits.py`).
- **Refuses an RF pulse above the peak B1 `max_b1`.**

  Code: `_peak_b1` in {func}`~pulserver.ir.check_limits`. Test: *an RF pulse peaking above the coil's B1 limit is refused* (`test_ir_checks.py`).
- **Refuses readouts closer than `adc_gap_us`, and a block playing an RF pulse and an ADC together.**

  Code: `CheckLimits(adc_gap=...)`. Tests: *readouts closer than the receiver restarts are refused*; *a block playing an RF pulse and an ADC is refused* (`test_ir_checks.py`).
- **Refuses an arbitrary gradient longer than the waveform memory.**

  Code: `CheckLimits(wave_memory=...)`. Test: *an arbitrary gradient longer than the waveform memory is refused* (`test_ir_checks.py`).
- **Checks PNS under the scanner's nerve model (chronaxie or SAFE).**

  Code: `CheckLimits(pns=..., pns_limit=...)`, `pypulseqpp.safety.check_pns`. Test: *PNS is refused from the fraction of threshold the limits allow* (`test_ir_checks.py`).
- **Refuses gradient trains in forbidden mechanical-resonance bands.**

  Code: `CheckLimits(bands=...)`, `pypulseqpp.safety.check_mech_resonance`; thresholds in {doc}`../developer-guide/internals/ir-cache`. Tests: *a gradient train in a forbidden band is refused on the axis it plays*; *a band stating no amplitude is held to 8 mt per m* (`test_ir_checks.py`).
- **Holds the loudest repetition to 140 dB peak and 99 dB(A) average (IEC 60601-2-33).**

  Code: `CheckLimits(acoustic=...)`, `spl_levels`, `SplLevels`. Tests: *a repetition too loud on the physical axis it plays on is refused*; *the levels the cache carries are those the check holds to its limits* (`test_ir_checks.py`).
- **For pTx, writes SAR ratios from the VOPs into the cache for the vendor's SAR routine.**

  Code: `sar_ratios`, `SarRatio`. Tests: *a repetition's SAR is measured against the same repetition of reference pulses*; *the checks apply no SAR limit* (`test_ir_checks.py`).
- **Refuses a VOP file for another transmit configuration.**

  Code: `CheckLimits(vop_coil=...)`. Tests: *the VOP file must name the transmit configuration the scanner reports* (`test_ir_checks.py`); *a design is made under the VOPs of the exam's transmit coil* (`test_console.py`).
- **Writes a request for SAR burst limits into the cache.**

  Code: `EnableSarBurstMode` definition. Test: *a scan asking for SAR burst limits says so in its cache* (`test_ir_repetition.py`).
- **Makes the limits and the VOP file part of the design's identity.**

  Code: `design_identity`. Test: *a design is one of the VOP file contents its SAR ratios came from* (`test_design_service.py`).

:::


## PulSeg representation

:::{container} capabilities

- **Converts a text or binary Pulseq chain into an IR cache.**

  Code: {func}`~pulserver.ir.convert`. Tests: *a converted cache reads back as the sequence it came from*; *the scanner plays every block as its file designs it* (`test_ir.py`).
- **Segments within the repetition pypulseqpp reports.**

  Code: `src/cpp/ir/structure.cpp`. Tests: *the ir segments the repetition pypulseqpp finds*; *a hyper tr declared as pypulseqpp writes it is the repeating unit* (`test_ir_repetition.py`).
- **Cuts segments where the gradients are near zero between a readout and the next RF pulse.**

  Code: {class}`~pulserver.ir.Grouping`. Tests: *the default grouping is what a conversion does unasked*; *a grouping moves the boundaries and not the gradient* (`test_ir_grouping.py`).
- **Plays a section between `PACK_START` and `PACK_END` as one segment.**

  Code: `src/cpp/ir/structure.cpp`, `pypulseqpp.Sequence.pack_sections`. Tests: *a packed section keeps the join before each excitation inside one segment*; *contiguous packed sections are cut exactly where one ends and the next starts* (`test_ir_segments.py`).
- **Keeps the file's timing under the sequencer's constraints, or refuses the conversion.**

  Code: {class}`~pulserver.ir.SequencerTiming`, {func}`~pulserver.ir.convert`. Tests: *a long delay is a wait of its own that gives the gap back exactly*; *back to back segments are refused naming the segment and what ends it* (`test_played_time.py`).
- **Converts under the grouping and number formats a vendor file states.**

  Code: {func}`~pulserver.ir.read_vendor`, `ir_vendor_file`. Tests: *a design is converted under the vendor file its limits name*; *an unreadable vendor file is refused and stores nothing* (`test_design_service.py`).
- **Gives a repetition with other pulses, timing or gradient shapes its own segment variant.**

  Code: `src/cpp/ir/`. Tests: *repetitions that play different pulses each play their own*; *repetitions whose gradients differ in timing each play their own* (`test_ir_segments.py`).
- **Streams waves through waveform memory, lengthening a *Minimum* TR until they load in time.**

  Code: {class}`~pulserver.ir.WaveBudget`, `generate` in `pulserver.host._service`. Tests: *waves that do not fit at once stream through a ring of slots per position*; *an instance that cannot load while the one before it plays is refused* (`test_ir_waves.py`).
- **Sets triggers, digital outputs and the `NOROT` exemption per block from the labels.**

  Code: `src/cpp/ir/`. Tests: *the scan waits for a cardiac trigger without driving an output*; *the scan pulses each output and leaves norot blocks unrotated* (`test_ir_playout.py`).
- **Applies the field-of-view offset with RF and ADC frequency and phase offsets alone.**

  Code: `prescribe`. Tests: *a prescribed offset moves every readout of a file by one frequency*; *a prescribed slice offset moves every excitation by one frequency* (`test_ir.py`).
- **Writes each subsequence's sound pressure levels and SAR ratios into the cache.**

  Code: {func}`~pulserver.ir.convert`. Tests: *each file of a chain carries its sound pressure levels into the cache*; *each file of a chain carries its sar ratios into the cache* (`test_ir.py`).
- **Ships the C89 reader the interpreter links.**

  Code: `src/c/`, {func}`~pulserver.ir.played_blocks`. Tests: *a vendor cache written here loads in the scanner reader*; *a reader built for another vendor refuses the cache* (`test_ir.py`).

:::


## MRD enrichment

:::{container} capabilities

- **Sets encoding counters from the Pulseq labels in force at each readout.**

  Code: {class}`~pulserver.proxy.SequenceTable`. Tests: *counters are the labels each readout sees* (`test_enrich.py`); *labels are the values in force at each readout* (`test_mrd_sequence.py`).
- **Sets first-in, last-in and navigator flags.**

  Code: {class}`~pulserver.proxy.SequenceTable`. Tests: *a slice closes once per echo*; *only the last readout of a chain ends the measurement* (`test_enrich.py`).
- **Describes each encoding space: full-echo readout, 2D slices as slices, navigators apart.**

  Code: {doc}`pulserver.proxy <../api/proxy>`. Tests: *the header describes each encoding space*; *the encoded readout is the full echo with its oversampling* (`test_enrich.py`).
- **Centres the encoding limits on the sequence's k-space centre.**

  Code: {doc}`pulserver.proxy <../api/proxy>`. Tests: *the limits centre is the centre line the sequence defines*; *the limits centre is the middle of the lines when the sequence defines none* (`test_enrich.py`).
- **Sets each readout's echo sample to the design's k-space centre.**

  Code: {class}`~pulserver.proxy.SequenceTable`. Tests: *the echo index is the design centre sample*; *reversed lines meet the echo at the mirrored sample* (`test_mrd_sequence.py`).
- **Attaches a trajectory to non-Cartesian and ramp-sampled readouts only.**

  Code: `Sequence.adc_kspace` (pypulseqpp). Tests: *a non cartesian readout carries its absolute k*; *a ramp sampled cartesian readout carries its k as one axis* (`test_enrich.py`).
- **Integrates k one run of readouts at a time; memory does not grow with the scan.**

  Code: {class}`~pulserver.proxy.SequenceTable`. Tests: *k integrated a run at a time is k integrated from the first block*; *a spin echo train keeps the k its refocusing pulses reverse* (`test_mrd_sequence.py`).
- **Applies the field-of-view phase the scanner's offsets cannot.**

  Code: {doc}`pulserver.proxy <../api/proxy>`. Tests: *a curving readout carries the phase its receiver cannot apply*; *a steady readout needs no curve* (`test_enrich.py`).
- **Centres the reconstruction grid on the field of view.**

  Code: `SequenceTable.grid_offset_m`. Tests: *the reconstruction grid is centred half a voxel from an fft one* (`test_enrich.py`); *a point off the centre reconstructs where it was acquired* (`test_proxy.py`).
- **Writes TR, TE, TI and flip angles into the header, measuring those the sequence does not define.**

  Code: {doc}`pulserver.mrd <../api/mrd>`. Tests: *te and tr a sequence does not define are the ones pypulseqpp measures*; *the header lists every flip angle the sequence plays* (`test_mrd_sequence.py`, `test_enrich.py`).
- **Refuses a stream that does not match the design.**

  Code: {doc}`pulserver.proxy <../api/proxy>`. Tests: *a gap in the scan counters stops the series unreconstructed* (`test_proxy.py`); *an acquisition shorter than its row is refused* (`test_enrich.py`).

:::


## Reconstruction session

:::{container} capabilities

- **Accepts one series per connection, returns its images, then closes.**

  Code: {class}`~pulserver.proxy.ReconProxy`. Tests: *a series returns images then closes*; *a connection that sends nothing is not a failed series* (`test_proxy.py`).
- **Runs the plugin the config names, by name or file path.**

  Code: {class}`~pulserver.proxy.ReconProxy`. Tests: *the proxy resolves a plugin file path to its stem*; *a series opening with its header names no reconstruction and is refused* (`test_proxy.py`).
- **Reads each design from the store or its own intake.**

  Code: `DesignCache`, {class}`~pulserver.proxy.DesignIntake`. Tests: *a design pushed to the intake is reconstructed from its store*; *a series naming no stored design is refused* (`test_proxy.py`).
- **Refuses a malformed stream with a message the console shows.**

  Code: {class}`~pulserver.proxy.ReconProxy`. Tests: *a series carrying no header or two is refused*; *a series that ends before its last readout is refused* (`test_proxy.py`).
- **Returns nothing of a stream that ends without `CLOSE`.**

  Code: {class}`~pulserver.proxy.ReconProxy`. Test: *a scan stopped after its last readout exports nothing* (`test_proxy.py`).
- **Reconstructs each series in a fresh worker process.**

  Code: {class}`~pulserver.proxy.ReconProxy`. Tests: *the spare worker is replaced after each series*; *the proxy process does not import the reconstruction engine* (`test_proxy.py`).
- **Bounds concurrent series by slots and memory; queues the rest on disk.**

  Code: `--slots`, `--gpu-slots`, `--queue`. Tests: *a series with every slot busy is held on disk until one frees*; *a series arriving while memory is short is held on disk until a series finishes* (`test_proxy.py`).
- **Stops a reconstruction past its timeout and tells the client.**

  Code: `--recon-timeout`. Test: *a reconstruction past the recon timeout is stopped and reported* (`test_proxy.py`).
- **Returns MRD images or DICOM.**

  Code: `--dicom`. Tests: *images come back as dicom when asked*; *forwarded images come back as dicom when asked* (`test_proxy.py`).
- **Forwards each enriched series to a reconstruction server.**

  Code: `--forward`, {class}`~pulserver.proxy.ReconServer`. Tests: *a forwarded series returns the image a local worker returns*; *a forwarded series names its reconstruction in a config file message* (`test_proxy.py`).
- **Shares an exam cache between the series of one exam.**

  Code: `--exams`. Tests: *the series of one exam share its exam cache*; *a closed proxy leaves the exam root for the proxies still running* (`test_proxy.py`).
- **Publishes the poses of a motion-corrected series to the running scan.**

  Code: `pulserver.proxy._motion`. Tests: *a motion corrected series publishes its poses to the scan*; *a series not corrected for motion writes no pose file* (`test_proxy.py`).
- **Keeps each series enriched for an offline rerun that gives the same image.**

  Code: `--save-data`. Tests: *a kept series runs offline and gives the image the proxy returned*; *a kept series given its design is not enriched twice* (`test_proxy.py`).
- **Holds images for a dropped client, or sends them to a DICOM receiver.**

  Code: `--idle-timeout`, `--dicom-receiver`. Tests: *images whose client has gone reach it when it returns*; *the images of a series whose client has gone reach the dicom receiver* (`test_proxy.py`).

:::


## Reconstruction units and calibration context

:::{container} capabilities

- **Runs the plugin's gadgets on each readout before buffering.**

  Code: {class}`~pulserver.recon.Gadget`. Tests: *gadgets run before a readout is buffered* (`test_units.py`); *the completed echo is symmetric about the sample at its echo* (`test_gadgets.py`).
- **Groups readouts into units by branch, encoding space and image counters.**

  Code: {class}`~pulserver.recon.ReconPlugin`. Tests: *an image counter separates units unless it is an axis of the unit*; *interleaved slices each close at their own flag with their own readouts* (`test_units.py`).
- **Closes a unit when its flag has arrived at every position along its axes.**

  Code: `triggers` of {class}`~pulserver.recon.ReconPlugin`. Test: *a unit waits for its flag at every position along its axes* (`test_units.py`).
- **Places each readout in k-space by its counters, calibration readouts in `ref`.**

  Code: {class}`~pulserver.recon.ReconBuffer`. Tests: *each acquisition lands where its own counters say*; *a partial fourier scan keeps its lines where the centre puts them* (`test_buffers.py`).
- **Holds only the open units, not the series.**

  Code: {class}`~pulserver.recon.ReconData`. Test: *the bytes held stay those of one frame over a hundred frames* (`test_units.py`).
- **Reconstructs closed units in a worker thread while readouts arrive, outputs in closing order.**

  Code: `recon_in_worker` of {class}`~pulserver.recon.ReconPlugin`. Tests: *units reconstructed in a worker give the outputs of the stream in its order*; *an exception raised by a unit in the worker reaches the stream* (`test_units.py`).
- **Takes image geometry from the readout nearest the k-space centre.**

  Code: {class}`~pulserver.recon.ReconResult`. Tests: *the position and physiology are those of the acquisition nearest the k space centre*; *the ratios between the images of a series survive to the mrd images and the dicom pixels* (`test_images.py`).
- **Prewhitens on arrival, from the series' noise readouts or the exam's noise covariance.**

  Code: {class}`~pulserver.recon.Prewhiten`. Test: *noise readouts whiten the imaging readouts* (`test_prewhiten.py`).
- **Compresses coils on arrival (one basis per stream) or on closing (one basis per slice).**

  Code: {class}`~pulserver.recon.CompressChannels`, {class}`~pulserver.recon.CoilCompression`. Tests: *virtual channels are uncorrelated and carry the leading eigenvalues*; *compressed data and maps reconstruct the uncompressed image* (`test_coil_compression.py`).
- **Takes coil maps from the unit, the stream or the exam, resliced onto the unit's grid.**

  Code: {func}`~pulserver.recon.coil_maps`, `CoilSensitivities`. Tests: *a later unit without calibration readouts is given the maps of its slice*; *maps that differ in a field are refused naming it with both values* (`test_calibration.py`).
- **Shares an exam cache across the series of one exam.**

  Code: {class}`~pulserver.recon.ExamCache`. Test: *a value one cache stores is read by the next on its directory* (`test_app.py`).
- **Ships a `pics` plugin with prewhitening, coil compression, partial Fourier and asymmetric echo.**

  Code: `src/pulserver/_zoo/recon/pics.py`. Tests: *every other phase encode and the centre reconstruct to the image of all lines*; *a partial fourier image is closer to the full one than the solve of its lines alone* (`test_pics.py`).
- **Corrects every shipped reconstruction: Fermi filter, gradient nonlinearity, N4 receive field.**

  Code: {class}`~pulserver.recon.Corrections`, `fermi_filtered`, `gradient_unwarped`, `IntensityCorrection`. Tests: *each correction is made unless the header turns it off*; *the corrections run in order fermi then unwarp then n4 and each says so* (`test_pics.py`).
- **Computes per-series calibration once.**

  Code: {meth}`~pulserver.recon.ReconContext.memoized`. Tests: *a value is computed once for its key and reused after* (`test_memo.py`); *the maps density and eigenvalue of a slice are computed once for all its repetitions* (`test_pics_noncart.py`).
- **Reconstructs a non-Cartesian stack as one volume.**

  Code: `PicsNoncartRecon` in `src/pulserver/recon/handlers/pics_noncart.py`. Tests: *a stack of segments is one solve its partitions the kz encodes of its shots*; *the image of a stack of blades is the object it samples partition by partition* (`test_pics_noncart.py`).
- **Keeps data on the host; the encoding runs on the GPU.**

  Code: `pics_image` in `src/pulserver/recon/handlers/pics.py`. Test: *the solve on host k space is bartorchs pics with the image on the host* (`test_pics.py`).
- **Runs a plugin offline on a kept series, unchanged.**

  Code: `python -m pulserver.recon`. Test: *plugin runs unchanged offline* (`test_app.py`).

:::


## Virtual scanner model

:::{container} capabilities

- **Plays the IR cache through the C library, as an interpreter does.**

  Code: {func}`~pulserver.ir.playout`. Tests: *the played trajectory is the one each file designs turned as it is checked*; *the prescription turns a block after its own rotation unless it is labelled norot* (`test_virtual.py`).
- **Acquires along the played trajectory.**

  Code: {func}`~pulserver.virtual.simulate`. Tests: *the enrichment states the trajectory the scanner plays*; *a virtual scan reconstructs the phantom where it is prescribed* (`test_virtual.py`).
- **Simulates each tissue class with extended phase graphs and encodes by a NUFFT.**

  Code: `FourierPlayer`. Tests: *the fourier engine acquires what a bloch simulation does of a phantom filling its slices*; *the fourier engine acquires what a bloch simulation does of an unspoiled steady state* (`test_virtual_fourier.py`).
- **Plays each RF pulse as a Bloch simulation of its waveform.**

  Code: `FourierPlayer`. Tests: *a pulse played without a gradient selects by frequency*; *a spectral spatial pulse selects by frequency and by position along its slab* (`test_virtual_fourier.py`).
- **Places an object at the prescription, testing field-of-view offsets end to end.**

  Code: {class}`~pulserver.virtual.Phantom`. Tests: *an object posed as prescribed is acquired as at the isocentre* (`test_virtual.py`).
- **Models chemical shift and off-resonance at the magnet's field.**

  Code: `Tissue`. Tests: *fat precesses at its chemical shift at the field of the magnet*; *off resonance accrues from the excitation and refocuses at the echo* (`test_virtual.py`).
- **Receives with the body coil, BART's head arrays or simulated field maps.**

  Code: {obj}`~pulserver.virtual.COILS`. Tests: *the body coil is one channel of unit sensitivity each way*; *receive sensitivities have a root sum of squares of one at the isocentre* (`test_virtual_coils.py`).
- **Scans BrainWeb's head with in vivo relaxation at the field strength.**

  Code: {class}`~pulserver.virtual.Phantom`. Tests: *brain t1 follows rooney s fits and csf s holds at 4 3 s*; *brain t2 matches cox and gowland at the fields they measured* (`test_virtual_brainweb.py`).
- **Models diffusion, rigid motion and a gradient impulse response.**

  Code: {class}`~pulserver.virtual.RigidMotion`, {class}`~pulserver.virtual.Girf`. Tests: *a diffusing tissue loses exp minus b d of its echo to the lobes*; *a subject held in a pose acquires what a phantom placed in it does* (`test_virtual_fourier.py`).
- **Plays in real time, with gradient sound.**

  Code: {class}`~pulserver.virtual.Scan`. Tests: *a scan played at a speed yields each span once its clock passes it*; *the spans of a scan sound as its design sounds* (`test_virtual_clock.py`).
- **Runs a console that makes a scanner's design calls.**

  Code: `pulserver.virtual` console. Tests: *a console makes only the design calls*; *a scan streams its clock and returns the reconstruction as dicom* (`test_console.py`).
- **Exports a cache as Pulseq 1.5.1 for an external Bloch simulator.**

  Code: `pulserver.virtual` export. Test: *every shipped sequence exports the trajectory its cache plays* (`test_virtual_export.py`).

:::
