# Plugin tools

Small, independent tools a scanner-sequence plugin builds its protocol and its
evaluation from: the shared user entries, wrappers that adapt a sequence
function to the console's entries, and the measures an
{meth}`~pulserver.design.SequencePlugin.evaluate` reads off one designed
repetition. Each shipped plugin imports the ones it uses by name.

```{eval-rst}
.. currentmodule:: pulserver.tools
```

## Protocol entries

| Object | Description |
| --- | --- |
| {obj}`~pulserver.tools.OWN` | First user CV of a plugin's own controls. |
| {obj}`~pulserver.tools.SHARED` | Shared controls: the arguments each binds, its name and its entry. |
| {obj}`~pulserver.tools.PLACED` | Shared controls at a user CV of their own, by user CV. |
| {obj}`~pulserver.tools.WAVE` | User CV of the wave-encoding amplitude, followed by its cycles. |
| {obj}`~pulserver.tools.OPTIONS` | User CV and console name of each shared option, as keyword arguments of {func}`~pulserver.design.option`. |
| {obj}`~pulserver.tools.LINE_SPACING` | Name of the echo spacing of a gradient-echo train inside an inversion shot. |
| {obj}`~pulserver.tools.user_entries` | Return the shared controls of the arguments ``app`` takes and ``protocol`` does not bind, each named, at its user CV. |
| {obj}`~pulserver.tools.wave_entries` | Return the wave-CAIPI controls: the peak amplitude asked of the wave gradients and the wave periods across a readout. |
| {obj}`~pulserver.tools.band_entries` | Return the entries of ``count`` explicit saturation bands, 1 to 6, none of them on. |

## App wrappers

| Object | Description |
| --- | --- |
| {obj}`~pulserver.tools.slab` | Return ``app`` taking the thickness of one location, ``slice_thickness``, in place of the slab's, ``fov_z``. |
| {obj}`~pulserver.tools.shortest_at_zero` | Return ``app`` taking 0 for ``argument`` where it takes ``None``, its shortest choice, which a user CV cannot hold. |
| {obj}`~pulserver.tools.explicit_bands` | Return ``app`` taking the console's ``count`` bands, ``exsat<n>_*`` and ``exsat_mask``, in place of its ``sat<n>_*``. |
| {obj}`~pulserver.tools.band_clear_tr` | Return ``app`` whose shortest TR is lengthened until its gradients drive no forbidden band. |
| {obj}`~pulserver.tools.sar_burst` | Return ``app``, its main sequence setting ``EnableSarBurstMode``. |

## Evaluation

| Object | Description |
| --- | --- |
| {obj}`~pulserver.tools.arguments` | Return the arguments the app designs ``protocol`` with, its defaults included. |
| {obj}`~pulserver.tools.achieved` | Return the values the design achieved of the entries the plugin declares. |
| {obj}`~pulserver.tools.extremes` | Return the arguments that play, on each phase-encoding axis of ``axes``, the centre line and the edge of k-space. |
| {obj}`~pulserver.tools.edge` | Return the undersampling at which a lattice of ``n`` lines plays its centre line and its first. |
| {obj}`~pulserver.tools.axis_views` | Return the lines a Cartesian axis of ``n`` plays: its calibration and imaging lines (:func:`pypulseqpp.make_cartesian_axis_sampling`). |
| {obj}`~pulserver.tools.nyquist_spokes` | Return the full spokes that sample a matrix of ``n`` at Nyquist. |
| {obj}`~pulserver.tools.turned` | Return the undersampling at which ``count`` readouts spread evenly in angle leave :data:`DIRECTIONS` of them, or all where they are fewer. |
| {obj}`~pulserver.tools.DIRECTIONS` | Directions a readout turned about the slice axis is designed in. |
| {obj}`~pulserver.tools.waved` | Whether the arguments play wave-encoding gradients, under which the calibration region is acquired again without them first. |
| {obj}`~pulserver.tools.three_d` | Whether a plugin states a 3D acquisition. |
| {obj}`~pulserver.tools.dummies` | Return the dummy repetitions the sequence function plays before acquiring. |
| {obj}`~pulserver.tools.packets` | Return the slices of each packet, and the duration of one cycle of each. |
| {obj}`~pulserver.tools.repetitions_of` | Return how many repetitions ``main`` plays and how long each lasts, in seconds. |
| {obj}`~pulserver.tools.count_excitations` | Return the excitation pulses ``sequence`` plays. |
| {obj}`~pulserver.tools.first_readout` | Return the samples and the dwell time in seconds of the first ADC event of ``main`` outside a navigator. |
| {obj}`~pulserver.tools.pixel_bandwidth` | Return the nominal pixel bandwidth (Hz), the inverse ADC window duration. |
| {obj}`~pulserver.tools.bandwidth_note` | Return why an EPI line samples at ``1 / dwell`` rather than the ``requested_hz`` asked; empty where it samples at it. |
| {obj}`~pulserver.tools.rf_layout` | Return the RF of the TR of ``main`` that begins ``start`` seconds into it. |
| {obj}`~pulserver.tools.rf_power` | Return the mean RF power of a layout over its period, in Hz². |
| {obj}`~pulserver.tools.grad_repetition` | Return the heaviest repetition of ``sequence`` (:meth:`~pulserver.design.GradShape.heaviest`), ``groups`` groups of ``copies`` a ``period``. |

## Echo trains

| Object | Description |
| --- | --- |
| {obj}`~pulserver.tools.SolvedTrain` | What the solve of a Busse train tells its evaluation. |
| {obj}`~pulserver.tools.bounding_train` | Return the arguments that design the constant train standing for a Busse train. |
| {obj}`~pulserver.tools.solved_train` | Return the effective TE and the RMS refocusing angle of a Busse train, as its design finds them. |
| {obj}`~pulserver.tools.check_centre_first` | Refuse a request the ``busse_radial`` view order cannot play. |
| {obj}`~pulserver.tools.one_train` | Return one echo train of an FSE scan, and the representative sequence of its evaluation. |
| {obj}`~pulserver.tools.echo_train_layout` | Return the RF layout of the train of an FSE scan that plays the most RF power. |

## EPI prescans

| Object | Description |
| --- | --- |
| {obj}`~pulserver.tools.STACK_PRESCANS` | EPI prescans that image the whole stack or slab: the field pair and the SBRef. |
| {obj}`~pulserver.tools.FIELD_PAIR` | The EPI field-pair prescans, which repeat at a period of their own. |
| {obj}`~pulserver.tools.stack_prescans` | Return the sequences of an EPI chain, main sequence last, named ``<scan>_<name>`` for a name of ``STACK_PRESCANS``. |
| {obj}`~pulserver.tools.stretched_pair` | Return an EPI app's arguments with the field pair at no shorter a TR than a scanner asked back for ``field_pair``. |
