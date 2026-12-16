# PulSeg representation

```{admonition} TL;DR
:class: tldr

- The IR separates reusable waveform definitions and temporal structures from the parameters of their individual occurrences.
- Base blocks are arranged into virtual segments. The execution stream specifies the segment instances required for the acquisition.
- Conversion accounts for the required scanner waveform memory and sequencer timing, while retaining the sequence duration.
```

In a Pulseq sequence composed of many repetitions, the waveforms often differ only in amplitude, phase or frequency offset. For example, in a Cartesian gradient-echo acquisition, successive phase-encoding lines can use the same gradient shapes and timing, differing in phase-encoding amplitude and RF and ADC phase. A representation that separates waveform definitions from the parameters of each occurrence allows the interpreter to reuse prepared waveforms, reducing waveform memory requirements and preparation time.

Pulserver converts the sequence chain into a binary intermediate representation (IR) based on PulSeg 2.1-alpha ([HarmonizedMRI/pulseg](https://github.com/HarmonizedMRI/pulseg)). The IR cache contains the structures and parameters required for scanner execution.

## Base blocks and virtual segments

```{figure} ../_static/pulseg.svg
:figclass: only-light

The hierarchy of base blocks, virtual segments and segment instances in the PulSeg representation.
```

```{figure} ../_static/pulseg-dark.svg
:figclass: only-dark

The hierarchy of base blocks, virtual segments and segment instances in the PulSeg representation.
```

The IR model distinguishes four levels:

- A **base block** specifies the event definitions and timing with normalized waveform amplitudes. Block instances with the same base block can have different amplitudes, offsets and rotations. Pure delays can also have different durations.
- A **virtual segment** is an ordered list of base blocks, prepared as a reusable structural unit.
- A **segment instance** is one occurrence of a virtual segment, with the parameters of the individual blocks, including amplitudes, frequency and phase offsets, rotations, RF shim, trigger information and variable delay durations. Output trigger timing belongs to the base block rather than the instance.
- The **execution stream** is the ordered sequence of segment instances, covering all blocks of the acquisition.

For a block with three normalized gradient waveforms $\hat{\mathbf{g}}(t)$, the physical gradient can be represented as

$$
\mathbf{g}_{\mathrm{phys}}(t)
= R_{\mathrm{presc}} R_{\mathrm{block}} \, D \, \hat{\mathbf{g}}(t),
$$

where $D$ is the diagonal matrix of gradient amplitude scales in mT/m, $R_{\mathrm{block}}$ is the block rotation, and $R_{\mathrm{presc}}$ is the prescription rotation from logical to physical coordinates. The resulting gradient vector is in mT/m. $R_{\mathrm{block}}$ is the identity when no block rotation is specified. $R_{\mathrm{presc}}$ is replaced by the identity for a block labelled `NOROT`.

In a conventional 2D Cartesian gradient-echo acquisition, excitation, readout and spoiler gradients can form a single virtual segment. Its individual instances can specify different phase-encoding amplitudes, RF and ADC phase offsets for RF spoiling, and RF frequency offsets for different slices. Multiple dummy repetitions and imaging repetitions can therefore share the same virtual segment when their event definitions and structure permit.

## Repetition and segmentation

The repetition defines the period in blocks of a subsequence and is determined by `pypulseqpp.Sequence.repetition`. The conversion uses the period starting at the first block of the subsequence. A valid `TRSize` definition can specify a longer period (hyper-TR) when the block definitions repeat over that extent. Otherwise, the shortest period of the block-definition stream is used, or a period based on the block structure when the waveform shapes differ while their durations and active channels correspond. Pure delays are treated as equivalent for this purpose; multichannel RF and RF shim definitions are also considered in determining the period. If no such period exists, the entire subsequence constitutes one repetition.

```{figure} ../_static/repetition.svg
:figclass: only-light

A repetition partitioned into three virtual segments, with segment instances repeated over the acquisition.
```

```{figure} ../_static/repetition-dark.svg
:figclass: only-dark

A repetition partitioned into three virtual segments, with segment instances repeated over the acquisition.
```

The boundaries of the virtual segments depend on the interpreter's grouping constraints. A segment boundary can occur only where the gradients at the intervening block boundary are within the configured tolerance of zero. By default, RF pulses associated with an excitation, preparation or refocusing of a readout remain in the segment containing that readout. A boundary is placed at the last admissible join between a readout and the next RF pulse. A change in the `NOROT` or `PMC` label requires a boundary because the interpreter applies the prescription rotation at the segment-instance level.

Packed sections, specified with `PACK_START` and `PACK_END`, must constitute individual segment instances: boundaries are required at their endpoints and prohibited within the section. The conversion rejects packed sections incompatible with gradient boundary or rotation constraints. Depending on the grouping, separate virtual segments may also represent navigator readouts and pure delays. Repetitions that contain distinct event definitions can produce segment variants despite a common temporal structure.

The sequence rasters must be compatible with the scanner rasters, and waveform resampling onto the scanner rasters accounts for the temporal representation of each event. The conversion also checks that the segment instances can preserve their prescribed durations under the scanner's sequencer timing constraints, including any gaps required between segments. If all waveforms cannot remain resident in memory, the IR can specify a streaming scheme in which successive segment instances use slots in a ring. Where waveform loading cannot be completed in time, an acquisition with a *Minimum* repetition time may be redesigned with a longer $T_R$; otherwise the incompatible design is rejected.

## Field-of-view offset

The sequence is converted at a specified field-of-view offset relative to the isocentre, expressed in metres along the logical readout, phase-encoding and slice axes. The offset is implemented by modifying RF and ADC phase and frequency offsets and, where required, RF phase shapes. Blocks labelled `NOPOS` retain their original phases. No gradient waveform is changed by the translation.

The IR cache retains the frequency and phase offsets of each readout, rather than its complete phase modulation during sampling. The reconstruction proxy applies the residual phase associated with a time-varying readout gradient ({doc}`raw-data`). The spatial offset thus contributes to the identity of the design. In contrast, the prescription rotation is not incorporated into the waveform definitions during conversion; it is applied during scanner execution.

(transmit-phase-convention)=
## RF phase convention

The phase of an RF shape is expressed in cycles, RF and ADC phase offsets in radians, and frequency offsets in Hz. Frequency offsets specified in ppm are converted at the Larmor frequency.

For channel $c$, let $b_c(t)$ be the complex RF waveform in Hz, $w_c$ the dimensionless complex shim weight, and $s^+_c(\mathbf{r})$ its complex transmit sensitivity. Under the IR convention, the RF drive is represented by the envelope of a carrier $e^{+i\omega_0t}$, where $\omega_0$ is the angular Larmor frequency in rad/s. The effective RF field in Hz that determines the spin rotation is

$$
b^+(\mathbf{r},t)=\sum_c \overline{w_c\,b_c(t)}\,s^+_c(\mathbf{r}),
$$

where the overbar denotes complex conjugation. A positive drive phase $\phi$ (rad) produces a phase change of $-\phi$ in the transverse magnetization and image, whereas a positive ADC phase offset $\theta$ (rad) produces a phase change of $+\theta$ in the received signal. A resonant pulse of phase zero rotates the magnetization from $+z$ towards $+y$.

The same RF drive convention is used for SAR calculations. The instantaneous quadratic form for a SAR matrix $Q$ is $v^H Qv$, where $v$ is the vector of channel drives with components $v_c=d_c w_c b_c(t)$, $d_c$ is the drive calibration per Hz for channel $c$, and $H$ denotes the conjugate transpose.

A per-channel image obtained with a small-flip-angle excitation has the phase of $s^+_c$ plus the receive phase and a constant. If shim weights are fitted in the convention $\sum_c w_c s^+_c$, their complex conjugates must be specified in the sequence.

```{note}
{func}`~pulserver.ir.convert` writes the IR cache. Its conversion constraints are described by {class}`~pulserver.ir.Grouping`, {class}`~pulserver.ir.SequencerTiming` and {class}`~pulserver.ir.WaveBudget`. The block waveforms reconstructed from the cache can be inspected with {func}`~pulserver.ir.played_blocks`. The {doc}`IR cache internals <../developer-guide/internals/ir-cache>` describe the conversion passes, cache format and differences from PulSeg 2.1-alpha.
```

```{tip}
The Course lesson on {doc}`the scanner representation <../generated/gallery/01-course/04_scanner_representation>` demonstrates the conversion of a 2D gradient-echo sequence to the IR cache.
```
