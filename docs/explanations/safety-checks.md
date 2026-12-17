# Safety checks

```{admonition} TL;DR
:class: tldr

- Pulserver checks the generated or imported sequence chain against the scanner limits in the physical gradient coordinate system.
- Timing, waveform amplitudes, slew rates, peripheral nerve stimulation, mechanical resonance and sound pressure are checked before the design is stored.
- The scanner computes SAR and hardware heating with its own routines. For parallel transmit, the IR cache includes SAR ratios derived from virtual observation points.
```

A Pulseq sequence must satisfy the constraints of the scanner on which it is to be executed. These include hardware limits, physiological constraints, mechanical resonance and acoustic noise. In addition to the constraints imposed during sequence design, Pulserver applies checks to the generated or imported sequence chain, accounting for the scanner limits and spatial prescription.

## Logical and physical gradient axes

A sequence function designs gradient waveforms along the logical readout, phase-encoding and slice axes. The spatial prescription specifies their orientation relative to the physical gradient coil axes. In an oblique prescription, simultaneous logical gradients can contribute to the amplitude and slew rate on the same physical axis.

The physical gradient vector is

$$
\mathbf{g}_{\mathrm{phys}}(t) = R\,\mathbf{g}(t),
$$

where $\mathbf{g}(t)$ is the gradient vector in the logical coordinate system in mT/m, $R$ is the orthonormal prescription rotation matrix, and $\mathbf{g}_{\mathrm{phys}}(t)$ is the gradient vector along the physical scanner axes in mT/m. Each block's own rotation, where present, is applied before the prescription rotation. Blocks labelled `NOROT` are exempt from the prescription rotation.

For example, consider simultaneous readout and phase-encoding gradients each at 80% of an identical physical-axis amplitude limit. With a 45° rotation about the slice axis, the magnitude of their combined contribution on one physical axis is $0.8\sqrt{2}\approx 1.13$ times that limit.

The sequence is designed using the logical gradient amplitude and slew-rate limits provided by the interpreter, accounting for the prescribed orientation. During verification, the gradient waveforms are rotated into the physical coordinate system and their peak amplitudes and slew rates on each axis are compared with the corresponding scanner limits.

When prospective motion correction is enabled, the sequence is instead designed using limits that account for arbitrary orientations. Verification additionally considers the maximum gradient amplitude and slew rate that could occur on any physical axis under an arbitrary rotation.

## Peripheral nerve stimulation

Time-varying magnetic field gradients induce electric fields in tissue, which can stimulate peripheral nerves. The peripheral nerve stimulation (PNS) check estimates the response to the gradient waveforms using a nerve model supplied by the scanner.

For an isolated constant-slew ramp starting from rest, the chronaxie model gives the response magnitude at the end of the ramp as

$$
r_i = \frac{\alpha_i \lvert S_i\rvert\tau}{b_i(c+\tau)},
$$

where $S_i$ is the slew rate on physical axis $i$ in T/(m·s), $\tau$ is the ramp duration in s, $b_i$ is the rheobase in T/(m·s), $c$ is the chronaxie in s, and $\alpha_i$ is the dimensionless response scale. The full model evaluates the temporal response to the slew-rate waveform on each axis. The axis responses are combined as a root sum of squares; the peak combined response is expressed as a fraction of the nerve model's threshold. The check supports both the chronaxie model and the SAFE model (Schulte and Noeske, 2015).

When a generated sequence exceeds the specified PNS limit, the design service can reduce the slew-rate limit and redesign the sequence. For a sequence plugin configured with strict limits, a design exceeding the limit is rejected instead of being redesigned. An evaluation that supplies a representative sequence can also support this adjustment during protocol prescription.

## Pre-conversion checks

The host checks each subsequence of the chain, including prescans, against the applicable limits:

- **Event timing:** gradient continuity, RF and ADC dead times, RF ringdown time and compatibility with the scanner timing rasters. RF and ADC events cannot occur in the same block.
- **Waveform limits:** gradient amplitude and slew rate in the physical coordinate system, and RF peak amplitude against the maximum B1. Additional hardware constraints include the minimum interval between ADC windows and the maximum duration of an arbitrary gradient supported by the waveform memory.
- **PNS:** peak response against the threshold fraction specified by the scanner.
- **Mechanical resonance:** gradient spectra are evaluated over sliding time windows on the physical axes and checked against the frequency bands and amplitude limits specified for the gradient coil.
- **Sound pressure:** the scanner's acoustic transfer function is used to estimate peak and A-weighted average sound pressure levels of the loudest repetition, modelled as a continuous periodic waveform. The default limits implemented by Pulserver are 140 dB peak (re 20 µPa) and 99 dB(A) average.

Checks that require a model or limit are omitted when that model or limit is not supplied. In scanner operation, the applicable checks are mandatory except for the sound pressure check when an acoustic transfer function is unavailable. A generated or imported design that fails a required check is not retained in the design store. The host also converts the sequence into the {doc}`scanner representation <scanner-representation>`; the design is stored only if the checks and conversion succeed.

```{figure} ../_static/safety.svg
:figclass: only-light

Gradient waveform checks in the physical coordinate system and conversion to the IR cache.
```

```{figure} ../_static/safety-dark.svg
:figclass: only-dark

Gradient waveform checks in the physical coordinate system and conversion to the IR cache.
```

## SAR and hardware heating

The scanner computes specific absorption rate (SAR), RF coil heating and gradient coil heating using its own routines. The optional RF and gradient layouts provided during protocol evaluation support preliminary estimates ({doc}`protocol`).

For parallel transmit (pTx), Pulserver also calculates relative RF energy deposition using the virtual observation points (VOPs; Eichfelder and Gebhardt, 2011) and head SAR matrices supplied for the transmit configuration. The reference is a 1 ms, 180° hard pulse in the default shim. For each subsequence, the ratios describe the maximum over its repetitions of the energy per RF pulse relative to the reference pulse. The local SAR ratio includes the ratio of the scanner's head and local SAR limits. A supplied VOP file must correspond to the transmit configuration reported by the scanner.

These ratios are stored in the IR cache and provide inputs to the scanner's SAR routines; Pulserver does not use a threshold on the computed ratios as a substitute for the scanner's SAR checks. The calculation is described in {doc}`../developer-guide/internals/sar-ratios`.

The scanner may require lower gradient amplitude or peak B1 limits for sequence design, or an increase in the minimum repetition period when timing permits. The scanner can reject a design after it is stored. The scanner limits and the contents of the VOP, vendor and acoustic files are incorporated into the design identity.

```{note}
Although Pulserver runs these checks automatically during scan preparation,
sequence developers can also invoke {func}`~pulserver.ir.check_limits` offline
to identify problems before moving to the scanner. The scanner limits and the
models supplied through {class}`~pulserver.ir.CheckLimits` define the constraints
for this evaluation. See {doc}`../api/ir` for the checking and conversion
interfaces and {doc}`scanner limits <../user-guide/scanner-limits>` for the
corresponding configuration parameters.
```

```{tip}
The course lesson on {doc}`the scanner representation <../generated/gallery/01-course/04_scanner_representation>` demonstrates rejection on the basis of PNS and redesign at a lower slew rate.
```

## References

Schulte RF and Noeske R (2015). Peripheral nerve stimulation-optimal gradient waveform design. *Magn Reson Med*, 74:518–522. [doi:10.1002/mrm.25440](https://doi.org/10.1002/mrm.25440).

Eichfelder G and Gebhardt M (2011). Local specific absorption rate control for parallel transmission by virtual observation points. *Magn Reson Med*, 66:1468–1476. [doi:10.1002/mrm.22927](https://doi.org/10.1002/mrm.22927).
