# RF and ADC phase conventions

```{admonition} TL;DR
:class: tldr

- Pulseq RF shapes and RF and ADC offsets use distinct phase units.
- The RF drive phase and the phase of the transverse magnetization have opposite signs under the Pulseq convention used by Pulserver.
- Transmit sensitivity mapping and RF shimming must account for the drive convention.
```

(transmit-phase-convention)=
## RF drive and receive phase

The phase of an RF shape is expressed in cycles, RF and ADC phase offsets in radians, and frequency offsets in Hz. Frequency offsets specified in ppm are converted at the Larmor frequency.

For channel $c$, let $b_c(t)$ be the complex RF waveform in Hz, $w_c$ the dimensionless complex shim weight, and $s^+_c(\mathbf{r})$ its complex transmit sensitivity. For Pulseq sequences executed with Pulserver, the RF drive is represented by the envelope of a carrier $e^{+i\omega_0t}$, where $\omega_0$ is the angular Larmor frequency in rad/s. The effective RF field in Hz that determines the spin rotation is

$$
b^+(\mathbf{r},t)=\sum_c \overline{w_c\,b_c(t)}\,s^+_c(\mathbf{r}),
$$

where the overbar denotes complex conjugation. A positive drive phase $\phi$ (rad) produces a phase change of $-\phi$ in the transverse magnetization and image, whereas a positive ADC phase offset $\theta$ (rad) produces a phase change of $+\theta$ in the received signal. A resonant pulse of phase zero rotates the magnetization from $+z$ towards $+y$.

The same RF drive convention is used for SAR calculations. The instantaneous quadratic form for a SAR matrix $Q$ is $v^H Qv$, where $v$ is the vector of channel drives with components $v_c=d_c w_c b_c(t)$, $d_c$ is the drive calibration per Hz for channel $c$, and $H$ denotes the conjugate transpose.

A per-channel image obtained with a small-flip-angle excitation has the phase of $s^+_c$ plus the receive phase and a constant. If shim weights are fitted in the convention $\sum_c w_c s^+_c$, their complex conjugates must be specified in the sequence.

```{note}
The {doc}`../developer-guide/internals/sar-ratios` page describes the
calculation of pTx SAR ratios. See {doc}`scanner-representation` for the
scanner representation and {doc}`raw-data` for spatial receive phase
corrections.
```

```{tip}
The course lesson on {doc}`sequence plugin hooks <../generated/gallery/01-course/02_three_hooks>`
introduces the RF and ADC phase and frequency conventions in a gradient-echo
sequence.
```
