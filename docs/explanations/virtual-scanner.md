# Virtual scanner model

```{admonition} TL;DR
:class: tldr

- The virtual scanner computes the signal from a phantom under the RF and gradient waveforms encoded in the IR cache and transmits the acquisitions to the reconstruction proxy.
- The signal model combines extended phase graph (EPG) simulations with Fourier encoding; blochsim performs the spin simulations and bartorch performs the Fourier transforms.
- Design calls, IR conversion, the reconstruction proxy and the plugins are used unchanged, but the simulated acquisition cannot reproduce every aspect of scanner execution.
```

Testing a sequence and its reconstruction on an MR scanner requires access to the scanner hardware. A virtual acquisition exercises the same design and reconstruction workflows on a workstation by replacing scanner execution with a simulation of the MR signal. The acquisition therefore uses the RF and gradient waveforms encoded in the IR cache, rather than a separate sequence-specific analytical model.

## Virtual acquisition

The virtual interpreter executes the IR cache using the same execution stream as the scanner interpreter. The virtual scanner simulates the response of the phantom to the resulting RF pulses and gradient waveforms. The virtual reconstruction client transmits the simulated raw data to the proxy using the same MRD streaming protocol as a scanner reconstruction client. Both the IR conversion and the MRD enrichment are exercised, as are the scanner-sequence and reconstruction plugins.

```{figure} ../_static/virtual.svg
:figclass: only-light

The virtual interpreter, signal simulation and virtual reconstruction client within the acquisition workflow.
```

```{figure} ../_static/virtual-dark.svg
:figclass: only-dark

The virtual interpreter, signal simulation and virtual reconstruction client within the acquisition workflow.
```

## Phantom and coil sensitivities

The phantom defines spatial distributions of equilibrium magnetization, longitudinal and transverse relaxation times ($T_1$, $T_2$ and $T_2'$), and chemical shift. The prescribed field-of-view position determines the spatial relationship of the acquisition to the phantom. The precession frequency at each location includes chemical shift at the nominal field strength and any local off-resonance. The BrainWeb head phantom provides relaxation parameters at the nominal field strength, estimated from in vivo measurements where available.

The receive sensitivity $s_c(\mathbf{r})$ of coil $c$ is defined in the physical coordinate frame. The body coil is represented by a single channel of uniform unit sensitivity. Receive arrays can use BART's coil models, geometric loop models or supplied electromagnetic field maps. Receive sensitivities are normalized to a root sum of squares of one at the isocentre. The effective transmit field may also vary in amplitude and phase across the phantom.

## k-space trajectory

The k-space trajectory is obtained by integrating the gradient waveforms. Each block's rotation and the prescription rotation map the gradients to the physical scanner axes, except for blocks labelled `NOROT`, in which the gradients are already expressed along the physical axes. The Fourier engine represents the trajectory in the logical coordinate frame of the prescription, in inverse metres. At an excitation the trajectory resets to zero; at a refocusing pulse the sign of the trajectory reverses. Both operations are applied at the RF pulse centre.

## Extended phase graphs

Extended phase graphs (EPG) express the magnetization of an isochromat population in configuration states indexed by gradient-induced phase order $k$. The transverse states $\tilde F_k$ represent transverse magnetization dephased by $k$ cycles, and the longitudinal states $\tilde Z_k$ represent spatial modulation of longitudinal magnetization. The state evolution consists of three operations:

- An RF pulse of flip angle $\alpha$ and phase $\phi$ mixes $\tilde F_k$, $\tilde F_{-k}^{*}$ and $\tilde Z_k$ through a three-by-three rotation matrix.
- A gradient moment that produces $m$ cycles of dephasing shifts each transverse configuration state from order $k$ to $k+m$. It leaves the longitudinal configuration states unchanged.
- Relaxation over an interval $t$ attenuates the transverse states by $e^{-t/T_2}$ and the longitudinal states by $e^{-t/T_1}$, with recovery of $\tilde Z_0$ towards equilibrium.

The uniform transverse configuration state, $\tilde F_0$, is observable at the echo. For a spin echo, a 90° excitation creates transverse magnetization from the equilibrium state. A subsequent dephasing gradient moves the magnetization away from order zero. A 180° refocusing pulse reverses the transverse phase evolution, so a second gradient of equal moment returns that configuration to order zero and produces an echo attenuated by transverse relaxation over the echo time.

In the virtual scanner, EPG simulation of the RF and gradient event stream determines the echo amplitudes. The gradient moments are classified according to their effect on dephasing; the continuously varying k-space trajectory is retained separately for the Fourier encoding. This separation accounts for coherence pathways without treating every spatial location as an independent spin simulation.

## Fourier encoding

The response of each tissue class is simulated using its relaxation times, off-resonance, effective transmit field and RF selection profile. RF rotation profiles are computed from the waveforms using Bloch simulation. RF pulses applied without a gradient select according to frequency; spectral-spatial pulses depend on both frequency and position along the selected slab. A temporal basis approximates the resulting EPG signals at the echoes, and a second basis describes transverse relaxation, additional $T_2'$ dephasing and precession within the readouts.

For a fixed phantom pose and a given acquisition geometry, the coil-wise signal in a basis representation is

$$
S_c(n) \simeq e^{i\psi_n} \sum_t w_t(n) \int s_c(\mathbf{r})\, m_t(\mathbf{r})\, e^{-2\pi i\,\mathbf{k}(n)\cdot\mathbf{r}}\, d\mathbf{r},
$$

where:

- $S_c(n)$ is the complex signal at sample index $n$ on receive channel $c$, in relative signal units;
- $\psi_n$ is the receiver demodulation phase at sample $n$, in radians;
- $w_t(n)$ is the dimensionless coefficient of combined echo and readout basis term $t$ at sample $n$;
- $s_c(\mathbf{r})$ is the dimensionless complex receive sensitivity of channel $c$ at position $\mathbf{r}$;
- $m_t(\mathbf{r})$ is the basis image associated with term $t$, representing the spatial distribution of relative signal density;
- $\mathbf{r}$ is position relative to the prescribed field-of-view centre, in metres along the logical axes; coil sensitivities are evaluated at the corresponding physical locations;
- $\mathbf{k}(n)$ is the k-space trajectory at that sample, in inverse metres along the logical axes.

For each basis term, the product of the image and the receive sensitivity is evaluated along the k-space trajectory using a non-uniform fast Fourier transform (NUFFT). A low-rank temporal basis can reduce the number of Fourier transforms below the number of distinct tissue classes.

## Diffusion, motion and gradient response

Isotropic diffusion is modelled by the echo attenuation $e^{-bD}$, where $b$ is the diffusion weighting in s/mm² and $D$ is the diffusion coefficient in mm²/s. Rigid-body motion changes the position of the subject relative to the RF selection profile during excitation and relative to the encoding trajectory and receive coils during readout. A gradient impulse response function (GIRF) can model the temporal response of the gradients on the physical axes. The scanner can also simulate receive noise and a time-varying physiological off-resonance field.

The virtual acquisition can run against a real-time scan clock and include gradient sound. The IR cache can also be exported as a Pulseq 1.5.1 file for simulation with an external Bloch simulator.

## Model limitations

- RF pulses are applied at their centres; the model neglects relaxation during a pulse and does not retain the full phase profile of a selective pulse across its slab.
- The RF waveforms of parallel-transmit channels are summed before spin simulation. The resulting scalar rotation model does not resolve independently modulated spatial transmit fields for each channel.
- Coil models represent approximate sensitivities unless electromagnetic field maps are supplied. These approximations, and the EPG and Fourier signal-model approximations, constrain the interpretation of results obtained on the virtual scanner.

```{note}
{class}`~pulserver.virtual.Phantom`, {class}`~pulserver.virtual.RigidMotion`, {class}`~pulserver.virtual.Girf`, {class}`~pulserver.virtual.Scan` and {func}`~pulserver.virtual.simulate` implement the virtual acquisition. See {doc}`../api/virtual` for the virtual scanner API, {doc}`../developer-guide/internals/virtual-scanner` for the full signal model and {doc}`reconstruction` for the reconstruction of the simulated acquisitions.
```

```{tip}
{doc}`../generated/gallery/01-course/08_receive` runs a scanner sequence and a reconstruction plugin on the virtual scanner.
```
