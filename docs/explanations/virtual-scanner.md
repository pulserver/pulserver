# Virtual scanner model

```{admonition} TL;DR
:class: tldr

- The virtual scanner plays the IR cache the scanner would play on a phantom and sends the readouts to the proxy.
- blochsim (EPG) simulates the spins and bartorch does every transform, including the NUFFT.
- Design calls, IR conversion, proxy and plugins run unchanged; what the model leaves out needs a scanner.
```

Testing a sequence plugin and a reconstruction on a scanner takes scanner time. The virtual scanner stands in for the scanner's interpreter and reconstruction client, so the whole chain, from a protocol edit to an image, runs on a workstation. On the virtual scanner an exam runs unchanged; the scanner's part is replaced by a signal model, which acquires a phantom along the trajectory and under the pulses the IR cache plays.

## Simulated scanner

The virtual scanner plays the IR cache the scanner would play, simulates the signal a phantom gives under the played pulses and gradients, and sends the readouts to the proxy as a scanner's client does. Design calls, IR conversion, the proxy and the plugins run unchanged, so it tests the IR and the enrichment end to end. blochsim simulates the spin physics and bartorch performs every transform, including the NUFFT.

```{figure} ../_static/virtual.svg
:figclass: only-light

The stand-ins for the interpreter, the physics and the client.
```

```{figure} ../_static/virtual-dark.svg
:figclass: only-dark

The stand-ins for the interpreter, the physics and the client.
```

## Phantom and coils

A phantom is a set of tissues, each with relaxation times $T_1$, $T_2$ and $T_2'$, magnetization and chemical shift, placed at the prescription so that field-of-view offsets are tested end to end. Chemical shift and off-resonance are modelled at the magnet's field: fat precesses at its shift, and off-resonance accrues from the excitation and refocuses at the echo. A head phantom from BrainWeb carries in vivo relaxation times at the field strength.

Receive sensitivities $s_c(\mathbf{r})$ come from the body coil (one channel of unit sensitivity), BART's head arrays or simulated field maps, normalised to a root sum of squares of one at the isocentre.

## Played trajectory

The gradients are integrated into k, in 1/m on the physical axes, and rotated by the prescription except in `NOROT` blocks. An excitation resets k and a refocusing pulse negates it, at the RF centre.

## Extended phase graphs

The signal a tissue gives under a sequence is computed with extended phase graphs (EPG). The magnetization of an isochromat population is expanded in **configuration states**: the transverse states $\tilde F_k$, the parts dephased by $k$ cycles of gradient moment with $k$ of either sign, and the longitudinal states $\tilde Z_k$. The state vector evolves by three operations:

- an **RF pulse** of flip angle $\alpha$ and phase $\phi$ mixes $\tilde F_k$, $\tilde F_{-k}^{*}$ and $\tilde Z_k$ of each order by a 3x3 matrix $T(\alpha, \phi)$;
- a **gradient** of $m$ cycles moves each $\tilde F_k$ to order $k+m$ and leaves $\tilde Z_k$ unchanged;
- **relaxation** multiplies $\tilde F_k$ by $e^{-t/T_2}$ and $\tilde Z_k$ by $e^{-t/T_1}$, and recovers $\tilde Z_0$ towards equilibrium.

The signal is $\tilde F_0$ at the echo.

Worked example. At equilibrium only $\tilde Z_0 = 1$ is non-zero. A 90° pulse of phase 0 gives $\tilde F_0 = -i\sin\alpha = -i$ and $\tilde Z_0 = \cos\alpha = 0$, the signal an ADC would read right after it. A gradient of one cycle moves the state to $\tilde F_1 = -i$, and nothing is observable at order 0. A 180° pulse maps $\tilde F_1$ to $\tilde F_{-1}^{*}$, so the state is at order $-1$. A second gradient of one cycle moves it to order 0, where $\tilde F_0$ is the echo, scaled by $e^{-t/T_2}$ over the time elapsed.

## Fourier engine

Each tissue class (equal $T_1$, $T_2$, $T_2'$) is simulated by EPG over the played pulses and gradient moments. Each RF pulse acts at its centre as a rotation computed from a Bloch simulation of its waveform, so a pulse played without a gradient selects by frequency and a spectral-spatial pulse selects by frequency and by position along its slab. The images these signals weight are encoded along the trajectory by a NUFFT, per coil:

$$
S_c(n) = e^{i\psi_n} \sum_t w_t(n) \int s_c(\mathbf{r})\, m_t(\mathbf{r})\, e^{-2\pi i\,\mathbf{k}(n)\cdot\mathbf{r}}\, d\mathbf{r},
$$

where:

- $S_c(n)$ is the sample $n$ of coil $c$;
- $\psi_n$ is the demodulation phase of the ADC offsets;
- $w_t(n)$ is the weight of term $t$ at sample $n$, from the EPG signals;
- $s_c(\mathbf{r})$ is the receive sensitivity of coil $c$;
- $m_t(\mathbf{r})$ is the image weighted by term $t$;
- $\mathbf{k}(n)$ is the played trajectory, in 1/m.

A few terms $t$ span the signals of all tissue classes, so the number of transforms is set by the terms, not by the tissue. Contrast follows from the sequence's own pulses and gradients, not from a model of the sequence.

## Diffusion, motion and gradient response

A diffusing tissue loses $e^{-bD}$ of its echo to the gradient lobes, with $b$ the diffusion weighting in s/mm² and $D$ the diffusivity in mm²/s. A subject held in a pose acquires what a phantom placed in that pose does, and the played gradients can be filtered by a gradient impulse response. A scan plays in real time with the gradient sound, and a cache exports as Pulseq 1.5.1 for an external Bloch simulator.

## Model limitations

- RF pulses act at their centre as ideal rotations, without relaxation or the phase across a selective slab.
- pTx pulses sum their channels at unit, in-phase sensitivity.
- Coil models are BART's, not electromagnetic simulations, unless the console is given field maps.

## A virtual acquisition in code

```python
from pulserver import virtual

phantom = virtual.Phantom([virtual.Ellipse((0.0, 0.0, 0.0), (0.08, 0.065), t1=0.8, t2=0.08)])
tissue = phantom.tissue(2e-3, field_t=3.0, coil=virtual.COILS["head8/head32"])
readouts = virtual.simulate(design / "sequence.seq", tissue)
```

- {class}`~pulserver.virtual.Phantom` is a set of objects, each with its relaxation times; an ellipse here, in metres.
- `tissue` samples the phantom as cubes 2 mm wide at 3 T and receives it with a 32-channel head array.
- {func}`~pulserver.virtual.simulate` plays the stored design's IR cache on the tissue and returns the readouts a scanner's client sends.

## Wrapping up

The whole exam runs unchanged on a workstation, with the scanner replaced by the signal model above. The images that come back are those of the reconstruction plugin of {doc}`reconstruction`, run on the simulated readouts; what the model leaves out is listed above, and it is what only a scanner can test.

```{note}
{class}`~pulserver.virtual.Phantom`, {class}`~pulserver.virtual.RigidMotion`, {class}`~pulserver.virtual.Girf`, {class}`~pulserver.virtual.Scan` and {func}`~pulserver.virtual.simulate` implement the model; {doc}`../api/virtual` lists the objects and {doc}`../developer-guide/internals/virtual-scanner` the full signal model.
```

```{tip}
{doc}`../generated/gallery/01-course/08_receive` runs a sequence and a reconstruction plugin on the virtual scanner.
```
