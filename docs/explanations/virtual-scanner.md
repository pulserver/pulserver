# Virtual scanner model

```{admonition} TL;DR
:class: tldr

- The virtual scanner executes the prepared sequence and simulates the resulting MR signal from a digital phantom.
- Spin evolution is modelled using Bloch simulations and extended phase graphs, while signal encoding is performed using Fourier transforms.
- The same acquisition and reconstruction plugins can be used for virtual and physical acquisitions.
```

## Virtual acquisition

The virtual scanner replaces the scanner hardware with a simulation of the MR
signal. Rather than relying on a sequence-specific signal model, it derives
the signal from the RF and gradient waveforms of the prepared sequence.

The simulated raw data are transmitted to the reconstruction proxy using the
same MRD streaming protocol as a physical acquisition. Sequence generation,
conversion, MRD enrichment and image reconstruction therefore follow the
same workflow.

```{figure} ../_static/virtual.svg
:figclass: only-light

The virtual interpreter, signal simulation and virtual reconstruction client within the acquisition workflow.
```

```{figure} ../_static/virtual-dark.svg
:figclass: only-dark

The virtual interpreter, signal simulation and virtual reconstruction client within the acquisition workflow.
```

## Digital phantom

The digital phantom describes the spatial distribution of equilibrium
magnetization, relaxation times ($T_1$, $T_2$ and $T_2'$), chemical shift and
off-resonance.

Transmit fields and receive coil sensitivities can be modelled using
analytical coil models or supplied electromagnetic field maps. The
acquisition geometry determines the position and orientation of the imaging
volume relative to the phantom and the coils.

## Spin evolution

The virtual scanner combines Bloch simulations of individual RF pulses with
extended phase graph (EPG) simulations of their interactions.

EPG describes spin evolution through configuration states representing
transverse and longitudinal magnetization with different orders of spatial
dephasing. RF pulses mix these states, gradient moments shift their orders,
and relaxation attenuates their amplitudes (Weigel, 2015).

For example, the formation of a spin echo can be described by following a
transverse configuration state through dephasing, refocusing and subsequent
rephasing into an observable state.

The virtual scanner uses this representation to account for coherence
pathways without independently simulating every spin within each voxel. The
RF excitation profiles are calculated from the actual waveforms using Bloch
simulation.

## Spatial encoding

The k-space trajectory is obtained by integrating the gradient waveforms,
accounting for excitations, refocusing pulses and gradient rotations.

The simulated signal is represented using a combination of spatial basis
images and time-dependent coefficients:

$$
S_c(n)\simeq e^{i\psi_n}
\sum_t w_t(n)\int
s_c(\mathbf r)m_t(\mathbf r)
e^{-2\pi i\mathbf k(n)\cdot\mathbf r}
\,d\mathbf r.
$$

Here, $s_c$ is the sensitivity of receive channel $c$, $m_t$ is a spatial
basis image, $w_t$ describes its temporal evolution, $\mathbf k(n)$ is the
k-space trajectory, and $\psi_n$ accounts for receiver phase demodulation.
The position $\mathbf r$ is expressed in metres relative to the field-of-view
centre along the logical axes, and $\mathbf k(n)$ in inverse metres along
the same axes.

A low-rank representation reduces the number of Fourier transforms required
to simulate tissues with different relaxation properties and field offsets.

Spin evolution and Fourier encoding are implemented using
[blochsim](https://pulserver.github.io/blochsim/latest/) and
[bartorch](https://pulserver.github.io/bartorch/stable/), respectively.

## Additional physical effects

The virtual scanner can also model:

- Isotropic diffusion, through an attenuation factor $e^{-bD}$.
- Rigid-body motion relative to the prescribed imaging volume and receive coils.
- Gradient imperfections using a gradient impulse response function (GIRF).
- Receiver noise and time-varying off-resonance.

## Model limitations

RF pulses are represented as instantaneous rotations at their centres,
neglecting relaxation during the pulse and the full phase profile of
selective excitation.

Parallel-transmit waveforms are combined before spin simulation, rather
than independently simulating the spatially varying contribution of each
transmit channel.

The separation of spin evolution and spatial encoding, including the EPG and
low-rank approximations, trades simulation accuracy for computational
efficiency.

**API reference:** {doc}`Virtual scanner <../api/virtual>`.

**Further reading:** The {doc}`virtual scanner technical reference <../developer-guide/internals/virtual-scanner>`
describes the complete signal model and its numerical implementation. The
{doc}`receiver calibration lesson <../generated/gallery/01-course/08_receive>`
uses the virtual scanner in the acquisition workflow.

## References

Weigel M. (2015). Extended phase graphs: Dephasing, RF pulses, and echoes – pure and simple. *J Magn Reson Imaging*, 41:266–295. [doi:10.1002/jmri.24619](https://doi.org/10.1002/jmri.24619).
