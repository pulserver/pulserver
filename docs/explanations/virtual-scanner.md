# Virtual scanner model

```{admonition} TL;DR
:class: tldr

- The virtual scanner replaces only the scanner and its interpreter; everything else is production code.
- It plays the IR cache and acquires a phantom with extended phase graphs per tissue class, encoded by a NUFFT.
- Diffusion, rigid motion and a gradient impulse response are modelled where a scan needs them.
```

The virtual scanner acquires a phantom along the trajectory and under the
pulses the cache plays, and sends the readouts as a scanner's client does. It
therefore tests the IR and the enrichment end to end. Lesson 1 of the
{doc}`Course <../examples/course>` runs a sequence on it; a browser build of
its console is at <https://pulserver.github.io/MaRGE/>.

## Background

Testing a sequence plugin and a reconstruction on a scanner takes scanner time.
The virtual scanner stands in for the interpreter and the client so that the
whole chain, from a protocol edit to an image, can run on a workstation.

It plays the IR cache the scanner would play and simulates the signal a
phantom gives under the played pulses and gradients. A phantom is a set of
tissues, each with its relaxation times, magnetization and chemical shift,
imaged by coils with their own sensitivities. The signal of each readout is
the Fourier transform of the magnetization weighted by the signal the
sequence gives each tissue, evaluated along the played k-space trajectory and
summed over the coils. Because the sequence's own pulses and gradients
produce the weighting, contrast follows from the sequence, not from a model of
it.

The readouts then go to the proxy exactly as a scanner's client sends them, so
enrichment and reconstruction are tested as they run on a scanner. What the
virtual scanner does not simulate is listed under the model limitations below.

## Capabilities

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

## Division of responsibility

- **The virtual scanner** plays the cache, acquires the phantom and sends the readouts.
- **blochsim** simulates the spin physics; **bartorch** performs every transform, including the NUFFT.
- **Design calls, IR conversion, proxy and plugins** run unchanged.

## Method

```{figure} ../_static/virtual.svg
:figclass: only-light

The stand-ins for interpreter, physics and client.
```

```{figure} ../_static/virtual-dark.svg
:figclass: only-dark

The stand-ins for interpreter, physics and client.
```

### Played trajectory

The gradients are integrated into k, in 1/m on the physical axes, rotated by
the prescription except in `NOROT` blocks. An excitation resets k and a
refocusing pulse negates it, at the RF centre.

### Fourier engine

Each tissue class (equal $T_1$, $T_2$, $T'_2$) is simulated by extended
phase graphs over the played pulses and gradient moments. The images these
signals weight are encoded along the trajectory by a NUFFT, per coil:

$$
S_c(n) = e^{i\psi_n} \sum_t w_t(n) \int s_c(\mathbf{r})\, m_t(\mathbf{r})\,
e^{-2\pi i\,\mathbf{k}(n)\cdot\mathbf{r}}\, d\mathbf{r}.
$$

A few terms $t$ span the signals of all classes, so the number of transforms
is set by the terms, not the tissue. The readouts are demodulated by the ADC
offsets. Full model: {doc}`../developer-guide/internals/virtual-scanner`.

### Model limitations

- RF pulses act at their centre as ideal rotations, without relaxation or the phase across a selective slab.
- pTx pulses sum their channels at unit, in-phase sensitivity.
- Coil models are BART's, not electromagnetic simulations, unless the console is given field maps.

## Examples

- {doc}`../generated/gallery/01-course/08_receive`: a sequence and a recon plugin on the virtual scanner.
- {doc}`../api/virtual`: the phantom, the Fourier engine, the scan clock, the client and the export.
- {doc}`../developer-guide/internals/virtual-scanner`: the signal model.
